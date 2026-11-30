"""Streaming Binance Vision archive adapter with dynamic timestamp normalization."""

from __future__ import annotations

import calendar
import csv
import gc
import io
import random
import time
import zipfile
from collections.abc import Callable, Iterator
from datetime import date, datetime, time as dt_time, timezone

import httpx
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from config.instruments import InstrumentConfig
from core.cleaner import OHLCVBar
from adapters import ChunkResult

MONTHLY_BASE = "https://data.binance.vision/data/spot/monthly/klines"
DAILY_BASE = "https://data.binance.vision/data/spot/daily/klines"


def _should_retry_status(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code < 600


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.RequestError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return _should_retry_status(exc.response.status_code)
    return False


def _iter_dates(start: date, end: date) -> Iterator[date]:
    current = start
    while current <= end:
        yield current
        current = date.fromordinal(current.toordinal() + 1)


def _iter_months(start: date, end: date) -> Iterator[tuple[int, int, date, date]]:
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        last_day = calendar.monthrange(year, month)[1]
        first = date(year, month, 1)
        last = date(year, month, last_day)
        month_start = max(start, first)
        month_end = min(end, last)
        yield year, month, month_start, month_end
        month += 1
        if month == 13:
            year, month = year + 1, 1


def _start_ts(day: date) -> int:
    return int(datetime.combine(day, dt_time.min, tzinfo=timezone.utc).timestamp())


def _end_ts(day: date) -> int:
    return int(datetime.combine(day, dt_time(23, 59, 59), tzinfo=timezone.utc).timestamp())


class BinanceAdapter:
    """Downloads and parses in-memory Binance Vision spot kline ZIP archives.

    This adapter never downloads or verifies ``.CHECKSUM`` files: Binance's TLS
    transport plus the ZIP structure are the only integrity checks used.
    """

    def __init__(
        self,
        client: httpx.Client | None = None,
        polite_jitter: bool = True,
    ) -> None:
        self._owns_client = client is None
        self.client = client if client is not None else httpx.Client(
            timeout=httpx.Timeout(60.0),
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=4),
            follow_redirects=True,
        )
        self.polite_jitter = polite_jitter

    @staticmethod
    def build_monthly_url(symbol: str, year: int, month: int) -> str:
        return f"{MONTHLY_BASE}/{symbol}/1m/{symbol}-1m-{year:04d}-{month:02d}.zip"

    @staticmethod
    def build_daily_url(symbol: str, day: date) -> str:
        return (
            f"{DAILY_BASE}/{symbol}/1m/"
            f"{symbol}-1m-{day.year:04d}-{day.month:02d}-{day.day:02d}.zip"
        )

    @staticmethod
    def normalize_timestamp(raw_ts: int) -> int:
        """Normalize 10-digit seconds, 13-digit ms or 16-digit microseconds."""

        value = int(raw_ts)
        if value > 10**14:
            return value // 1_000_000
        if value > 10**11:
            return value // 1_000
        return value

    @staticmethod
    def parse_archive(payload: bytes, start_ts: int, end_ts: int) -> list[OHLCVBar]:
        """Parse a ZIP entirely in memory, filtering to ``[start_ts, end_ts]``."""

        if not payload:
            return []
        bars: list[OHLCVBar] = []
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            for member in members:
                with archive.open(member) as raw_stream:
                    with io.TextIOWrapper(raw_stream, encoding="utf-8", newline="") as text:
                        for row in csv.reader(text):
                            if len(row) < 6:
                                continue
                            try:
                                raw_ts = int(row[0])
                            except ValueError:
                                continue  # optional header row
                            timestamp = BinanceAdapter.normalize_timestamp(raw_ts)
                            if timestamp < start_ts or timestamp > end_ts:
                                continue
                            try:
                                bars.append(
                                    OHLCVBar(
                                        timestamp,
                                        float(row[1]),
                                        float(row[2]),
                                        float(row[3]),
                                        float(row[4]),
                                        float(row[5]),
                                    )
                                )
                            except ValueError:
                                continue
        return bars

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=0.25, max=3.0),
        retry=retry_if_exception(_is_retryable),
        reraise=True,
    )
    def _download(self, url: str) -> bytes | None:
        if self.polite_jitter:
            time.sleep(random.uniform(0.03, 0.12))
        response = self.client.get(url)
        if response.status_code == 404:
            return None
        if _should_retry_status(response.status_code) or not 200 <= response.status_code < 300:
            response.raise_for_status()
        return response.content

    def _iter_day_chunks(
        self,
        symbol: str,
        month_start: date,
        month_end: date,
        is_done: Callable[[str], bool] | None,
    ) -> Iterator[ChunkResult]:
        for day in _iter_dates(month_start, month_end):
            chunk_id = day.isoformat()
            if is_done is not None and is_done(chunk_id):
                yield ChunkResult(chunk_id, [], status="SKIPPED")
                continue
            payload = self._download(self.build_daily_url(symbol, day))
            if not payload:
                yield ChunkResult(chunk_id, [], status="NO_DATA")
                continue
            bars = self.parse_archive(payload, _start_ts(day), _end_ts(day))
            yield ChunkResult(chunk_id, bars, status="DONE" if bars else "NO_DATA")
            del bars, payload
            gc.collect()

    def iter_chunks(
        self,
        instrument: InstrumentConfig,
        start: date,
        end: date,
        is_done: Callable[[str], bool] | None = None,
    ) -> Iterator[ChunkResult]:
        """Yield monthly chunks for complete months and daily chunks otherwise."""

        effective_start = max(start, date.fromisoformat(instrument.earliest_date))
        if effective_start > end:
            return

        today = datetime.now(timezone.utc).date()
        symbol = instrument.source_ticker
        for year, month, month_start, month_end in _iter_months(effective_start, end):
            first = date(year, month, 1)
            last = date(year, month, calendar.monthrange(year, month)[1])
            complete_month = (
                month_start == first and month_end == last and last < today
            )

            if not complete_month:
                yield from self._iter_day_chunks(symbol, month_start, month_end, is_done)
                continue

            chunk_id = f"{year:04d}-{month:02d}"
            if is_done is not None and is_done(chunk_id):
                yield ChunkResult(chunk_id, [], status="SKIPPED")
                continue

            payload = self._download(self.build_monthly_url(symbol, year, month))
            if payload is None:
                # Binance occasionally omits a recent monthly ZIP: fall back to daily.
                yield from self._iter_day_chunks(symbol, month_start, month_end, is_done)
                continue

            bars = self.parse_archive(payload, _start_ts(month_start), _end_ts(month_end))
            yield ChunkResult(chunk_id, bars, status="DONE" if bars else "NO_DATA")
            del bars, payload
            gc.collect()

    def estimate_total_chunks(
        self,
        instrument: InstrumentConfig,
        start: date,
        end: date,
    ) -> int:
        effective_start = max(start, date.fromisoformat(instrument.earliest_date))
        if effective_start > end:
            return 0
        today = datetime.now(timezone.utc).date()
        total = 0
        for year, month, month_start, month_end in _iter_months(effective_start, end):
            first = date(year, month, 1)
            last = date(year, month, calendar.monthrange(year, month)[1])
            if month_start == first and month_end == last and last < today:
                total += 1
            else:
                total += (month_end - month_start).days + 1
        return total

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> BinanceAdapter:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


__all__ = [
    "BinanceAdapter",
    "MONTHLY_BASE",
    "DAILY_BASE",
]
