"""Streaming Dukascopy ``.bi5`` adapter with bounded, ordered concurrency."""

from __future__ import annotations

import gc
import lzma
import random
import struct
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import httpcore
import httpx
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from config.instruments import InstrumentConfig
from core.cleaner import OHLCVBar
from adapters import ChunkResult

BASE_URL = "https://datafeed.dukascopy.com/datafeed"
RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
RECORD = struct.Struct(">IIIIIf")
MAX_WORKERS = 4
BATCH_SIZE = 16
MIN_REQUEST_INTERVAL = 1.2
# A tripped rate limiter / TCP RST needs a short, jittered cool-off rather than
# hammering the same half-closed socket again.
BACKOFF_MIN_SECONDS = 3.0
BACKOFF_MAX_SECONDS = 5.0
RATE_LIMIT_COOLDOWN = BACKOFF_MAX_SECONDS
# Inter-chunk pacing: small enough to be unobtrusive, wide enough to avoid a
# detectable fixed cadence.
CHUNK_JITTER_MIN_SECONDS = 0.05
CHUNK_JITTER_MAX_SECONDS = 0.15
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"

# Windows surfaces WinError 10054 as ConnectionResetError; httpcore/httpx may
# also surface the same TCP RST wrapped in a protocol/read error.  Keep them
# explicit so none of these shapes escapes the tenacity retry predicate.
CONNECTION_RESET_ERRORS = (
    ConnectionResetError,
    httpcore.RemoteProtocolError,
    httpx.RemoteProtocolError,
    httpx.ReadError,
)
RETRYABLE_ERRORS = (
    httpx.RequestError,
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.ConnectError,
    *CONNECTION_RESET_ERRORS,
)

_EXPONENTIAL_WAIT = wait_exponential_jitter(multiplier=2, max=30)


def _is_connection_reset(exc: BaseException | None) -> bool:
    """True for exceptions that imply the pooled TCP socket is unusable."""

    return isinstance(exc, CONNECTION_RESET_ERRORS)


def _is_rate_limit(exc: BaseException | None) -> bool:
    return (
        isinstance(exc, httpx.HTTPStatusError)
        and exc.response.status_code == 429
    )


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code != 404
    return isinstance(exc, RETRYABLE_ERRORS)


def _retry_wait(retry_state: RetryCallState) -> float:
    """Pause 3-5s after a reset/429; use normal exponential jitter otherwise."""

    outcome = retry_state.outcome
    exc = outcome.exception() if outcome is not None else None
    if _is_connection_reset(exc) or _is_rate_limit(exc):
        return random.uniform(BACKOFF_MIN_SECONDS, BACKOFF_MAX_SECONDS)
    return float(_EXPONENTIAL_WAIT(retry_state))


def _iter_dates(start: date, end: date) -> Iterator[date]:
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


class DukascopyAdapter:
    """Downloads and decodes Dukascopy minute candles entirely in memory."""

    _rate_lock = threading.Lock()
    _next_request_at = 0.0
    _cooldown_until = 0.0

    def __init__(
        self,
        client: httpx.Client | None = None,
        polite_jitter: bool = True,
    ) -> None:
        self._owns_client = client is None
        self.client = client if client is not None else self._build_client()
        self.polite_jitter = polite_jitter
        # Guards the shared session while a request is in flight and while a
        # poisoned connection pool is being replaced.
        self._client_lock = threading.RLock()

    @staticmethod
    def _build_client() -> httpx.Client:
        """Create a pristine httpx session with the adapter's transport policy."""

        return httpx.Client(
            timeout=httpx.Timeout(timeout=30.0, connect=20.0, read=30.0, write=15.0),
            limits=httpx.Limits(
                max_keepalive_connections=5,
                max_connections=10,
                keepalive_expiry=30.0,
            ),
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        )

    def _reset_client(self) -> None:
        """Close the broken socket pool and swap in a fresh httpx.Client."""

        with self._client_lock:
            stale_client = self.client
            try:
                stale_client.close()
            except Exception:
                # A reset socket may also fail on close; never let a cleanup
                # error mask the original retry.
                pass
            self.client = self._build_client()
            self._owns_client = True

    @staticmethod
    def build_url(source_ticker: str, day: date) -> str:
        """Build the contract URL, remembering Dukascopy months are 0-indexed."""

        month_zero_indexed = day.month - 1
        return (
            f"{BASE_URL}/{source_ticker}/{day.year:04d}/"
            f"{month_zero_indexed:02d}/{day.day:02d}/BID_candles_min_1.bi5"
        )

    @staticmethod
    def decode_bi5(payload: bytes, day_start_epoch: int, divisor: float) -> list[OHLCVBar]:
        """LZMA-decompress and unpack big-endian 24-byte candle records."""

        if not payload:
            return []
        try:
            raw = lzma.decompress(payload)
        except lzma.LZMAError as exc:
            raise ValueError("Corrupt Dukascopy .bi5 LZMA payload") from exc
        if not raw:
            return []
        if len(raw) % RECORD.size != 0:
            raise ValueError(
                f"Truncated Dukascopy payload: {len(raw)} bytes is not a multiple of {RECORD.size}"
            )

        bars: list[OHLCVBar] = []
        for offset in range(0, len(raw), RECORD.size):
            time_offset, raw_open, raw_close, raw_low, raw_high, volume = RECORD.unpack_from(raw, offset)
            bars.append(
                OHLCVBar(
                    day_start_epoch + time_offset,
                    raw_open / divisor,
                    raw_high / divisor,
                    raw_low / divisor,
                    raw_close / divisor,
                    float(volume),
                )
            )
        del raw
        return bars

    def _pace(self) -> None:
        """Apply polite per-request jitter plus shared adaptive rate pacing."""

        if not self.polite_jitter:
            return
        with DukascopyAdapter._rate_lock:
            now = time.monotonic()
            start_at = max(
                now,
                DukascopyAdapter._next_request_at,
                DukascopyAdapter._cooldown_until,
            )
            DukascopyAdapter._next_request_at = start_at + MIN_REQUEST_INTERVAL
        remaining = start_at - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        time.sleep(random.uniform(0.03, 0.12))

    @staticmethod
    def _note_rate_limit(response: httpx.Response) -> None:
        """Set a short shared cooldown so all worker threads respect a 429."""

        delay = random.uniform(BACKOFF_MIN_SECONDS, BACKOFF_MAX_SECONDS)
        retry_after = getattr(response, "headers", {}).get("retry-after")
        if retry_after:
            try:
                delay = max(delay, float(retry_after) + 1.0)
            except (TypeError, ValueError):
                pass
        with DukascopyAdapter._rate_lock:
            DukascopyAdapter._cooldown_until = max(
                DukascopyAdapter._cooldown_until,
                time.monotonic() + delay,
            )

    @staticmethod
    def _chunk_pause() -> None:
        """Tiny jittered gap between chunk downloads to defeat burst filters."""

        time.sleep(random.uniform(CHUNK_JITTER_MIN_SECONDS, CHUNK_JITTER_MAX_SECONDS))

    @retry(
        stop=stop_after_attempt(8),
        wait=_retry_wait,
        retry=retry_if_exception(_is_retryable),
        reraise=True,
    )
    def _get(self, url: str) -> bytes | None:
        self._pace()
        with self._client_lock:
            try:
                response = self.client.get(url)
            except CONNECTION_RESET_ERRORS:
                # TCP RST / protocol desync leaves a poisoned pooled socket.
                # Purge the whole session before tenacity sleeps and retries.
                self._reset_client()
                raise
            except httpx.RequestError:
                raise
        if response.status_code == 404:
            return None
        if response.status_code == 429:
            self._note_rate_limit(response)
            self._reset_client()
        if response.status_code in RETRYABLE_STATUSES or not 200 <= response.status_code < 300:
            # Build a well-formed retryable error even when a lightweight test
            # double is used in place of httpx.Response.
            raise httpx.HTTPStatusError(
                f"HTTP {response.status_code} for {url}",
                request=httpx.Request("GET", url),
                response=response,
            )
        return response.content

    def fetch_day(self, instrument: InstrumentConfig, day: date) -> list[OHLCVBar]:
        """Fetch and decode one UTC day; weekends and holidays yield no rows."""

        payload = self._get(self.build_url(instrument.source_ticker, day))
        if not payload:
            return []
        day_start = int(
            datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp()
        )
        bars = self.decode_bi5(payload, day_start, instrument.divisor)
        del payload
        return bars

    def estimate_total_chunks(
        self,
        instrument: InstrumentConfig,
        start: date,
        end: date,
    ) -> int:
        effective_start = max(start, date.fromisoformat(instrument.earliest_date))
        if effective_start > end:
            return 0
        return (end - effective_start).days + 1

    def iter_chunks(
        self,
        instrument: InstrumentConfig,
        start: date,
        end: date,
        is_done: Callable[[str], bool] | None = None,
        batch_size: int = BATCH_SIZE,
    ) -> Iterator[ChunkResult]:
        """Yield one result per UTC day, strictly in chronological order."""

        effective_start = max(start, date.fromisoformat(instrument.earliest_date))
        if effective_start > end:
            return

        days = list(_iter_dates(effective_start, end))
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            for offset in range(0, len(days), batch_size):
                batch = days[offset : offset + batch_size]
                wanted: list[date] = []
                for day in batch:
                    if is_done is not None and is_done(day.isoformat()):
                        yield ChunkResult(day.isoformat(), [], status="SKIPPED")
                    else:
                        wanted.append(day)

                if not wanted:
                    continue

                futures = executor.map(
                    lambda item: self.fetch_day(instrument, item), wanted
                )
                total_wanted = len(wanted)
                for index, (day, bars) in enumerate(zip(wanted, futures)):
                    yield ChunkResult(
                        day.isoformat(),
                        bars,
                        status="DONE" if bars else "NO_DATA",
                    )
                    del bars
                    # Keep a subtle gap between chunk downloads so the burst
                    # firewall cannot fingerprint a fixed request cadence.
                    if index + 1 < total_wanted:
                        self._chunk_pause()
                del futures
                gc.collect()

        del days
        gc.collect()

    def close(self) -> None:
        with self._client_lock:
            client = self.client
            owns_client = self._owns_client
        if owns_client:
            client.close()

    def __enter__(self) -> DukascopyAdapter:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


__all__ = ["DukascopyAdapter", "BASE_URL", "RECORD"]
