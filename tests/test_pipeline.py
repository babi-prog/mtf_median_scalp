"""Comprehensive unit and integration tests for the OHLCV pipeline."""

from __future__ import annotations

import io
import lzma
import math
import sys
import time
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path

import httpcore
import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.binance import BinanceAdapter  # noqa: E402
from adapters.dukascopy import RECORD, DukascopyAdapter  # noqa: E402
from config.instruments import INSTRUMENTS, resolve_symbols  # noqa: E402
from core.cleaner import OHLCVBar, clean_ohlcv, format_utc_timestamp  # noqa: E402
from core.state import StateManager  # noqa: E402
from core.writer import CSV_HEADER, CSVWriter, export_parquet_sidecar  # noqa: E402


class FakeResponse:
    def __init__(self, status_code: int, content: bytes = b"") -> None:
        self.status_code = status_code
        self.content = content

    def raise_for_status(self) -> None:
        raise RuntimeError(f"HTTP {self.status_code}")


class FakeClient:
    def __init__(self, handler) -> None:
        self.handler = handler
        self.urls: list[str] = []

    def get(self, url: str) -> FakeResponse:
        self.urls.append(url)
        return self.handler(url)

    def close(self) -> None:
        return None


def _zip_payload(name: str, text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name, text)
    return buffer.getvalue()


def _ts(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> int:
    return int(
        datetime(year, month, day, hour, minute, tzinfo=timezone.utc).timestamp()
    )


def test_instrument_registry_and_resolve() -> None:
    assert len(INSTRUMENTS) == 10
    assert [item.symbol for item in resolve_symbols(None)] == list(INSTRUMENTS)
    assert [item.symbol for item in resolve_symbols("btcusdt, eurusd")] == [
        "BTCUSDT",
        "EURUSD",
    ]
    with pytest.raises(ValueError, match="Unknown symbol"):
        resolve_symbols("EURUSD,NOPE")


def test_cleaner_edge_cases() -> None:
    rows = [
        (100, 1.0, 2.0, 0.5, 1.5, 10.0),
        (90, 1.0, 1.1, 0.9, 1.05, 1.0),
        (100, 9.0, 9.0, 9.0, 9.0, 9.0),
        (110, 1.0, 1.0, 1.0, 1.0, -5.0),
        (120, 0.0, 1.0, 0.5, 1.0, 1.0),
        (130, math.nan, 1.0, 1.0, 1.0, 1.0),
        (140, 1.0, 1.0, 1.0, 1.0, math.inf),
        (150, 1.0, 1.0, 2.0, 1.0, 1.0),
        (160, 1.0, 0.9, 0.8, 1.0, 1.0),
        (-1, 1.0, 1.0, 1.0, 1.0, 1.0),
    ]
    cleaned = clean_ohlcv(rows)
    assert [bar.timestamp for bar in cleaned] == [90, 100, 110, 140]
    assert cleaned[2].volume == 0.0
    assert cleaned[3].volume == 0.0

    stats = cleaned.stats
    assert stats.input_rows == len(rows)
    assert stats.output_rows == 4
    assert stats.dropped_invalid_price == 2
    assert stats.dropped_invalid_geometry == 3
    assert stats.clamped_negative_volume == 2
    assert stats.dropped_duplicates == 1


def test_cleaner_accumulates_stats_across_chunks() -> None:
    stats = clean_ohlcv([(1, 1.0, 1.0, 1.0, 1.0, 1.0)]).stats
    clean_ohlcv([(2, 1.0, 1.0, 1.0, 1.0, 1.0), (3, 0.0, 1.0, 1.0, 1.0, 1.0)], stats)
    assert stats.input_rows == 3
    assert stats.output_rows == 2
    assert stats.dropped_invalid_price == 1


def test_utc_formatting_and_binance_timestamp_detection() -> None:
    assert format_utc_timestamp(_ts(2024, 1, 2, 3, 4)) == ("2024-01-02", "03:04:00")
    assert format_utc_timestamp(0) == ("1970-01-01", "00:00:00")
    seconds = _ts(2025, 6, 15, 12, 30)
    assert BinanceAdapter.normalize_timestamp(seconds) == seconds
    assert BinanceAdapter.normalize_timestamp(seconds * 1_000) == seconds
    assert BinanceAdapter.normalize_timestamp(seconds * 1_000_000) == seconds


def test_state_reopen_dedup_watermark_and_checkpoints(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    with StateManager(db) as state:
        assert state.get_last_timestamp("EURUSD") is None
        state.mark_chunk_done("EURUSD", "2024-01-02", 10, "DONE", _ts(2024, 1, 2, 0, 1))
        state.mark_chunk_done("EURUSD", "2024-01-03", 0, "NO_DATA", _ts(2024, 1, 2, 23, 59))
        assert state.is_chunk_done("EURUSD", "2024-01-02")
        assert state.is_chunk_done("EURUSD", "2024-01-03")
        assert not state.is_chunk_done("EURUSD", "2024-01-04")

    with StateManager(db) as state:
        assert state.get_last_timestamp("EURUSD") == _ts(2024, 1, 2, 23, 59)
        state.mark_chunk_done("EURUSD", "2024-01-04", 5, "DONE", _ts(2024, 1, 2, 1, 0))
        state.update_last_timestamp("EURUSD", _ts(2024, 1, 1))
        assert state.get_last_timestamp("EURUSD") == _ts(2024, 1, 2, 23, 59)


def test_csv_tail_recovery_prevents_duplicate_cross_chunk_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "EURUSD_M1.csv"
    csv_path.write_text(
        CSV_HEADER
        + "\n"
        + "2024-01-02,00:00:00,1.10000,1.10010,1.09990,1.10005,10\n"
        + "2024-01-02,00:01:00,1.10005,1.10015,1.09995,1.10010,12\n",
        encoding="utf-8",
        newline="\n",
    )
    with StateManager(tmp_path / "fresh.db") as state:
        writer = CSVWriter(tmp_path, state, {"EURUSD": 5})
        base = _ts(2024, 1, 2)
        written = writer.write_chunk(
            "EURUSD",
            "recovered",
            [
                (base, 9.0, 9.0, 9.0, 9.0, 1.0),
                (base + 60, 9.0, 9.0, 9.0, 9.0, 1.0),
                (base + 120, 1.1001, 1.1002, 1.1, 1.10015, 14.0),
                (base + 180, 1.1002, 1.1003, 1.1001, 1.10025, 15.0),
            ],
        )
        assert written == 2
        assert state.get_last_timestamp("EURUSD") == base + 180

    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5
    assert lines[0] == CSV_HEADER
    assert lines[-1].startswith("2024-01-02,00:03:00")


def test_dukascopy_url_zero_indexed_month_and_bi5_decoding(tmp_path: Path) -> None:
    day = date(2024, 1, 2)
    url = DukascopyAdapter.build_url("EURUSD", day)
    assert url == (
        "https://datafeed.dukascopy.com/datafeed/EURUSD/2024/00/02/"
        "BID_candles_min_1.bi5"
    )

    payload = lzma.compress(
        RECORD.pack(60, 120000, 120100, 119900, 120200, 1.5)
    )
    day_start = _ts(2024, 1, 2)
    bars = DukascopyAdapter.decode_bi5(payload, day_start, 1e5)
    assert bars == [OHLCVBar(day_start + 60, 1.2, 1.202, 1.199, 1.201, 1.5)]
    assert DukascopyAdapter.decode_bi5(b"", day_start, 1e5) == []
    assert DukascopyAdapter.decode_bi5(lzma.compress(b""), day_start, 1e5) == []


def test_dukascopy_404_and_payload_fetch_with_fake_client() -> None:
    instrument = INSTRUMENTS["EURUSD"]
    day = date(2024, 1, 2)
    compressed = lzma.compress(RECORD.pack(0, 110000, 110050, 109950, 110100, 3.0))
    client = FakeClient(
        lambda url: FakeResponse(200, compressed)
        if url.endswith("02/BID_candles_min_1.bi5")
        else FakeResponse(404)
    )
    with DukascopyAdapter(client=client, polite_jitter=False) as adapter:
        bars = adapter.fetch_day(instrument, day)
        assert len(bars) == 1
        assert bars[0].open == 1.1
        assert bars[0].high == 1.101
        assert bars[0].low == 1.0995
        assert bars[0].close == 1.1005
        assert adapter.fetch_day(instrument, date(2024, 1, 7)) == []
    assert len(client.urls) == 2


def test_binance_zip_streaming_mixed_timestamps_and_no_checksum() -> None:
    seconds = _ts(2024, 1, 2, 0, 0)
    text = "\n".join(
        [
            "open_time,open,high,low,close,volume,close_time",
            f"{seconds * 1000},100.0,101.0,99.0,100.5,1.25,{seconds * 1000 + 59999}",
            f"{seconds * 1_000_000 + 60_000_000},101.0,102.0,100.0,101.5,2.5,x",
            f"{_ts(2024, 1, 5)},999.0,999.0,999.0,999.0,9.0,x",
        ]
    )
    payload = _zip_payload("BTCUSDT-1m-2024-01-02.csv", text)
    end_of_day = _ts(2024, 1, 3) - 1
    bars = BinanceAdapter.parse_archive(payload, seconds, end_of_day)
    assert [bar.timestamp for bar in bars] == [seconds, seconds + 60]
    assert [bar.volume for bar in bars] == [1.25, 2.5]

    monthly = _zip_payload(
        "BTCUSDT-1m-2024-01.csv",
        f"open_time,open,high,low,close,volume\n{seconds * 1000},1,1,1,1,1\n",
    )
    client = FakeClient(lambda url: FakeResponse(200, monthly))
    with BinanceAdapter(client=client, polite_jitter=False) as adapter:
        chunks = list(
            adapter.iter_chunks(
                INSTRUMENTS["BTCUSDT"], date(2024, 1, 1), date(2024, 1, 31)
            )
        )
    assert [chunk.chunk_id for chunk in chunks] == ["2024-01"]
    assert client.urls == [
        "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m/"
        "BTCUSDT-1m-2024-01.zip"
    ]
    assert all(".CHECKSUM" not in url.upper() for url in client.urls)


def test_binance_monthly_404_falls_back_to_daily() -> None:
    seconds = _ts(2024, 1, 2)
    daily = _zip_payload(
        "BTCUSDT-1m-2024-01-02.csv",
        f"open_time,open,high,low,close,volume\n{seconds * 1000},1,1,1,1,1\n",
    )

    def handler(url: str) -> FakeResponse:
        if "-1m-2024-01.zip" in url:
            return FakeResponse(404)
        if "-1m-2024-01-02.zip" in url:
            return FakeResponse(200, daily)
        return FakeResponse(404)

    client = FakeClient(handler)
    with BinanceAdapter(client=client, polite_jitter=False) as adapter:
        chunks = list(
            adapter.iter_chunks(
                INSTRUMENTS["BTCUSDT"], date(2024, 1, 2), date(2024, 1, 2)
            )
        )
    assert [chunk.chunk_id for chunk in chunks] == ["2024-01-02"]
    assert len(chunks[0].bars) == 1
    assert all(".CHECKSUM" not in url.upper() for url in client.urls)


def test_csv_default_and_optional_parquet_sidecar(tmp_path: Path) -> None:
    with StateManager(tmp_path / "state.db") as state:
        writer = CSVWriter(tmp_path, state, {"TEST": 2})
        base = _ts(2024, 1, 2)
        written = writer.write_chunk(
            "TEST",
            "2024-01-02",
            [
                (base, 1.25, 1.30, 1.20, 1.28, 10.0),
                (base + 60, 1.28, 1.35, 1.25, 1.33, 2.5),
            ],
        )
        assert written == 2

    csv_path = tmp_path / "TEST_M1.csv"
    assert csv_path.read_text(encoding="utf-8").splitlines()[0] == CSV_HEADER
    assert not (tmp_path / "TEST_M1.parquet").exists()

    sidecar = export_parquet_sidecar("TEST", tmp_path)
    assert sidecar is not None and sidecar.exists()
    assert not (tmp_path / "TEST_M1.parquet.tmp").exists()

    import pyarrow.parquet as pq

    table = pq.read_table(sidecar)
    assert table.num_rows == 2
    assert table.schema.names == CSV_HEADER.split(",")
    assert [str(field.type) for field in table.schema] == [
        "string",
        "string",
        "double",
        "double",
        "double",
        "double",
        "double",
    ]


def test_dukascopy_connection_errors_are_retryable() -> None:
    import adapters.dukascopy as dk

    for exc in (
        ConnectionResetError(10054, "forcibly closed"),
        httpcore.RemoteProtocolError("remote protocol reset"),
        httpx.RemoteProtocolError("remote protocol reset"),
        httpx.ReadError("read reset"),
        httpx.RequestError("generic transport failure"),
    ):
        assert dk._is_retryable(exc), type(exc).__name__
    assert not dk._is_retryable(ValueError("not a transport error"))


def test_dukascopy_connection_reset_refreshes_client(monkeypatch: pytest.MonkeyPatch) -> None:
    import adapters.dukascopy as dk

    payload = lzma.compress(RECORD.pack(0, 110000, 110050, 109950, 110100, 3.0))

    class ResetOnceClient:
        def __init__(self, reset: bool) -> None:
            self.reset = reset
            self.calls = 0
            self.closed = 0

        def get(self, url: str) -> FakeResponse:
            self.calls += 1
            if self.reset:
                raise ConnectionResetError(10054, "forcibly closed")
            return FakeResponse(200, payload)

        def close(self) -> None:
            self.closed += 1

    stale = ResetOnceClient(reset=True)
    fresh = ResetOnceClient(reset=False)
    sleeps: list[float] = []

    monkeypatch.setattr(time, "sleep", lambda seconds: sleeps.append(seconds))
    monkeypatch.setattr(dk.random, "uniform", lambda low, high: (low + high) / 2)
    monkeypatch.setattr(
        dk.DukascopyAdapter, "_build_client", staticmethod(lambda: fresh)
    )
    monkeypatch.setattr(dk.DukascopyAdapter, "_next_request_at", 0.0)
    monkeypatch.setattr(dk.DukascopyAdapter, "_cooldown_until", 0.0)

    with dk.DukascopyAdapter(client=stale, polite_jitter=False) as adapter:
        bars = adapter.fetch_day(INSTRUMENTS["EURUSD"], date(2024, 1, 2))
        assert len(bars) == 1
        assert adapter.client is fresh

    assert stale.closed == 1
    assert stale.calls == 1 and fresh.calls == 1
    assert sleeps == [4.0]  # midpoint of the requested 3-5s backoff


def test_dukascopy_rate_limit_backs_off_and_refreshes_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import adapters.dukascopy as dk

    payload = lzma.compress(RECORD.pack(0, 110000, 110050, 109950, 110100, 3.0))

    class ThrottledClient:
        def __init__(self, throttle: bool) -> None:
            self.throttle = throttle
            self.calls = 0
            self.closed = 0

        def get(self, url: str) -> FakeResponse:
            self.calls += 1
            return FakeResponse(429 if self.throttle else 200, payload)

        def close(self) -> None:
            self.closed += 1

    throttled = ThrottledClient(throttle=True)
    fresh = ThrottledClient(throttle=False)
    sleeps: list[float] = []

    monkeypatch.setattr(time, "sleep", lambda seconds: sleeps.append(seconds))
    monkeypatch.setattr(dk.random, "uniform", lambda low, high: (low + high) / 2)
    monkeypatch.setattr(
        dk.DukascopyAdapter, "_build_client", staticmethod(lambda: fresh)
    )
    monkeypatch.setattr(dk.DukascopyAdapter, "_next_request_at", 0.0)
    monkeypatch.setattr(dk.DukascopyAdapter, "_cooldown_until", 0.0)

    with dk.DukascopyAdapter(client=throttled, polite_jitter=False) as adapter:
        bars = adapter.fetch_day(INSTRUMENTS["EURUSD"], date(2024, 1, 2))
        assert len(bars) == 1

    assert throttled.closed == 1
    assert throttled.calls == 1 and fresh.calls == 1
    assert sleeps == [4.0]


def test_dukascopy_chunk_pacing_uses_small_jitter(monkeypatch: pytest.MonkeyPatch) -> None:
    import adapters.dukascopy as dk

    payload = lzma.compress(RECORD.pack(0, 110000, 110050, 109950, 110100, 3.0))
    ranges: list[tuple[float, float]] = []

    def record_uniform(low: float, high: float) -> float:
        ranges.append((low, high))
        return 0.1

    monkeypatch.setattr(dk.random, "uniform", record_uniform)
    client = FakeClient(lambda url: FakeResponse(200, payload))
    adapter = dk.DukascopyAdapter(client=client, polite_jitter=False)
    chunks = list(
        adapter.iter_chunks(
            INSTRUMENTS["EURUSD"], date(2024, 1, 2), date(2024, 1, 4)
        )
    )

    assert [chunk.chunk_id for chunk in chunks] == [
        "2024-01-02",
        "2024-01-03",
        "2024-01-04",
    ]
    assert ranges.count((0.05, 0.15)) == 2  # one gap between each pair of chunks
