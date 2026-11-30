"""Correctness and memory-budget tests for the M1 backtesting engine."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "1")

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest import generate_sample  # noqa: E402
from core.data_loader import (  # noqa: E402
    build_lazy_frame,
    clean_frame,
    iter_halo_chunks,
    parquet_row_count,
)
from core.engine import BacktestEngine, EngineConfig, in_utc_session  # noqa: E402
from core.metrics import peak_rss_mb  # noqa: E402
from strategies.median_reversion import (  # noqa: E402
    MedianReversionStrategy,
    StrategyConfig,
    displacement_flags,
    htf_regime_allows,
)

BASE_TS = 1_600_000_000_000
MINUTE = 60_000


def _synthetic_frame(rows: int = 2200, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    index = np.arange(rows, dtype=np.float64)
    close = 30_000.0 + 650.0 * np.sin(index / 85.0) + rng.normal(0, 45.0, rows)
    open_price = np.concatenate(([close[0]], close[:-1])) + rng.normal(0, 12.0, rows)
    wick = 4.0 + rng.exponential(35.0, rows)
    for j in range(23, rows, 47):
        wick[j] += 150.0
    return pl.DataFrame(
        {
            "timestamp": BASE_TS + np.arange(rows, dtype=np.int64) * MINUTE,
            "open": np.round(open_price, 2),
            "high": np.round(np.maximum(open_price, close) + wick, 2),
            "low": np.round(np.minimum(open_price, close) - wick, 2),
            "close": np.round(close, 2),
            "volume": rng.uniform(1.0, 40.0, rows),
        },
        schema={
            "timestamp": pl.Int64,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
        },
    )


def _explicit_frame(
    *,
    n: int,
    signal_index: int | None,
    side: int,
    anchor: float,
    entry_low: float,
    exit_high: float,
    exit_low: float,
    median: float = 10_000.0,
) -> pl.DataFrame:
    opens = np.full(n, 10_000.0)
    highs = np.full(n, 10_010.0)
    lows = np.full(n, 9_990.0)
    closes = np.full(n, 10_000.0)
    signals = np.zeros(n, dtype=np.int8)
    anchors: list[float | None] = [None] * n

    if signal_index is not None:
        signals[signal_index] = side
        anchors[signal_index] = anchor
    if n >= 4:
        lows[2] = entry_low
        highs[3] = exit_high
        lows[3] = exit_low

    return pl.DataFrame(
        {
            "timestamp": BASE_TS + np.arange(n, dtype=np.int64) * MINUTE,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "median_12h": np.full(n, median),
            "sl_anchor": pl.Series(anchors, dtype=pl.Float64),
            "signal": signals,
        },
        schema={
            "timestamp": pl.Int64,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "median_12h": pl.Float64,
            "sl_anchor": pl.Float64,
            "signal": pl.Int8,
        },
    )


def _open_long_engine(anchor: float = 9_800.0) -> tuple[BacktestEngine, object]:
    engine = BacktestEngine(EngineConfig())
    engine.consume(
        _explicit_frame(
            n=3,
            signal_index=1,
            side=1,
            anchor=anchor,
            entry_low=9_990.0,
            exit_high=10_010.0,
            exit_low=9_990.0,
        )
    )
    assert engine._position is not None
    return engine, engine._position


def test_chunk_halo_exactness(tmp_path: Path) -> None:
    source = _synthetic_frame()
    path = tmp_path / "halo.parquet"
    source.write_parquet(path, compression="zstd")

    strategy = MedianReversionStrategy()
    unchunked = strategy.generate_signals(
        clean_frame(build_lazy_frame(path).collect(engine="streaming")),
        0,
        include_row_index=True,
    )

    chunked_parts: list[pl.DataFrame] = []
    for chunk, valid_start_idx in iter_halo_chunks(
        path, chunk_size=500, halo_bars=736
    ):
        chunked_parts.append(
            strategy.generate_signals(chunk, valid_start_idx, include_row_index=True)
        )
    chunked = pl.concat(chunked_parts, how="vertical")

    assert chunked.height == unchunked.height
    assert_frame_equal(chunked, unchunked, check_exact=True)


def test_zero_lookahead_entry() -> None:
    engine = BacktestEngine(EngineConfig())
    engine.consume(
        _explicit_frame(
            n=4,
            signal_index=1,
            side=1,
            anchor=9_800.0,
            entry_low=9_990.0,
            exit_high=10_010.0,
            exit_low=9_700.0,
        )
    )
    trades = engine.finalize()
    assert len(trades) == 1
    trade = trades[0]
    assert trade.entry_ts == BASE_TS + 2 * MINUTE
    assert trade.entry_price == pytest.approx(10_000.0 + 0.10)
    assert trade.exit_ts == BASE_TS + 3 * MINUTE
    assert trade.exit_reason == "SL"


def test_intrabar_conflict_prefers_stop_loss() -> None:
    engine = BacktestEngine(EngineConfig())
    frame = _explicit_frame(
        n=4,
        signal_index=1,
        side=1,
        anchor=9_800.0,
        entry_low=9_990.0,
        exit_high=12_000.0,
        exit_low=9_700.0,
    )
    engine.consume(frame)
    trade = engine.finalize()[0]
    assert trade.exit_reason == "SL"
    assert trade.exit_price == pytest.approx(9_800.0 - 2 * 0.10 - 0.10)


def _exit_bar(
    timestamp: int, high: float, median: float, low: float = 9_900.0
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": pl.Series([timestamp], dtype=pl.Int64),
            "open": pl.Series([10_000.0], dtype=pl.Float64),
            "high": pl.Series([high], dtype=pl.Float64),
            "low": pl.Series([low], dtype=pl.Float64),
            "close": pl.Series([10_000.0], dtype=pl.Float64),
            "median_12h": pl.Series([median], dtype=pl.Float64),
            "sl_anchor": pl.Series([None], dtype=pl.Float64),
            "signal": pl.Series([0], dtype=pl.Int8),
        }
    )


def test_fee_adjusted_one_r_math() -> None:
    engine, _ = _open_long_engine()
    engine.consume(
        _exit_bar(BASE_TS + 3 * MINUTE, high=10_010.0, median=10_000.0, low=9_700.0)
    )
    trade = engine.finalize()[0]
    assert trade.exit_reason == "SL"
    assert -1.02 <= trade.r_multiple <= -0.98


def test_asymmetric_take_profit_rule() -> None:
    far_engine, far_position = _open_long_engine()
    far_median = float(far_position.tp_3r) + 500.0
    far_engine.consume(_exit_bar(BASE_TS + 3 * MINUTE, far_median + 20.0, far_median))
    far_trade = far_engine.finalize()[0]
    assert far_trade.exit_reason == "TP_MEDIAN"
    assert far_trade.exit_price == pytest.approx(far_median - 0.10)

    near_engine, near_position = _open_long_engine()
    near_median = float(near_position.tp_3r) - 100.0
    near_engine.consume(
        _exit_bar(BASE_TS + 3 * MINUTE, float(near_position.tp_3r) + 20.0, near_median)
    )
    near_trade = near_engine.finalize()[0]
    assert near_trade.exit_reason == "TP_3R"
    assert near_trade.exit_price == pytest.approx(float(near_position.tp_3r) - 0.10)


def test_peak_rss_stays_under_ceiling() -> None:
    frame = pl.DataFrame({"x": np.arange(50_000, dtype=np.float64)})
    _ = frame.select(
        pl.col("x").rolling_median(
            window_size=100,
            **{
                "min_samples"
                if "min_samples" in __import__("inspect").signature(
                    pl.Expr.rolling_median
                ).parameters
                else "min_periods": 100
            },
        )
    )
    assert peak_rss_mb() < 150.0


def test_timestamp_normalization_variants(tmp_path: Path) -> None:
    expected = int(
        datetime(2024, 3, 1, 12, 34, tzinfo=timezone.utc).timestamp() * 1_000
    )
    variants: dict[str, dict[str, object]] = {
        "datetime_utc": {
            "timestamp": [
                datetime(2024, 3, 1, 12, 34, tzinfo=timezone.utc),
                datetime(2024, 3, 1, 12, 35, tzinfo=timezone.utc),
            ]
        },
        "datetime_naive": {
            "timestamp": [
                datetime(2024, 3, 1, 12, 34),
                datetime(2024, 3, 1, 12, 35),
            ]
        },
        "epoch_seconds": {"timestamp": [expected // 1000, expected // 1000 + 60]},
        "epoch_ms": {"timestamp": [expected, expected + MINUTE]},
        "epoch_us": {"timestamp": [expected * 1000, (expected + MINUTE) * 1000]},
        "epoch_ns": {
            "timestamp": [expected * 1_000_000, (expected + MINUTE) * 1_000_000]
        },
        "iso_string": {
            "timestamp": ["2024-03-01T12:34:00Z", "2024-03-01T12:35:00Z"]
        },
        "legacy_date_time": {
            "Date": ["2024-03-01", "2024-03-01"],
            "Time": ["12:34:00", "12:35:00"],
        },
    }

    for name, extra in variants.items():
        data: dict[str, object] = {
            "open": [100.0, 101.0],
            "high": [102.0, 103.0],
            "low": [99.0, 100.0],
            "close": [101.0, 102.0],
            "volume": [1.0, 2.0],
        }
        data.update(extra)
        frame = pl.DataFrame(data)
        path = tmp_path / f"{name}.parquet"
        frame.write_parquet(path, compression="zstd")
        normalized = build_lazy_frame(path).collect(engine="streaming")
        assert normalized["timestamp"].to_list() == [expected, expected + MINUTE]


def test_utc_session_entry_gate() -> None:
    assert in_utc_session(BASE_TS)
    assert in_utc_session(
        int(datetime(2024, 1, 1, 7, 59, tzinfo=timezone.utc).timestamp() * 1000)
    ) is False
    assert in_utc_session(
        int(datetime(2024, 1, 1, 20, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ) is False

    night_ts = int(
        datetime(2020, 9, 13, 22, 0, tzinfo=timezone.utc).timestamp() * 1000
    )
    frame = _explicit_frame(
        n=4,
        signal_index=1,
        side=1,
        anchor=9_800.0,
        entry_low=9_990.0,
        exit_high=10_010.0,
        exit_low=9_700.0,
    ).with_columns((pl.lit(night_ts - BASE_TS) + pl.col("timestamp")).alias("timestamp"))
    engine = BacktestEngine(EngineConfig())
    engine.consume(frame)
    assert engine.finalize() == ()
    assert engine.skipped_entries == 1


def test_htf_trend_vetoes_countertrend_signals() -> None:
    baseline_up = np.linspace(100.0, 103.0, 720)
    long_ok, short_ok = htf_regime_allows(baseline_up, baseline_up)
    assert bool(long_ok[-1])
    assert not bool(short_ok[-1])

    baseline_down = np.linspace(103.0, 100.0, 720)
    long_ok, short_ok = htf_regime_allows(baseline_down, baseline_down)
    assert not bool(long_ok[-1])
    assert bool(short_ok[-1])


def test_confirmation_displacement_and_tightened_defaults() -> None:
    opens = np.array([100.0, 100.0, 100.0])
    closes = np.array([99.0, 100.5, 99.5])
    previous = np.array([np.nan, 99.0, 100.5])
    bullish, bearish = displacement_flags(opens, closes, previous)
    assert bullish.tolist() == [False, True, False]
    assert bearish.tolist() == [False, False, True]

    config = StrategyConfig()
    assert config.stretch_mult == 2.5
    assert config.wick_fraction == 0.45
    assert config.min_confirm == 3
    assert config.htf_window == 1440
    assert config.required_halo >= 736


def test_sample_generator_and_metadata(tmp_path: Path) -> None:
    path = tmp_path / "sample.parquet"
    written = generate_sample(path, 2_000, batch_size=500)
    assert written == 2_000
    assert parquet_row_count(path) == 2_000
    assert build_lazy_frame(path).collect_schema()["timestamp"] == pl.Int64
