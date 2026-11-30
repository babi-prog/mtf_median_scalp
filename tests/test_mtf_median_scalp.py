"""Invariants for the MTF Composite Median Scalper V2.

Covers V1/V2 halo exactness, Z-score and HTF gates, causality, fixed-lot
friction, Mode C/D asymmetric exits, the Exness margin guard and the Windows
OS working-set audit.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "1")

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest import generate_sample  # noqa: E402
from core.data_loader import (  # noqa: E402
    StreamingParquetLoader,
    build_lazy_frame,
    clean_frame,
    iter_halo_chunks,
)
from core.engine import EngineConfig, ExecutionEngine  # noqa: E402
from core.metrics import get_peak_rss_mb, trim_working_set  # noqa: E402
from strategies.mtf_median_scalp import (  # noqa: E402
    MtfMedianScalpStrategy,
    StrategyConfig,
    generate_signals,
    required_halo,
)

BASE_TS = 1_600_000_000_000
MINUTE = 60_000
HALO_V1 = 1472
HALO_V2 = 1536
OUTPUT_COLUMNS = [
    "ts_ms",
    "open",
    "high",
    "low",
    "close",
    "composite_median",
    "signal",
]


def _synthetic_frame(rows: int, seed: int = 11) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    index = np.arange(rows, dtype=np.float64)
    close = 30_000.0 + 750.0 * np.sin(index / 67.0) + rng.normal(0, 28.0, rows)
    open_price = np.concatenate(([close[0]], close[:-1])) + rng.normal(0, 9.0, rows)
    wick = 4.0 + rng.exponential(28.0, rows)
    return pl.DataFrame(
        {
            "ts_ms": BASE_TS + np.arange(rows, dtype=np.int64) * MINUTE,
            "open": np.round(open_price, 2),
            "high": np.round(np.maximum(open_price, close) + wick, 2),
            "low": np.round(np.minimum(open_price, close) - wick, 2),
            "close": np.round(close, 2),
            "volume": rng.uniform(1.0, 30.0, rows),
        },
        schema={
            "ts_ms": pl.Int64,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
        },
    )


def _v2_frame(rows: int = 1750, seed: int = 14) -> pl.DataFrame:
    """Oscillating frame with both stretch and HTF-gate conflicts present."""

    rng = np.random.default_rng(seed)
    index = np.arange(rows)
    close = 30_000.0 + 900.0 * np.sin(index / 47.0) + rng.normal(0, 45.0, rows)
    open_price = np.concatenate(([close[0]], close[:-1])) + rng.normal(0, 25.0, rows)
    wick = 2.0 + rng.exponential(8.0, rows)
    return pl.DataFrame(
        {
            "timestamp": BASE_TS + index.astype(np.int64) * MINUTE,
            "open": open_price,
            "high": np.maximum(open_price, close) + wick,
            "low": np.minimum(open_price, close) - wick,
            "close": close,
            "volume": np.ones(rows),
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


def _signal_frame(
    n: int,
    *,
    signal_index: int = 1,
    side: int = 1,
    open_px: float = 10_000.0,
    high: float = 10_010.0,
    low: float = 9_990.0,
    close: float = 10_000.0,
    composite_px: float | None = None,
) -> pl.DataFrame:
    signals = np.zeros(n, dtype=np.int8)
    signals[signal_index] = side
    opens = np.full(n, open_px, dtype=np.float64)
    highs = np.full(n, high, dtype=np.float64)
    lows = np.full(n, low, dtype=np.float64)
    closes = np.full(n, close, dtype=np.float64)
    composite = np.full(
        n, open_px if composite_px is None else composite_px, dtype=np.float64
    )
    return pl.DataFrame(
        {
            "ts_ms": BASE_TS + np.arange(n, dtype=np.int64) * MINUTE,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "composite_median": composite,
            "signal": signals,
        },
        schema={
            "ts_ms": pl.Int64,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "composite_median": pl.Float64,
            "signal": pl.Int8,
        },
    )


def _fixed_config(
    risk_mode: str, capital: float = 100.0, **overrides: object
) -> EngineConfig:
    values: dict[str, object] = {
        "capital": capital,
        "fee_bps": 5.0,
        "max_leverage": 200.0,
        "lot_size": 0.02,
        "risk_mode": risk_mode,
        "spread_pips": 2.0,
        "pip_size": 1.0,
        "tp_usd": 1.50,
        "sl_usd": 3.00,
    }
    values.update(overrides)
    return EngineConfig(**values)  # type: ignore[arg-type]


def _at(engine: ExecutionEngine, index: int, **overrides: object) -> None:
    """Feed one synthetic bar at absolute minute ``index``."""

    frame = _signal_frame(1, signal_index=0, side=0, **overrides).with_columns(
        pl.lit(BASE_TS + index * MINUTE).alias("ts_ms"),
        pl.lit(0, dtype=pl.Int8).alias("signal"),
    )
    engine.consume(frame)


# ---------------------------------------------------------------------------
# 1. Halo / chunk exactness
# ---------------------------------------------------------------------------
def test_1440_bar_chunk_halo_bit_exactness(tmp_path: Path) -> None:
    source = _synthetic_frame(4_800)
    path = tmp_path / "halo.parquet"
    source.write_parquet(path, compression="zstd")

    strategy = MtfMedianScalpStrategy(StrategyConfig(v2_filters=False))
    unchunked = strategy.generate_signals(source, 0)

    parts: list[pl.DataFrame] = []
    for chunk, valid_start_idx in iter_halo_chunks(
        path, chunk_size=1500, halo_bars=strategy.required_halo()
    ):
        parts.append(strategy.generate_signals(chunk, valid_start_idx))
    chunked = pl.concat(parts, how="vertical")

    assert chunked.height == unchunked.height
    assert chunked.columns == OUTPUT_COLUMNS
    np.testing.assert_allclose(
        chunked["composite_median"].to_numpy(),
        unchunked["composite_median"].to_numpy(),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_array_equal(
        chunked["signal"].to_numpy(), unchunked["signal"].to_numpy()
    )
    np.testing.assert_array_equal(
        chunked["ts_ms"].to_numpy(), unchunked["ts_ms"].to_numpy()
    )


def test_halo_v1_compatibility_and_v2_1536_adoption(tmp_path: Path) -> None:
    # V1 baseline remains exactly 1440 + 32 bars.
    assert required_halo(StrategyConfig(v2_filters=False)) == HALO_V1
    assert StrategyConfig(v2_filters=False).required_halo == HALO_V1

    # V2: 1440 + max(60, 15) + 32 = 1532, aligned up to 1536.
    assert required_halo() == HALO_V2
    assert required_halo(StrategyConfig(z_window=64)) == HALO_V2
    assert StrategyConfig().required_halo == HALO_V2
    strategy = MtfMedianScalpStrategy()
    assert strategy.required_halo() == HALO_V2

    path = tmp_path / "loader.parquet"
    _synthetic_frame(2_000).write_parquet(path, compression="zstd")
    loader = StreamingParquetLoader(path, chunk_size=1000, strategy=strategy)
    assert loader.halo_bars == HALO_V2
    first_chunk, start = next(iter(loader))
    assert first_chunk.height == 1000
    assert start == 0

    v1_loader = StreamingParquetLoader(
        path, chunk_size=1000, strategy=MtfMedianScalpStrategy(StrategyConfig(v2_filters=False))
    )
    assert v1_loader.halo_bars == HALO_V1


def test_1536_bar_halo_bit_exactness(tmp_path: Path) -> None:
    source = _v2_frame(4_800, seed=7)
    path = tmp_path / "v2_halo.parquet"
    source.write_parquet(path, compression="zstd")

    strategy = MtfMedianScalpStrategy()
    unchunked = strategy.generate_signals(source, 0)

    parts: list[pl.DataFrame] = []
    for chunk, valid_start_idx in iter_halo_chunks(
        path, chunk_size=1600, halo_bars=HALO_V2
    ):
        parts.append(strategy.generate_signals(chunk, valid_start_idx))
    chunked = pl.concat(parts, how="vertical")

    assert chunked.height == unchunked.height == 4_800
    assert chunked.columns == OUTPUT_COLUMNS
    assert chunked["signal"].sum() > 0
    np.testing.assert_allclose(
        chunked["composite_median"].to_numpy(),
        unchunked["composite_median"].to_numpy(),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_array_equal(
        chunked["signal"].to_numpy(), unchunked["signal"].to_numpy()
    )
    np.testing.assert_array_equal(
        chunked["ts_ms"].to_numpy(), unchunked["ts_ms"].to_numpy()
    )


def test_minimal_schema_and_warmup_suppression() -> None:
    frame = _synthetic_frame(1_600)
    result = generate_signals(frame, 0)
    assert result.columns == OUTPUT_COLUMNS
    # A 1440-bar rolling window cannot be complete before row index 1439.
    assert result["composite_median"].null_count() == 1439
    assert set(result["signal"][:1440].to_numpy()) <= {0}
    assert result["composite_median"].dtype == pl.Float64


# ---------------------------------------------------------------------------
# 2. V2 Z-score stretch filter
# ---------------------------------------------------------------------------
def _zscores(output: pl.DataFrame, frame: pl.DataFrame) -> np.ndarray:
    composite = output["composite_median"].to_numpy()
    distance = frame["close"].to_numpy() - composite
    std = np.array(
        [
            np.std(distance[i - 59 : i + 1], ddof=1) if i >= 59 else np.nan
            for i in range(len(distance))
        ]
    )
    return distance / (std + 1e-9)


def test_zscore_stretch_filter_blocks_mild_moves_and_allows_extremes() -> None:
    frame = _v2_frame()
    baseline = generate_signals(frame, 0, StrategyConfig(v2_filters=False))
    refined = generate_signals(frame, 0)
    z = _zscores(refined, frame)

    valid = slice(1500, None)
    base_sig = baseline["signal"].to_numpy()[valid]
    v2_sig = refined["signal"].to_numpy()[valid]
    z_valid = z[valid]

    mild = (np.abs(z_valid) <= 2.0) & (base_sig != 0)
    long_stretch = (z_valid < -2.0) & (base_sig == 1) & (v2_sig == 1)
    short_stretch = (z_valid > 2.0) & (base_sig == -1) & (v2_sig == -1)

    assert mild.sum() > 0, "fixture needs mild reversal bars"
    assert long_stretch.sum() > 0, "fixture needs long stretch bars"
    assert short_stretch.sum() > 0, "fixture needs short stretch bars"
    np.testing.assert_array_equal(v2_sig[mild], np.zeros(mild.sum(), dtype=np.int8))
    assert np.all(np.abs(z_valid[v2_sig != 0]) > 2.0)


def test_zero_variance_distance_cannot_produce_infinite_zscore() -> None:
    rows = 1_600
    high = np.full(rows, 30_200.0)
    low = np.full(rows, 29_600.0)
    close = np.full(rows, 29_800.0)  # constant -100 from the 29,900 composite
    open_price = np.full(rows, 30_000.0)
    # Alternate bearish/bullish bodies so every other bar has a valid turn.
    open_price[1_550::2] = 29_600.0
    open_price[1_551::2] = 30_000.0
    frame = pl.DataFrame(
        {
            "ts_ms": BASE_TS + np.arange(rows, dtype=np.int64) * MINUTE,
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.ones(rows),
        },
        schema={
            "ts_ms": pl.Int64,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
        },
    )
    cfg = StrategyConfig(min_body_ratio=0.3, displacement_mult=0.5)
    baseline = generate_signals(frame, 0, StrategyConfig(
        min_body_ratio=0.3, displacement_mult=0.5, v2_filters=False
    ))
    refined = generate_signals(frame, 0, cfg)

    assert np.count_nonzero(baseline["signal"][1_550:].to_numpy() == 1) > 0
    assert set(refined["signal"][1_550:].to_numpy()) <= {0}
    assert refined["composite_median"][1_550] == pytest.approx(29_900.0)


# ---------------------------------------------------------------------------
# 3. HTF regime guard
# ---------------------------------------------------------------------------
def _midpoint_np(
    high: np.ndarray, low: np.ndarray, window: int
) -> np.ndarray:
    result = np.full(len(high), np.nan)
    for i in range(window - 1, len(high)):
        result[i] = (high[i - window + 1 : i + 1].max() + low[i - window + 1 : i + 1].min()) / 2.0
    return result


def test_htf_regime_trend_guard_blocks_countertrend_entries() -> None:
    frame = _v2_frame()
    baseline = generate_signals(frame, 0, StrategyConfig(v2_filters=False))
    refined = generate_signals(frame, 0)
    z = _zscores(refined, frame)

    high = frame["high"].to_numpy()
    low = frame["low"].to_numpy()
    m_1d = _midpoint_np(high, low, 1440)
    m_6h = _midpoint_np(high, low, 360)
    slope = 15
    d_1d = np.full(len(frame), np.nan)
    d_6h = np.full(len(frame), np.nan)
    d_1d[slope:] = m_1d[slope:] - m_1d[:-slope]
    d_6h[slope:] = m_6h[slope:] - m_6h[:-slope]

    bear = (d_1d < 0.0) | ((d_1d == 0.0) & (d_6h < 0.0))
    bull = (d_1d > 0.0) | ((d_1d == 0.0) & (d_6h > 0.0))
    valid = slice(1500, None)
    base_sig = baseline["signal"].to_numpy()[valid]
    v2_sig = refined["signal"].to_numpy()[valid]
    z_valid = z[valid]

    blocked_longs = (z_valid < -2.0) & (base_sig == 1) & bear[valid]
    blocked_shorts = (z_valid > 2.0) & (base_sig == -1) & bull[valid]
    assert blocked_longs.sum() > 0, "fixture needs bearish-regime long setups"
    assert blocked_shorts.sum() > 0, "fixture needs bullish-regime short setups"
    np.testing.assert_array_equal(
        v2_sig[blocked_longs], np.zeros(blocked_longs.sum(), dtype=np.int8)
    )
    np.testing.assert_array_equal(
        v2_sig[blocked_shorts], np.zeros(blocked_shorts.sum(), dtype=np.int8)
    )
    assert not np.any((v2_sig == 1) & bear[valid])
    assert not np.any((v2_sig == -1) & bull[valid])


# ---------------------------------------------------------------------------
# 4. Zero lookahead
# ---------------------------------------------------------------------------
def test_v2_zero_lookahead_and_next_bar_spread_fill() -> None:
    frame = _v2_frame()
    strategy = MtfMedianScalpStrategy()
    before = strategy.generate_signals(frame, 0)
    t = 1_600

    mutated = frame.with_columns(
        pl.when(pl.int_range(pl.len()) > t)
        .then(pl.col("open") * 5.0)
        .otherwise(pl.col("open")).alias("open"),
        pl.when(pl.int_range(pl.len()) > t)
        .then(pl.col("high") * 5.0)
        .otherwise(pl.col("high")).alias("high"),
        pl.when(pl.int_range(pl.len()) > t)
        .then(pl.col("low") * 5.0)
        .otherwise(pl.col("low")).alias("low"),
        pl.when(pl.int_range(pl.len()) > t)
        .then(pl.col("close") * 5.0)
        .otherwise(pl.col("close")).alias("close"),
    )
    after = strategy.generate_signals(mutated, 0)
    assert after["signal"][t] == before["signal"][t]
    assert after["composite_median"][t] == before["composite_median"][t]

    signals = before["signal"].to_numpy()
    first = int(np.flatnonzero(signals != 0)[0])
    assert first >= 1440
    engine = ExecutionEngine(_fixed_config("guarded"))
    engine.consume(before.slice(0, first + 2))
    position = engine._position
    assert position is not None
    assert position.entry_ts == BASE_TS + (first + 1) * MINUTE
    expected_open = float(before["open"][first + 1])
    expected_fill = (
        expected_open + 1.0 if position.side == 1 else expected_open - 1.0
    )
    assert position.entry_fill == pytest.approx(expected_fill)


# ---------------------------------------------------------------------------
# 5. Mode A / Mode B baselines
# ---------------------------------------------------------------------------
def test_signal_fills_next_bar_open_with_bid_ask_spread() -> None:
    engine = ExecutionEngine(_fixed_config("unbounded"))
    engine.consume(_signal_frame(4, signal_index=1, side=1))
    position = engine._position
    assert position is not None
    assert position.entry_ts == BASE_TS + 2 * MINUTE
    assert position.entry_fill == pytest.approx(10_000.0 + 1.0)
    assert position.tp_fill == pytest.approx(position.entry_fill + 1.50 / 0.02)
    assert position.sl_fill is None
    assert math_isfinite(position.liq_fill)


def math_isfinite(value: float | None) -> bool:
    return value is not None and np.isfinite(value)


def test_mode_a_liquidation_clamps_equity_and_halts_entries() -> None:
    engine = ExecutionEngine(_fixed_config("unbounded"))
    engine.consume(_signal_frame(3, signal_index=1, side=1))
    position = engine._position
    assert position is not None
    liq_fill = float(position.liq_fill)
    assert liq_fill < position.entry_fill

    _at(
        engine,
        3,
        open_px=6_000.0,
        high=6_100.0,
        low=liq_fill - 10.0,
        close=5_000.0,
    )
    trades = engine.finalize()
    assert len(trades) == 1
    trade = trades[0]
    assert trade.exit_reason == "LIQUIDATION"
    assert trade.exit_price == pytest.approx(liq_fill)
    assert engine.equity == 0.0
    assert engine.blown_account is True
    assert engine.status == "LIQUIDATED"

    engine.consume(_signal_frame(1, signal_index=0, side=1))
    assert len(engine.trades) == 1


def test_mode_a_intrabar_liquidation_beats_take_profit() -> None:
    engine = ExecutionEngine(_fixed_config("unbounded"))
    engine.consume(_signal_frame(3, signal_index=1, side=1))
    position = engine._position
    assert position is not None
    _at(
        engine,
        3,
        high=position.tp_fill + 50.0,
        low=float(position.liq_fill) - 10.0,
    )
    assert engine.finalize()[0].exit_reason == "LIQUIDATION"


def test_mode_b_intrabar_tie_prefers_stop_loss() -> None:
    engine = ExecutionEngine(_fixed_config("guarded"))
    engine.consume(_signal_frame(3, signal_index=1, side=1))
    position = engine._position
    assert position is not None
    assert position.sl_fill == pytest.approx(position.entry_fill - 3.00 / 0.02)
    assert position.liq_fill is None

    _at(engine, 3, high=position.tp_fill + 50.0, low=position.sl_fill - 50.0)
    trade = engine.finalize()[0]
    assert trade.exit_reason == "SL"  # baseline Mode B SL-first tie-breaker
    assert trade.exit_price == pytest.approx(position.sl_fill)
    assert trade.gross_pnl == pytest.approx(-3.00)
    assert engine.blown_account is False


def test_mode_b_r_multiple_uses_exact_fixed_risk() -> None:
    engine = ExecutionEngine(_fixed_config("guarded"))
    engine.consume(_signal_frame(3, signal_index=1, side=1))
    position = engine._position
    assert position is not None
    # The stop fill is far below the fixed TP, so touch the stop without
    # touching TP to verify the -$3.00 fixed loss.
    _at(engine, 3, high=position.sl_fill + 10.0, low=position.sl_fill - 50.0)
    trade = engine.finalize()[0]
    assert trade.exit_reason == "SL"
    assert trade.gross_pnl == pytest.approx(-3.00)
    assert trade.r_multiple == pytest.approx(trade.net_pnl / 3.00)
    assert engine.blown_account is False


def test_fixed_lot_spread_and_fees_are_tracked_separately() -> None:
    engine = ExecutionEngine(_fixed_config("guarded"))
    engine.consume(_signal_frame(4, signal_index=1, side=1))
    trade = engine.finalize()[0]
    assert trade.exit_price == pytest.approx(10_000.0 - 1.0)
    assert trade.total_spread_cost_usd == pytest.approx(0.02 * 2.0)
    assert trade.total_fees_usd == pytest.approx(
        trade.entry_price * 0.02 * 0.0005 + trade.exit_price * 0.02 * 0.0005
    )
    assert trade.fees == pytest.approx(trade.total_fees_usd)
    assert trade.bars_held >= 1


def test_cross_chunk_position_and_pending_continuity() -> None:
    engine = ExecutionEngine(_fixed_config("guarded"))
    engine.consume(_signal_frame(2, signal_index=1, side=1))
    assert engine._position is None
    assert engine._pending is not None

    engine.consume(
        _signal_frame(1, signal_index=0, side=0).with_columns(
            (pl.lit(BASE_TS + 2 * MINUTE)).alias("ts_ms")
        )
    )
    position = engine._position
    assert position is not None
    assert position.entry_ts == BASE_TS + 2 * MINUTE

    engine.consume(
        _signal_frame(1, signal_index=0, side=0).with_columns(
            (pl.lit(BASE_TS + 3 * MINUTE)).alias("ts_ms")
        )
    )
    assert engine._position is position
    assert position.bars_held == 2
    trade = engine.finalize()[0]
    assert trade.bars_held == 2
    assert trade.exit_ts == BASE_TS + 3 * MINUTE


# ---------------------------------------------------------------------------
# 6. Mode C / Mode D asymmetric execution
# ---------------------------------------------------------------------------
def _mode_c_engine() -> ExecutionEngine:
    return ExecutionEngine(
        _fixed_config(
            "mode_c", tp_usd=4.50, sl_usd=2.25, dynamic_composite_tp=True
        )
    )


def test_mode_c_dynamic_composite_tp_extends_fixed_floor() -> None:
    engine = _mode_c_engine()
    engine.consume(_signal_frame(3, signal_index=1, side=1))
    position = engine._position
    assert position is not None
    assert position.tp_fill == pytest.approx(position.entry_fill + 4.50 / 0.02)
    assert position.sl_fill == pytest.approx(position.entry_fill - 2.25 / 0.02)

    # Live composite is well above the fixed TP fill: target is extended.
    _at(
        engine,
        3,
        composite_px=position.tp_fill + 75.0,
        high=position.tp_fill + 100.0,
        low=position.sl_fill + 2.0,
    )
    trade = engine.finalize()[0]
    assert trade.exit_reason == "TP_COMPOSITE"
    assert trade.exit_price == pytest.approx(position.tp_fill + 75.0)
    assert trade.gross_pnl == pytest.approx(0.02 * 75.0 + 4.50)
    assert trade.r_multiple == pytest.approx(trade.net_pnl / 2.25)


def test_mode_c_fixed_floor_and_stop_first_intrabar_tie() -> None:
    engine = _mode_c_engine()
    engine.consume(_signal_frame(3, signal_index=1, side=1))
    position = engine._position
    assert position is not None

    # Composite is closer than the fixed TP: the +$4.50 floor is retained.
    _at(
        engine,
        3,
        composite_px=10_100.0,
        high=position.tp_fill + 10.0,
        low=position.sl_fill + 2.0,
    )
    trade = engine.finalize()[0]
    assert trade.exit_reason == "TP_FIXED"
    assert trade.exit_price == pytest.approx(position.tp_fill)
    assert trade.gross_pnl == pytest.approx(4.50)

    # Same bar touches both the stop and the extended TP: SL must win.
    tied = _mode_c_engine()
    tied.consume(_signal_frame(3, signal_index=1, side=1))
    p2 = tied._position
    assert p2 is not None
    _at(
        tied,
        3,
        composite_px=p2.tp_fill + 75.0,
        high=p2.tp_fill + 100.0,
        low=p2.sl_fill - 50.0,
    )
    trade2 = tied.finalize()[0]
    assert trade2.exit_reason == "SL"
    assert trade2.gross_pnl == pytest.approx(-2.25)
    assert trade2.r_multiple == pytest.approx(trade2.net_pnl / 2.25)


def test_mode_d_fixed_3r_and_conservative_tie() -> None:
    engine = ExecutionEngine(
        _fixed_config("mode_d", tp_usd=6.00, sl_usd=2.00, dynamic_composite_tp=False)
    )
    engine.consume(_signal_frame(3, signal_index=1, side=1))
    position = engine._position
    assert position is not None
    assert position.tp_fill == pytest.approx(position.entry_fill + 6.00 / 0.02)
    assert position.sl_fill == pytest.approx(position.entry_fill - 2.00 / 0.02)

    # Even with a high composite, Mode D must ignore it (fixed 3R target).
    _at(
        engine,
        3,
        composite_px=position.tp_fill + 500.0,
        high=position.tp_fill + 600.0,
        low=position.sl_fill + 2.0,
    )
    trade = engine.finalize()[0]
    assert trade.exit_reason == "TP_FIXED"
    assert trade.gross_pnl == pytest.approx(6.00)
    assert trade.r_multiple == pytest.approx(trade.net_pnl / 2.00)

    tied = ExecutionEngine(
        _fixed_config("mode_d", tp_usd=6.00, sl_usd=2.00, dynamic_composite_tp=False)
    )
    tied.consume(_signal_frame(3, signal_index=1, side=1))
    p2 = tied._position
    assert p2 is not None
    _at(tied, 3, high=p2.tp_fill + 50.0, low=p2.sl_fill - 50.0)
    trade2 = tied.finalize()[0]
    assert trade2.exit_reason == "SL"
    assert trade2.gross_pnl == pytest.approx(-2.00)


# ---------------------------------------------------------------------------
# 7. Exness 1:200 margin guard
# ---------------------------------------------------------------------------
def test_exness_margin_guard_blocks_undersized_equity() -> None:
    engine = ExecutionEngine(_fixed_config("guarded", capital=0.50))
    engine.consume(_signal_frame(4, signal_index=1, side=1))
    assert engine._position is None
    assert engine.skipped_entries >= 1
    assert engine.finalize() == ()

    funded = ExecutionEngine(_fixed_config("guarded", capital=100.0))
    funded.consume(_signal_frame(4, signal_index=1, side=1))
    assert funded._position is not None
    required_margin = funded._position.entry_fill * 0.02 / 200.0
    assert required_margin < funded.equity


# ---------------------------------------------------------------------------
# 8. OS working-set audit
# ---------------------------------------------------------------------------
def test_peak_rss_mb_reports_real_os_measurement() -> None:
    measured = get_peak_rss_mb()
    assert measured > 0.0
    assert measured < 150.0

    if sys.platform == "win32":
        import ctypes
        import ctypes.wintypes as wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        assert kernel32.K32GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        direct = float(counters.PeakWorkingSetSize) / (1024.0**2)
        assert direct > 0.0
        assert measured <= direct + 2.0


def test_250k_row_smoke_stays_under_150_mb(tmp_path: Path) -> None:
    path = tmp_path / "smoke_250k.parquet"
    rows = generate_sample(path, 250_000, batch_size=100_000)

    strategy = MtfMedianScalpStrategy()
    engine = ExecutionEngine(_fixed_config("unbounded"))
    loader = StreamingParquetLoader(path, chunk_size=100_000, strategy=strategy)
    assert rows == 250_000
    assert loader.halo_bars == HALO_V2

    parts: list[pl.DataFrame] = []
    for chunk, valid_start_idx in loader:
        signals = strategy.generate_signals(chunk, valid_start_idx)
        engine.consume(signals)
        parts.append(signals)
        del signals, chunk
        gc_collect()

    streamed = pl.concat(parts, how="vertical")
    unchunked = strategy.generate_signals(
        clean_frame(build_lazy_frame(path).collect(engine="streaming")), 0
    )
    np.testing.assert_allclose(
        streamed["composite_median"].to_numpy(),
        unchunked["composite_median"].to_numpy(),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_array_equal(
        streamed["signal"].to_numpy(), unchunked["signal"].to_numpy()
    )
    del parts, streamed, unchunked
    gc_collect()

    engine.finalize()
    trim_working_set()
    peak = get_peak_rss_mb()
    assert peak > 0.0
    assert peak < 150.0, f"peak OS working set {peak:.2f} MB breached 150 MB"
    assert len(engine.trades) >= 0
    assert len(engine.equity_snapshots) <= 1_900


def gc_collect() -> None:
    import gc

    gc.collect()
