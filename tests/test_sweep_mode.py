"""Regression tests for the zero-friction raw-edge parameter-sweep primitives."""

from __future__ import annotations

from functools import reduce
from operator import add

import numpy as np
import polars as pl
import pytest

from backtest import SWEEP_CSV_COLUMNS, build_sweep_configs
from strategies.mtf_median_scalp import (
    HORIZONS,
    ExitModel,
    StreamingATR14,
    StreamingSweepEvaluator,
    StreamingV2SweepState,
    SweepBar,
    SweepParamConfig,
    _midpoint,
)


def _arrays(n: int = 1_500) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    close = 30_000.0 + np.cumsum(rng.standard_normal(n) * 8.0)
    high = close + rng.uniform(0.5, 12.0, n)
    low = close - rng.uniform(0.5, 12.0, n)
    return high, low, close


def _bar(
    open_price: float,
    high: float,
    low: float,
    close: float,
    *,
    median: float | None = 100.0,
    prev_median: float | None = 100.0,
    atr: float | None = 2.0,
    htf_trend: int = 0,
    long_setup: bool = False,
    short_setup: bool = False,
    in_is: bool = True,
) -> SweepBar:
    return SweepBar(
        open=open_price,
        high=high,
        low=low,
        close=close,
        median=median,
        prev_median=prev_median,
        atr=atr,
        htf_trend=htf_trend,
        long_setup=long_setup,
        short_setup=short_setup,
        in_is=in_is,
    )


def _cfg(
    exit_type: ExitModel = ExitModel.EXIT_B_FIXED_1_5R,
    *,
    trend_filter: bool = False,
    z_thresh: float = 1.5,
) -> SweepParamConfig:
    return SweepParamConfig(
        z_thresh=z_thresh,
        z_window=30,
        exit_type=exit_type,
        trend_filter=trend_filter,
        notional_usd=100.0,
    )


def _open_long(
    evaluator: StreamingSweepEvaluator,
    *,
    entry: float = 100.0,
    atr: float = 2.0,
    in_is: bool = True,
    entry_prev_median: float | None = None,
) -> None:
    """Signal on one bar, then fill at the next bar's open."""

    previous_median = (
        entry + 2.0 if entry_prev_median is None else entry_prev_median
    )
    evaluator.on_bar(
        _bar(99.0, 100.5, 98.5, 99.0, long_setup=True, atr=atr, in_is=in_is),
        -2.0,
    )
    evaluator.on_bar(
        _bar(
            entry,
            entry + 0.5,
            entry - 0.5,
            entry,
            prev_median=previous_median,
            atr=atr,
            in_is=in_is,
        ),
        0.0,
    )
    assert evaluator.pos_side == 1
    assert evaluator.entry_price == pytest.approx(entry)


def test_sweep_grid_is_full_cartesian_product() -> None:
    configs = build_sweep_configs()
    assert len(configs) == 90
    assert len(
        {
            (c.z_thresh, c.z_window, c.exit_type, c.trend_filter)
            for c in configs
        }
    ) == 90
    assert {c.z_thresh for c in configs} == {1.2, 1.5, 1.8, 2.0, 2.5}
    assert {c.z_window for c in configs} == {30, 60, 120}
    assert {c.exit_type for c in configs} == set(ExitModel)
    assert {c.trend_filter for c in configs} == {True, False}
    assert all(c.atr_period == 14 for c in configs)
    # Legacy fields remain present but no longer define risk.
    assert all(c.sl_usd == 2.00 and c.risk_unit_usd == 2.00 for c in configs)


def test_zero_friction_clears_every_cost() -> None:
    evaluator = StreamingSweepEvaluator(
        _cfg(ExitModel.EXIT_C_FIXED_2_0R), zero_friction=True
    )
    assert evaluator.fee_rate == 0.0
    assert evaluator.slippage_rate == 0.0
    assert evaluator.spread_usd == 0.0

    live = StreamingSweepEvaluator(
        _cfg(ExitModel.EXIT_C_FIXED_2_0R), zero_friction=False
    )
    assert live.fee_rate > 0.0 and live.slippage_rate > 0.0 and live.spread_usd > 0.0


def test_summary_row_matches_csv_contract() -> None:
    row = StreamingSweepEvaluator(_cfg(trend_filter=True)).summary_row()
    assert list(row) == SWEEP_CSV_COLUMNS
    assert row["Trend_Filter"] == "Enabled"
    assert row["Exit_Type"] == "Exit_B_1.5R"
    assert row["Edge_Flag"] == ""


def test_streaming_composite_matches_polars_reference() -> None:
    high, low, close = _arrays()
    frame = pl.DataFrame({"high": high, "low": low, "close": close})
    midpoints = tuple(_midpoint(window) for _, window in HORIZONS)
    reference = (
        frame.select((reduce(add, midpoints) / 9.0).alias("comp"))["comp"]
        .to_numpy()
    )

    state = StreamingV2SweepState()
    max_error = 0.0
    for i in range(len(close)):
        median, _, _, _, _, _, _ = state.update(
            float(close[i]), float(high[i]), float(low[i]), float(close[i])
        )
        if median is not None:
            max_error = max(max_error, abs(median - float(reference[i])))
    assert max_error < 1e-9


def test_streaming_atr_is_wilder_and_has_nonzero_floor() -> None:
    atr = StreamingATR14(period=3, floor_usd=0.01)
    assert atr.update(10.0, 8.0, 9.0) is None
    assert atr.update(11.0, 9.0, 10.0) is None
    assert atr.update(12.0, 10.0, 11.0) == pytest.approx(2.0)
    # Next true range: max(2, |13-11|, |9-11|) = 2 -> Wilder stays at 2.
    assert atr.update(13.0, 11.0, 12.0) == pytest.approx(2.0)

    flat = StreamingATR14(period=2, floor_usd=0.01)
    flat.update(100.0, 100.0, 100.0)
    assert flat.update(100.0, 100.0, 100.0) == pytest.approx(0.01)


def test_signal_fills_next_bar_open_never_signal_bar_wick() -> None:
    evaluator = StreamingSweepEvaluator(_cfg(), zero_friction=True)
    signal_bar = _bar(
        99.0, 120.0, 90.0, 99.0, long_setup=True, atr=2.0
    )
    evaluator.on_bar(signal_bar, -2.0)
    # Signal bar itself must not fill despite its huge wick.
    assert evaluator.pos_side == 0
    assert evaluator.pending_side == 1
    assert evaluator.trades == 0

    evaluator.on_bar(
        _bar(101.0, 102.0, 100.0, 101.5, atr=2.0), 0.0
    )
    assert evaluator.pos_side == 1
    assert evaluator.entry_price == pytest.approx(101.0)
    assert evaluator.sl_price == pytest.approx(99.0)
    assert evaluator.tp_price == pytest.approx(104.0)


def test_pessimistic_sl_wins_when_sl_and_tp_both_trigger() -> None:
    evaluator = StreamingSweepEvaluator(_cfg(), zero_friction=True)
    _open_long(evaluator, entry=100.0, atr=2.0)

    # Low pierces -1R (98) and high pierces +1.5R (103) in one candle.
    evaluator.on_bar(_bar(100.0, 104.0, 97.0, 99.0), 0.0)
    assert evaluator.is_ledger.trades == 1
    assert evaluator.is_ledger.wins == 0
    assert evaluator.is_ledger.sum_r == pytest.approx(-1.0)
    # 1R == one ATR(14) in USD per position: qty 1 -> -$2.
    assert evaluator.net_pnl == pytest.approx(-2.0)


def test_exit_c_uses_2r_target_and_median_exit_uses_prev_bar_level() -> None:
    target = StreamingSweepEvaluator(
        _cfg(ExitModel.EXIT_C_FIXED_2_0R), zero_friction=True
    )
    _open_long(target, entry=100.0, atr=2.0)
    assert target.tp_price == pytest.approx(104.0)
    target.on_bar(_bar(100.0, 104.5, 99.0, 104.0), 0.0)
    assert target.is_ledger.sum_r == pytest.approx(2.0)

    median = StreamingSweepEvaluator(
        _cfg(ExitModel.EXIT_A_MEDIAN), zero_friction=True
    )
    _open_long(median, entry=100.0, atr=2.0)
    # Previous completed bar's median is 102; stop is 98.
    median.on_bar(_bar(100.0, 103.0, 99.0, 101.0, prev_median=102.0), 0.0)
    assert median.is_ledger.trades == 1
    assert median.is_ledger.sum_r == pytest.approx(1.0)

    # Same setup but the bar spans both the stop and the median: SL wins.
    tied = StreamingSweepEvaluator(
        _cfg(ExitModel.EXIT_A_MEDIAN), zero_friction=True
    )
    _open_long(tied, entry=100.0, atr=2.0)
    tied.on_bar(_bar(100.0, 103.0, 97.0, 99.0, prev_median=102.0), 0.0)
    assert tied.is_ledger.trades == 1
    assert tied.is_ledger.sum_r == pytest.approx(-1.0)


def test_trend_gate_blocks_only_active_countertrend() -> None:
    blocked = StreamingSweepEvaluator(
        _cfg(trend_filter=True), zero_friction=True
    )
    blocked.on_bar(
        _bar(99.0, 100.0, 98.0, 99.0, htf_trend=-1, long_setup=True), -2.0
    )
    assert blocked.pending_side == 0

    allowed = StreamingSweepEvaluator(
        _cfg(trend_filter=True), zero_friction=True
    )
    allowed.on_bar(
        _bar(99.0, 100.0, 98.0, 99.0, htf_trend=1, long_setup=True), -2.0
    )
    assert allowed.pending_side == 1


def test_is_and_oos_ledgers_are_chronologically_isolated() -> None:
    evaluator = StreamingSweepEvaluator(_cfg(), zero_friction=True)
    _open_long(evaluator, entry=100.0, atr=2.0, in_is=True)
    evaluator.on_bar(_bar(100.0, 103.5, 99.0, 103.0, in_is=True), 0.0)
    assert evaluator.is_ledger.trades == 1
    assert evaluator.oos_ledger.trades == 0

    _open_long(evaluator, entry=100.0, atr=2.0, in_is=False)
    evaluator.on_bar(_bar(100.0, 103.5, 99.0, 103.0, in_is=False), 0.0)
    assert evaluator.is_ledger.trades == 1
    assert evaluator.oos_ledger.trades == 1

    row = evaluator.summary_row()
    assert row["IS_Trades"] == 1
    assert row["OOS_Trades"] == 1
    assert row["IS_Exp_R"] == pytest.approx(1.5, abs=1e-4)
    assert row["OOS_Exp_R"] == pytest.approx(1.5, abs=1e-4)
    # Only one IS trade, so the min-trades guard keeps it out of [EDGE].
    assert row["Edge_Flag"] == ""


def test_breakeven_fee_bps_matches_roundtrip_notional() -> None:
    evaluator = StreamingSweepEvaluator(_cfg(z_thresh=1.5), zero_friction=True)
    _open_long(evaluator, entry=100.0, atr=2.0)
    evaluator.on_bar(_bar(100.0, 103.5, 99.0, 103.0), 0.0)
    # qty = 100 / 100 = 1; round-trip notional = 100 + 103 = 203.
    expected_bps = 3.0 / 203.0 * 10_000.0
    row = evaluator.summary_row()
    assert row["IS_Gross_PnL"] == pytest.approx(3.0)
    assert row["Max_Breakeven_Fee_bps"] == pytest.approx(expected_bps, abs=1e-3)
