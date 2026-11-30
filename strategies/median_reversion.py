"""Steps 2-3: median equilibrium, dynamic envelopes and exhaustion signals.

Rolling indicators are computed by Polars over one halo-extended chunk.  The
bounded boolean shift chains and cluster anchors are then evaluated with
NumPy vectorised primitives, keeping the materialised column count (and thus
peak RSS) minimal.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import numpy as np
import polars as pl

__all__ = [
    "StrategyConfig",
    "MedianReversionStrategy",
    "htf_regime_allows",
    "displacement_flags",
]

_ROLLING_PARAM = (
    "min_samples"
    if "min_samples" in inspect.signature(pl.Expr.rolling_median).parameters
    else "min_periods"
)


@dataclass(frozen=True)
class StrategyConfig:
    median_slow: int = 720          # 12H on M1
    median_fast: int = 360          # 6H on M1
    std_window: int = 720
    atr_window: int = 60
    body_window: int = 20
    stretch_mult: float = 2.5
    wick_fraction: float = 0.45
    body_mult: float = 1.25
    expansion_mult: float = 1.05
    max_drift_mult: float = 1.5
    envelope: str = "std"
    atr_scale: float = 4.0
    min_confirm: int = 3
    max_confirm: int = 5
    htf_window: int = 1440          # 24H baseline on M1
    htf_lookback: int = 360         # 6H slope used for trend vetoes
    trend_threshold: float = 0.005  # 0.5% baseline move = strong trend
    equilibrium_tol: float = 0.002  # +/-0.2% counts as at equilibrium

    def __post_init__(self) -> None:
        if self.envelope not in {"std", "atr"}:
            raise ValueError("envelope must be 'std' or 'atr'")
        if self.min_confirm < 1 or self.max_confirm < self.min_confirm:
            raise ValueError("require 1 <= min_confirm <= max_confirm")
        if self.stretch_mult <= 0 or self.atr_scale <= 0:
            raise ValueError("stretch_mult and atr_scale must be positive")

    @property
    def required_halo(self) -> int:
        longest = max(
            self.median_slow,
            self.median_fast,
            self.std_window,
            self.atr_window,
            self.body_window,
            self.htf_window,
            self.htf_lookback,
        )
        # 736 is the floor; a 1440-bar HTF baseline needs 1453 to stay exact.
        return max(736, longest + self.max_confirm + 8)


def _roll(expr: pl.Expr, method: str, window: int) -> pl.Expr:
    """Rolling helper that works on both Polars 1.x and 2.x."""

    return getattr(expr, method)(window_size=window, **{_ROLLING_PARAM: window})


def _bounded_streak(reject: np.ndarray, max_confirm: int) -> np.ndarray:
    """Exact consecutive-true length, capped at ``max_confirm + 1``.

    Each lag adds one to bars whose current rejection chain is still intact,
    so a run of length L contributes exactly L (up to the cap).
    """

    count = reject.shape[0]
    streak = np.zeros(count, dtype=np.int8)
    chain = reject.copy()
    shifted = np.zeros(count, dtype=bool)
    for lag in range(max_confirm + 1):
        if lag:
            shifted[:] = False
            shifted[lag:] = reject[:-lag]
            chain = chain & shifted
        streak += chain
    return streak


def _rolling_extreme(values: np.ndarray, window: int, minimum: bool) -> np.ndarray:
    count = values.shape[0]
    result = np.full(count, np.nan, dtype=np.float64)
    if count < window:
        return result
    view = np.lib.stride_tricks.sliding_window_view(values, window)
    result[window - 1 :] = view.min(axis=1) if minimum else view.max(axis=1)
    return result


def displacement_flags(
    open_price: np.ndarray, close: np.ndarray, prev_close: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Bullish / bearish 1-bar confirmation displacement flags."""

    bullish = (close > open_price) & (close > prev_close)
    bearish = (close < open_price) & (close < prev_close)
    return bullish, bearish


def htf_regime_allows(
    close: np.ndarray,
    baseline: np.ndarray,
    lookback: int = 360,
    trend_threshold: float = 0.005,
    equilibrium_tol: float = 0.002,
) -> tuple[np.ndarray, np.ndarray]:
    """Long/short permission masks from the 24H baseline and its slope.

    Longs require price at/above baseline (or within equilibrium tolerance) and
    no strong downtrend; shorts are the mirror image and are vetoed whenever
    the higher baseline is ripping upwards.
    """

    count = baseline.shape[0]
    previous = np.full(count, np.nan, dtype=np.float64)
    if count > lookback:
        previous[lookback:] = baseline[:-lookback]
    with np.errstate(invalid="ignore"):
        slope = baseline - previous
        strong_up = slope > trend_threshold * baseline
        strong_down = slope < -trend_threshold * baseline
        at_equilibrium = np.abs(close - baseline) <= equilibrium_tol * baseline
        long_ok = ((close >= baseline) | at_equilibrium) & ~strong_down
        short_ok = ((close <= baseline) | at_equilibrium) & ~strong_up
    return long_ok, short_ok


class MedianReversionStrategy:
    def __init__(self, config: StrategyConfig | None = None) -> None:
        self.config = config or StrategyConfig()

    def generate_signals(
        self,
        frame: pl.DataFrame,
        valid_start_idx: int = 0,
        *,
        include_row_index: bool = False,
    ) -> pl.DataFrame:
        """Return minimal post-halo columns consumed by the execution engine."""

        cfg = self.config
        result_schema = {
            "timestamp": pl.Int64,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "median_12h": pl.Float64,
            "sl_anchor": pl.Float64,
            "signal": pl.Int8,
        }
        if include_row_index:
            result_schema["_rid"] = pl.Int64
        if frame.height == 0 or valid_start_idx >= frame.height:
            return pl.DataFrame(schema=result_schema)

        close = pl.col("close")
        open_ = pl.col("open")
        body = (close - open_).abs()
        prev_close = close.shift(1).fill_null(close)
        true_range = pl.max_horizontal(
            pl.col("high") - pl.col("low"),
            (pl.col("high") - prev_close).abs(),
            (pl.col("low") - prev_close).abs(),
        )
        dyn_band = (
            _roll(close, "rolling_std", cfg.std_window)
            if cfg.envelope == "std"
            else (_roll(true_range, "rolling_mean", cfg.atr_window) * cfg.atr_scale)
        )

        median_slow = _roll(close, "rolling_median", cfg.median_slow)
        median_fast = _roll(close, "rolling_median", cfg.median_fast)
        body_median = _roll(body, "rolling_median", cfg.body_window)
        candle_range = pl.max_horizontal(pl.col("high") - pl.col("low"), pl.lit(1e-12))
        lower_wick = pl.min_horizontal(close, open_) - pl.col("low")
        upper_wick = pl.col("high") - pl.max_horizontal(close, open_)
        regime_ok = (
            (median_fast - median_slow).abs() <= cfg.max_drift_mult * dyn_band
        )
        failed_expansion = (body <= body_median) | (
            body <= body.shift(1).fill_null(0.0) * cfg.expansion_mult
        )
        long_stretch = (pl.col("low") <= median_slow - cfg.stretch_mult * dyn_band) & (
            close < median_slow
        )
        short_stretch = (pl.col("high") >= median_slow + cfg.stretch_mult * dyn_band) & (
            close > median_slow
        )
        long_reject = (
            (lower_wick >= cfg.wick_fraction * candle_range)
            & (lower_wick >= cfg.body_mult * body)
            & failed_expansion
            & regime_ok
            & long_stretch
        ).fill_null(False)
        short_reject = (
            (upper_wick >= cfg.wick_fraction * candle_range)
            & (upper_wick >= cfg.body_mult * body)
            & failed_expansion
            & regime_ok
            & short_stretch
        ).fill_null(False)

        htf_baseline = _roll(close, "rolling_mean", cfg.htf_window)
        raw_prev_close = close.shift(1)

        indicators = (
            frame.lazy()
            .select(
                [
                    pl.col("timestamp"),
                    pl.col("open"),
                    pl.col("high"),
                    pl.col("low"),
                    pl.col("close"),
                    pl.col("_rid") if include_row_index else pl.lit(0).cast(pl.Int64).alias("_rid"),
                    median_slow.alias("median_12h"),
                    long_reject.alias("_lr"),
                    short_reject.alias("_sr"),
                    raw_prev_close.alias("_prev_close"),
                    htf_baseline.alias("_htf_baseline"),
                ]
            )
            .collect(engine="streaming")
        )

        # Zero-copy NumPy views.  Streaks/anchors are computed on the full
        # halo-extended frame, then sliced, so chunk boundaries are bit-exact.
        count = indicators.height
        o = indicators["open"].to_numpy()
        h = indicators["high"].to_numpy()
        low = indicators["low"].to_numpy()
        c = indicators["close"].to_numpy()
        median_slow_values = indicators["median_12h"].to_numpy()
        prev_close_values = indicators["_prev_close"].to_numpy()
        baseline = indicators["_htf_baseline"].to_numpy()

        long_streak = _bounded_streak(
            indicators["_lr"].to_numpy(), cfg.max_confirm
        )
        short_streak = _bounded_streak(
            indicators["_sr"].to_numpy(), cfg.max_confirm
        )

        anchor_long = np.full(count, np.nan, dtype=np.float64)
        anchor_short = np.full(count, np.nan, dtype=np.float64)
        for length in range(1, cfg.max_confirm + 1):
            long_rows = long_streak == length
            short_rows = short_streak == length
            if long_rows.any():
                anchor_long[long_rows] = _rolling_extreme(low, length, True)[long_rows]
            if short_rows.any():
                anchor_short[short_rows] = _rolling_extreme(h, length, False)[
                    short_rows
                ]

        # Signal at t uses the rejection cluster ending at t-1 plus a 1-bar
        # displacement at t; the engine still fills at t+1 open.
        prior_long_streak = np.zeros(count, dtype=np.int8)
        prior_short_streak = np.zeros(count, dtype=np.int8)
        prior_long_anchor = np.full(count, np.nan, dtype=np.float64)
        prior_short_anchor = np.full(count, np.nan, dtype=np.float64)
        if count > 1:
            prior_long_streak[1:] = long_streak[:-1]
            prior_short_streak[1:] = short_streak[:-1]
            prior_long_anchor[1:] = anchor_long[:-1]
            prior_short_anchor[1:] = anchor_short[:-1]

        bullish, bearish = displacement_flags(o, c, prev_close_values)
        long_htf_ok, short_htf_ok = htf_regime_allows(
            c,
            baseline,
            cfg.htf_lookback,
            cfg.trend_threshold,
            cfg.equilibrium_tol,
        )

        long_valid = (
            (prior_long_streak >= cfg.min_confirm)
            & (prior_long_streak <= cfg.max_confirm)
            & bullish
            & long_htf_ok
        )
        short_valid = (
            (prior_short_streak >= cfg.min_confirm)
            & (prior_short_streak <= cfg.max_confirm)
            & bearish
            & short_htf_ok
        )
        short_valid &= ~long_valid

        signal = np.zeros(count, dtype=np.int8)
        signal[long_valid] = 1
        signal[short_valid] = -1
        sl_anchor = np.where(
            long_valid,
            prior_long_anchor,
            np.where(short_valid, prior_short_anchor, np.nan),
        )

        output = pl.DataFrame(
            {
                "timestamp": indicators["timestamp"],
                "open": o,
                "high": h,
                "low": low,
                "close": c,
                "median_12h": median_slow_values,
                "sl_anchor": sl_anchor,
                "signal": signal,
                "_rid": indicators["_rid"],
            },
            schema={**result_schema, "_rid": pl.Int64},
        ).slice(valid_start_idx)
        return output if include_row_index else output.drop("_rid")
