"""Multi-Timeframe Composite Median Scalper — V2 Refined Institutional Edition.

Nine causal rolling midpoint ranges (1m .. 1D) form a composite equilibrium.
V1 emits a signal on a 1-minute displacement/reversal candle crossing that
equilibrium.  V2 adds two strictly causal confirmations:

* a dynamic Z-score / stretch band measured on ``close - composite_median``;
* a 1D / 6H regime gate using midpoint slopes over a short lookback.

All indicators are native Polars Float64 expressions evaluated on a
halo-extended chunk.  The V1 path is kept byte-for-byte for the baseline Mode B
benchmark and for ``v2_filters=False``.
"""

from __future__ import annotations

import inspect
import math
from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass
from enum import Enum
from functools import reduce
from operator import add
from typing import NamedTuple, Optional

import polars as pl

__all__ = [
    "HORIZONS",
    "StrategyConfig",
    "MtfMedianScalpStrategy",
    "required_halo",
    "generate_signals",
    "ExitModel",
    "SweepParamConfig",
    "RollingZScoreBuffer",
    "StreamingATR14",
    "StreamingMTFState",
    "StreamingV2SweepState",
    "StreamingSweepEvaluator",
    "StreamingScalpEvaluator",
    "SweepBar",
]

# (label, M1 bar count).  Order is part of the public contract: the midpoint
# average is the arithmetic mean over exactly these nine horizons.
HORIZONS: tuple[tuple[str, int], ...] = (
    ("1D", 1440),
    ("12H", 720),
    ("6H", 360),
    ("3H", 180),
    ("1H", 60),
    ("30m", 30),
    ("15m", 15),
    ("3m", 3),
    ("1m", 1),
)

_LONGEST_WINDOW = HORIZONS[0][1]
_V1_HALO_BARS = _LONGEST_WINDOW + 32  # 1472
_HALO_ALIGNMENT = 32
_OUTPUT_COLUMNS = (
    "ts_ms",
    "open",
    "high",
    "low",
    "close",
    "composite_median",
    "signal",
)
_OUTPUT_SCHEMA: dict[str, pl.DataType] = {
    "ts_ms": pl.Int64,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "composite_median": pl.Float64,
    "signal": pl.Int8,
}


def required_halo(cfg: StrategyConfig | None = None) -> int:
    """Bars of lookback needed for an exactly reproducible indicator set.

    V1 needs only the 1440-bar midpoint window (1472 with safety).  V2 also
    needs ``z_window`` bars of ``distance`` history *after* the midpoint warms
    up, plus the HTF slope lookback; the result is rounded up to 32 bars.
    """

    config = cfg or StrategyConfig()
    if not config.v2_filters:
        return _V1_HALO_BARS
    raw = _LONGEST_WINDOW + max(config.z_window, config.htf_slope_bars) + 32
    return int(-(-raw // _HALO_ALIGNMENT) * _HALO_ALIGNMENT)


@dataclass(frozen=True)
class StrategyConfig:
    """Signal parameters.  Defaults are the published V2 experimental profile."""

    min_body_ratio: float = 0.55
    displacement_mult: float = 1.20
    body_window: int = 20
    eps: float = 1e-12
    # --- V2 refinements -----------------------------------------------------
    v2_filters: bool = True
    z_window: int = 60
    z_threshold: float = 2.0
    htf_slope_bars: int = 15
    z_eps: float = 1e-9

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_body_ratio <= 1.0:
            raise ValueError("min_body_ratio must be in [0, 1]")
        if self.displacement_mult <= 0:
            raise ValueError("displacement_mult must be positive")
        if self.body_window < 1:
            raise ValueError("body_window must be positive")
        if self.eps <= 0:
            raise ValueError("eps must be positive")
        if self.z_window < 1:
            raise ValueError("z_window must be positive")
        if self.z_threshold <= 0:
            raise ValueError("z_threshold must be positive")
        if self.htf_slope_bars < 1:
            raise ValueError("htf_slope_bars must be positive")
        if self.z_eps <= 0:
            raise ValueError("z_eps must be positive")

    @property
    def required_halo(self) -> int:
        """Property form used by the generic halo loader/backtest harness."""

        return required_halo(self)


def _rolling(expr: pl.Expr, method: str, window: int) -> pl.Expr:
    """Full-window rolling primitive compatible with Polars 1.x / 2.x."""

    param = (
        "min_samples"
        if "min_samples" in inspect.signature(getattr(pl.Expr, method)).parameters
        else "min_periods"
    )
    return getattr(expr, method)(window_size=window, **{param: window})


def _midpoint(window: int) -> pl.Expr:
    """``(rolling_max(high, w) + rolling_min(low, w)) / 2`` in Float64."""

    high = pl.col("high").cast(pl.Float64)
    low = pl.col("low").cast(pl.Float64)
    return (
        _rolling(high, "rolling_max", window)
        + _rolling(low, "rolling_min", window)
    ) / 2.0


def _candle_conditions(cfg: StrategyConfig) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
    """1m displacement/reversal primitives shared by V1 and V2."""

    close = pl.col("close").cast(pl.Float64)
    open_ = pl.col("open").cast(pl.Float64)
    high = pl.col("high").cast(pl.Float64)
    low = pl.col("low").cast(pl.Float64)

    body = (close - open_).abs()
    body_med = _rolling(body, "rolling_median", cfg.body_window)
    candle_range = pl.max_horizontal(high - low, pl.lit(cfg.eps, dtype=pl.Float64))
    ratio_ok = (body / candle_range) >= cfg.min_body_ratio
    displacement_ok = body >= cfg.displacement_mult * body_med

    prev_close = close.shift(1)
    prev_open = open_.shift(1)
    prev_low = low.shift(1)
    prev_high = high.shift(1)
    bull_turn = (prev_close <= prev_open) | (low < prev_low)
    bear_turn = (prev_close >= prev_open) | (high > prev_high)

    bullish = ((close > open_) & ratio_ok & displacement_ok & bull_turn).fill_null(
        False
    )
    bearish = ((close < open_) & ratio_ok & displacement_ok & bear_turn).fill_null(
        False
    )
    return bullish, bearish, close


def _final_signal(long_signal: pl.Expr, short_signal: pl.Expr) -> pl.Expr:
    return (
        pl.when(long_signal.fill_null(False))
        .then(pl.lit(1, dtype=pl.Int8))
        .when(short_signal.fill_null(False))
        .then(pl.lit(-1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
        .alias("signal")
    )


def _generate_v1(
    df: pl.DataFrame, valid_start_idx: int, cfg: StrategyConfig
) -> pl.DataFrame:
    """Exact V1 baseline trigger path (also used by compare_v2 Mode B)."""

    ts_column = "ts_ms" if "ts_ms" in df.columns else "timestamp"
    midpoints = tuple(_midpoint(window) for _, window in HORIZONS)
    composite = reduce(add, midpoints) / 9.0
    bullish, bearish, close = _candle_conditions(cfg)

    long_signal = (close < composite) & bullish
    short_signal = (close > composite) & bearish

    # Eager evaluation then slice: putting ``slice`` inside a streaming plan
    # reassociates the 9-way Float64 sum differently at some halo offsets.
    selected = df.select(
        pl.col(ts_column).cast(pl.Int64).alias("ts_ms"),
        pl.col("open").cast(pl.Float64).alias("open"),
        pl.col("high").cast(pl.Float64).alias("high"),
        pl.col("low").cast(pl.Float64).alias("low"),
        close.alias("close"),
        composite.alias("composite_median"),
        _final_signal(long_signal, short_signal),
    )
    return selected.slice(max(int(valid_start_idx), 0)).select(_OUTPUT_COLUMNS)


def _generate_v2(
    df: pl.DataFrame, valid_start_idx: int, cfg: StrategyConfig
) -> pl.DataFrame:
    """V2: composite + Z-score stretch + 1D/6H regime gate."""

    ts_column = "ts_ms" if "ts_ms" in df.columns else "timestamp"
    midpoints = tuple(_midpoint(window) for _, window in HORIZONS)
    composite = reduce(add, midpoints) / 9.0
    bullish, bearish, close = _candle_conditions(cfg)

    # Only the two HTF midpoints kept as intermediates; every other horizon
    # lives solely inside the expression graph until the composite is formed.
    base = df.select(
        pl.col(ts_column).cast(pl.Int64).alias("ts_ms"),
        pl.col("open").cast(pl.Float64).alias("open"),
        pl.col("high").cast(pl.Float64).alias("high"),
        pl.col("low").cast(pl.Float64).alias("low"),
        close.alias("close"),
        composite.alias("composite_median"),
        midpoints[0].alias("m_1440"),
        midpoints[2].alias("m_360"),
    )

    slope = cfg.htf_slope_bars
    enriched = base.with_columns(
        (pl.col("close") - pl.col("composite_median")).alias("distance"),
        (pl.col("m_1440") - pl.col("m_1440").shift(slope)).alias("delta_1d"),
        (pl.col("m_360") - pl.col("m_360").shift(slope)).alias("delta_6h"),
        bullish.alias("_bullish"),
        bearish.alias("_bearish"),
    ).with_columns(
        _rolling(
            pl.col("distance"), "rolling_std", cfg.z_window
        ).alias("dist_std")
    ).with_columns(
        (pl.col("distance") / (pl.col("dist_std") + pl.lit(cfg.z_eps))).alias(
            "z_score"
        )
    )

    valid_std = pl.col("dist_std").is_not_null() & (pl.col("dist_std") > 0.0)
    long_stretch = pl.col("z_score") < -cfg.z_threshold
    short_stretch = pl.col("z_score") > cfg.z_threshold

    delta_1d = pl.col("delta_1d")
    delta_6h = pl.col("delta_6h")
    regime_valid = delta_1d.is_not_null() & delta_6h.is_not_null()
    bear_regime = (delta_1d < 0.0) | (
        (delta_1d == 0.0) & (delta_6h < 0.0)
    )
    bull_regime = (delta_1d > 0.0) | (
        (delta_1d == 0.0) & (delta_6h > 0.0)
    )

    long_signal = (
        (pl.col("close") < pl.col("composite_median"))
        & pl.col("_bullish")
        & valid_std
        & long_stretch
        & regime_valid
        & ~bear_regime
    )
    short_signal = (
        (pl.col("close") > pl.col("composite_median"))
        & pl.col("_bearish")
        & valid_std
        & short_stretch
        & regime_valid
        & ~bull_regime
    )

    selected = enriched.with_columns(_final_signal(long_signal, short_signal))
    return selected.slice(max(int(valid_start_idx), 0)).select(_OUTPUT_COLUMNS)


def generate_signals(
    df: pl.DataFrame,
    valid_start_idx: int = 0,
    cfg: StrategyConfig | None = None,
) -> pl.DataFrame:
    """Return the minimal post-halo frame consumed by ``ExecutionEngine``.

    Every intermediate (``m_*``, ``distance``, ``dist_std``, ``z_score``,
    ``delta_1d``, ``delta_6h``) is discarded before the frame is returned.
    """

    config = cfg or StrategyConfig()
    if df.height == 0 or valid_start_idx >= df.height:
        return pl.DataFrame(schema=_OUTPUT_SCHEMA)

    if config.v2_filters:
        return _generate_v2(df, valid_start_idx, config)
    return _generate_v1(df, valid_start_idx, config)


class MtfMedianScalpStrategy:
    """Thin class wrapper matching the existing strategy object contract."""

    def __init__(self, config: StrategyConfig | None = None) -> None:
        self.config = config or StrategyConfig()

    def required_halo(self) -> int:
        return required_halo(self.config)

    def generate_signals(
        self, df: pl.DataFrame, valid_start_idx: int = 0
    ) -> pl.DataFrame:
        return generate_signals(df, valid_start_idx, self.config)


# ---------------------------------------------------------------------------
# Zero-friction / raw-edge parameter sweep primitives
# ---------------------------------------------------------------------------
# The sweep does not use Polars at all: it streams four float64 OHLC columns
# from Parquet and maintains O(W) state per configuration.  The composite
# median, Z-score stretch and HTF regime below are the exact maths used by
# ``_generate_v1`` / ``_generate_v2``:
#
#   midpoint(w)        = (rolling_max(high, w) + rolling_min(low, w)) / 2
#   composite_median   = mean(midpoint(w) for w in HORIZONS)
#   distance           = close - composite_median
#   z_score            = distance / (rolling_std(distance, W) + eps)
#   delta_1d / delta_6h= midpoint(1440|360)[t] - midpoint(1440|360)[t-15]
#   bear regime        = delta_1d < 0 or (delta_1d == 0 and delta_6h < 0)
#   bull regime        = delta_1d > 0 or (delta_1d == 0 and delta_6h > 0)
#
# Rolling extrema use monotonic deques, so every horizon is O(1) amortised and
# the widest buffer is exactly 1440 bars.  Risk is ATR-normalised (1R = one
# ATR(14) in USD) so the same grid is comparable across BTC's multi-year price
# regimes.  Entry is always next-bar open; intrabar exits resolve SL-first.

EDGE_MIN_IS_TRADES = 300
EDGE_MIN_IS_EXP_R = 0.05
EDGE_MIN_OOS_EXP_R = 0.0


class ExitModel(str, Enum):
    """Exit geometry.  1R is always one ATR(14) in USD per position."""

    EXIT_A_MEDIAN = "Exit_A_Median"    # Composite median touch + hard -1.0R SL
    EXIT_B_FIXED_1_5R = "Exit_B_1.5R"  # Fixed +1.5R target + hard -1.0R SL
    EXIT_C_FIXED_2_0R = "Exit_C_2.0R"  # Fixed +2.0R target + hard -1.0R SL

    @property
    def tp_r_multiple(self) -> Optional[float]:
        if self is ExitModel.EXIT_B_FIXED_1_5R:
            return 1.5
        if self is ExitModel.EXIT_C_FIXED_2_0R:
            return 2.0
        return None


@dataclass(frozen=True, slots=True)
class SweepParamConfig:
    """One point of the 5 x 3 x 3 x 2 raw-edge discovery grid."""

    z_thresh: float
    z_window: int
    exit_type: ExitModel
    trend_filter: bool
    # ATR-normalised risk unit: 1R == 1.0 * ATR(atr_period) in USD.
    atr_period: int = 14
    atr_floor_usd: float = 0.01
    notional_usd: float = 100.0  # Match existing V2 fixed-notional sizing
    # Legacy compatibility fields retained for older callers.  The streaming
    # sweep ignores them in favour of the adaptive ATR risk unit.
    sl_usd: float = 2.00
    tp_usd: Optional[float] = None
    risk_unit_usd: float = 2.00

    def __post_init__(self) -> None:
        if self.z_thresh <= 0.0:
            raise ValueError("z_thresh must be positive")
        if self.z_window < 2:
            raise ValueError("z_window must be at least 2")
        if self.atr_period < 1:
            raise ValueError("atr_period must be positive")
        if self.atr_floor_usd <= 0.0:
            raise ValueError("atr_floor_usd must be positive")
        if self.notional_usd <= 0.0:
            raise ValueError("notional_usd must be positive")

    @property
    def resolved_tp_usd(self) -> Optional[float]:
        """Legacy fixed-USD target helper (kept for API compatibility)."""

        if self.exit_type == ExitModel.EXIT_B_FIXED_1_5R:
            return 3.00
        if self.exit_type == ExitModel.EXIT_C_FIXED_2_0R:
            return 4.00
        return self.tp_usd

    @property
    def tp_r_multiple(self) -> Optional[float]:
        return self.exit_type.tp_r_multiple


class RollingZScoreBuffer:
    """O(1)-update, O(W)-memory rolling z-score buffer.

    Uses the sample standard deviation (``ddof=1``) to match Polars'
    ``rolling_std`` exactly, which is the V2 reference implementation.
    """

    __slots__ = ("window", "buf", "_sum", "_sum_sq")

    def __init__(self, window: int) -> None:
        if window < 2:
            raise ValueError("window must be at least 2")
        self.window = window
        self.buf: deque[float] = deque(maxlen=window)
        self._sum = 0.0
        self._sum_sq = 0.0

    def push(self, val: float) -> Optional[float]:
        if len(self.buf) == self.window:
            old = self.buf[0]
            self._sum -= old
            self._sum_sq -= old * old
        self.buf.append(val)
        self._sum += val
        self._sum_sq += val * val

        n = len(self.buf)
        if n < self.window:
            return None

        mean = self._sum / n
        var = (self._sum_sq - n * mean * mean) / (n - 1)
        std = math.sqrt(var) if var > 0.0 else 0.0
        if std < 1e-12:
            return 0.0
        return (val - mean) / std


class _RollingExtreme:
    """Monotonic-deque rolling maximum or minimum keyed by absolute bar index."""

    __slots__ = ("window", "is_max", "indices", "values")

    def __init__(self, window: int, is_max: bool) -> None:
        self.window = window
        self.is_max = is_max
        self.indices: deque[int] = deque()
        self.values: deque[float] = deque()

    def push(self, index: int, value: float) -> None:
        indices = self.indices
        values = self.values
        if self.is_max:
            while values and values[-1] <= value:
                values.pop()
                indices.pop()
        else:
            while values and values[-1] >= value:
                values.pop()
                indices.pop()
        values.append(value)
        indices.append(index)
        cutoff = index - self.window
        while indices and indices[0] <= cutoff:
            indices.popleft()
            values.popleft()

    def current(self) -> float:
        return self.values[0]


class _RollingMedian:
    """Full-window rolling median with O(W) insert/remove via a sorted list."""

    __slots__ = ("window", "values", "ordered")

    def __init__(self, window: int) -> None:
        self.window = window
        self.values: deque[float] = deque(maxlen=window)
        self.ordered: list[float] = []

    def push(self, value: float) -> Optional[float]:
        if len(self.values) == self.window:
            old = self.values[0]
            position = bisect_left(self.ordered, old)
            if position < len(self.ordered) and self.ordered[position] == old:
                self.ordered.pop(position)
        self.values.append(value)
        insort(self.ordered, value)
        if len(self.values) < self.window:
            return None
        size = len(self.ordered)
        middle = size // 2
        if size % 2 == 1:
            return self.ordered[middle]
        return (self.ordered[middle - 1] + self.ordered[middle]) * 0.5


_HORIZON_WINDOWS: tuple[int, ...] = tuple(window for _, window in HORIZONS)
_EMPTY_Z: dict[int, Optional[float]] = {}


class StreamingMTFState:
    """Shared lightweight MTF indicator state computed once per M1 bar.

    ``update(high, low, close)`` reproduces the repository's nine-horizon
    composite midpoint and the 1D/6H slope regime.  ``update(close)`` is kept as
    a compatibility shim for callers that only have a close price; it feeds the
    same close into both high and low (a zero-range bar).
    """

    __slots__ = (
        "bar_count",
        "htf_slope_bars",
        "z_buffers",
        "_roll_max",
        "_roll_min",
        "_m1d_hist",
        "_m6h_hist",
    )

    def __init__(
        self,
        z_windows: tuple[int, ...] = (30, 60, 120),
        htf_slope_bars: int = 15,
    ) -> None:
        self.bar_count = 0
        self.htf_slope_bars = int(htf_slope_bars)
        self.z_buffers: dict[int, RollingZScoreBuffer] = {
            w: RollingZScoreBuffer(w) for w in z_windows
        }
        self._roll_max: tuple[_RollingExtreme, ...] = tuple(
            _RollingExtreme(w, True) for w in _HORIZON_WINDOWS
        )
        self._roll_min: tuple[_RollingExtreme, ...] = tuple(
            _RollingExtreme(w, False) for w in _HORIZON_WINDOWS
        )
        history = self.htf_slope_bars + 1
        self._m1d_hist: deque[float] = deque(maxlen=history)
        self._m6h_hist: deque[float] = deque(maxlen=history)

    def update(
        self,
        high: float,
        low: float | None = None,
        close: float | None = None,
    ) -> tuple[Optional[float], int, dict[int, Optional[float]]]:
        """Return ``(composite_median, htf_trend_dir, z_scores_by_window)``.

        ``htf_trend_dir`` is ``+1`` in a bull regime, ``-1`` in a bear regime
        and ``0`` while the 1D/6H slope pair is still warming up or is flat.
        """

        if close is None:  # compatibility: single close argument
            close = high
            low = high
        assert low is not None

        index = self.bar_count
        self.bar_count = index + 1

        roll_max = self._roll_max
        roll_min = self._roll_min
        for position in range(9):
            roll_max[position].push(index, high)
            roll_min[position].push(index, low)

        # The 1440-bar midpoint (and therefore the composite) needs a full day.
        if self.bar_count < _LONGEST_WINDOW:
            return None, 0, _EMPTY_Z

        midpoint_sum = 0.0
        for position in range(9):
            midpoint_sum += roll_max[position].current() + roll_min[position].current()
        composite_median = midpoint_sum / 18.0  # 9 midpoints, each (max+min)/2

        m_1d = (roll_max[0].current() + roll_min[0].current()) * 0.5
        m_6h = (roll_max[2].current() + roll_min[2].current()) * 0.5
        self._m1d_hist.append(m_1d)
        self._m6h_hist.append(m_6h)

        htf_trend = 0
        if len(self._m1d_hist) == self._m1d_hist.maxlen:
            delta_1d = self._m1d_hist[-1] - self._m1d_hist[0]
            delta_6h = self._m6h_hist[-1] - self._m6h_hist[0]
            if delta_1d > 0.0 or (delta_1d == 0.0 and delta_6h > 0.0):
                htf_trend = 1
            elif delta_1d < 0.0 or (delta_1d == 0.0 and delta_6h < 0.0):
                htf_trend = -1

        distance = close - composite_median
        z_scores = {
            window: buffer.push(distance)
            for window, buffer in self.z_buffers.items()
        }
        return composite_median, htf_trend, z_scores


class StreamingATR14:
    """Streaming Wilder ATR with a hard, non-zero USD floor.

    ``update`` returns ``None`` until ``period`` true ranges exist, then a
    positive dollar value that adapts to BTC's multi-year price scale.  The
    floor prevents a degenerate zero-risk denominator on synthetic or stale
    flat bars.
    """

    __slots__ = (
        "period",
        "floor_usd",
        "prev_close",
        "_seed_sum",
        "_seed_count",
        "value",
        "ready",
    )

    def __init__(self, period: int = 14, floor_usd: float = 0.01) -> None:
        if period < 1:
            raise ValueError("period must be positive")
        if floor_usd <= 0.0:
            raise ValueError("floor_usd must be positive")
        self.period = int(period)
        self.floor_usd = float(floor_usd)
        self.prev_close: Optional[float] = None
        self._seed_sum = 0.0
        self._seed_count = 0
        self.value = 0.0
        self.ready = False

    def update(self, high: float, low: float, close: float) -> Optional[float]:
        true_range = high - low
        previous = self.prev_close
        if previous is not None:
            high_gap = high - previous
            low_gap = previous - low
            if high_gap > true_range:
                true_range = high_gap
            if low_gap > true_range:
                true_range = low_gap
        if true_range < 0.0:
            true_range = 0.0
        self.prev_close = close

        if not self.ready:
            self._seed_sum += true_range
            self._seed_count += 1
            if self._seed_count >= self.period:
                self.value = self._seed_sum / self.period
                self.ready = True
        else:
            self.value = (
                self.value * (self.period - 1) + true_range
            ) / self.period

        if not self.ready:
            return None
        return self.value if self.value > self.floor_usd else self.floor_usd


class SweepBar(NamedTuple):
    """One causal bar snapshot shared by all 90 evaluator state machines."""

    open: float
    high: float
    low: float
    close: float
    median: Optional[float]
    prev_median: Optional[float]
    atr: Optional[float]
    htf_trend: int
    long_setup: bool
    short_setup: bool
    in_is: bool


class StreamingV2SweepState:
    """Shared V2 median + Z-score + HTF regime + ATR(14) state.

    Everything that does not depend on a grid parameter is computed exactly
    once per M1 bar and fanned out to the evaluator state machines.  The candle
    displacement/reversal conditions are the same primitives used by
    ``_candle_conditions`` in the Polars V2 path.
    """

    __slots__ = (
        "mtf",
        "atr",
        "min_body_ratio",
        "displacement_mult",
        "_body_median",
        "_prev_open",
        "_prev_close",
        "_prev_high",
        "_prev_low",
        "_prev_median",
        "bar_count",
    )

    def __init__(
        self,
        z_windows: tuple[int, ...] = (30, 60, 120),
        htf_slope_bars: int = 15,
        atr_period: int = 14,
        atr_floor_usd: float = 0.01,
        body_window: int = 20,
        min_body_ratio: float = 0.55,
        displacement_mult: float = 1.20,
    ) -> None:
        self.mtf = StreamingMTFState(
            z_windows=z_windows, htf_slope_bars=htf_slope_bars
        )
        self.atr = StreamingATR14(
            period=atr_period, floor_usd=atr_floor_usd
        )
        self.min_body_ratio = float(min_body_ratio)
        self.displacement_mult = float(displacement_mult)
        self._body_median = _RollingMedian(body_window)
        self._prev_open: Optional[float] = None
        self._prev_close: Optional[float] = None
        self._prev_high: Optional[float] = None
        self._prev_low: Optional[float] = None
        self._prev_median: Optional[float] = None
        self.bar_count = 0

    def update(
        self,
        open_price: float,
        high: float | None = None,
        low: float | None = None,
        close: float | None = None,
    ) -> tuple[
        Optional[float],
        int,
        dict[int, Optional[float]],
        Optional[float],
        bool,
        bool,
        Optional[float],
    ]:
        """Return shared per-bar state for the whole sweep grid.

        Returns ``(median, htf_trend, z_by_window, atr, long_setup,
        short_setup, prev_median)``.  ``prev_median`` is the composite median
        from the previous completed bar and is therefore safe to use as an
        intrabar exit level on the current bar.

        ``update(high, low, close)`` is accepted as a compatibility shim for
        the older ``StreamingMTFState`` signature; the zero-body assumption is
        only used by diagnostics, since the sweep always supplies OHLC.
        """

        if close is None:
            # 3-arg form: (high, low, close) -> zero-body candle.
            close = low
            low = high
            high = open_price
            open_price = close if close is not None else 0.0
        if high is None or low is None or close is None:
            raise TypeError("update() requires (open, high, low, close) or (high, low, close)")

        self.bar_count += 1
        body = abs(close - open_price)
        body_median = self._body_median.push(body)

        candle_range = high - low
        if candle_range < 1e-12:
            candle_range = 1e-12
        ratio_ok = (body / candle_range) >= self.min_body_ratio
        displacement_ok = (
            body_median is not None
            and body >= self.displacement_mult * body_median
        )

        bullish = False
        bearish = False
        previous_open = self._prev_open
        previous_close = self._prev_close
        previous_high = self._prev_high
        previous_low = self._prev_low
        if (
            previous_open is not None
            and previous_close is not None
            and previous_high is not None
            and previous_low is not None
            and ratio_ok
            and displacement_ok
        ):
            if close > open_price and (
                previous_close <= previous_open or low < previous_low
            ):
                bullish = True
            if close < open_price and (
                previous_close >= previous_open or high > previous_high
            ):
                bearish = True

        self._prev_open = open_price
        self._prev_close = close
        self._prev_high = high
        self._prev_low = low

        median, htf_trend, z_map = self.mtf.update(high, low, close)
        atr = self.atr.update(high, low, close)

        prev_median = self._prev_median
        if median is not None:
            self._prev_median = median

        long_setup = median is not None and close < median and bullish
        short_setup = median is not None and close > median and bearish
        return median, htf_trend, z_map, atr, long_setup, short_setup, prev_median


class _SplitLedger:
    """Independent IS or OOS performance ledger."""

    __slots__ = (
        "initial_equity",
        "equity",
        "peak_equity",
        "max_dd_pct",
        "trades",
        "wins",
        "gross_profit",
        "gross_loss",
        "gross_pnl",
        "net_pnl",
        "sum_r",
        "roundtrip_notional",
    )

    def __init__(self, initial_equity: float) -> None:
        self.initial_equity = float(initial_equity)
        self.equity = float(initial_equity)
        self.peak_equity = float(initial_equity)
        self.max_dd_pct = 0.0
        self.trades = 0
        self.wins = 0
        self.gross_profit = 0.0
        self.gross_loss = 0.0
        self.gross_pnl = 0.0
        self.net_pnl = 0.0
        self.sum_r = 0.0
        self.roundtrip_notional = 0.0

    def record(
        self,
        gross: float,
        net: float,
        risk_usd: float,
        roundtrip_notional: float,
    ) -> None:
        self.trades += 1
        self.gross_pnl += gross
        self.net_pnl += net
        self.roundtrip_notional += roundtrip_notional
        if net > 0.0:
            self.wins += 1
            self.gross_profit += net
        elif net < 0.0:
            self.gross_loss += -net
        if risk_usd > 0.0:
            self.sum_r += net / risk_usd

        self.equity += net
        if self.equity > self.peak_equity:
            self.peak_equity = self.equity
        if self.peak_equity > 0.0:
            drawdown = (
                (self.peak_equity - self.equity) / self.peak_equity
            ) * 100.0
            if drawdown > self.max_dd_pct:
                self.max_dd_pct = drawdown

    def stats(self) -> dict[str, float]:
        trades = self.trades
        win_rate = (self.wins / trades * 100.0) if trades > 0 else 0.0
        if self.gross_loss > 0.0:
            profit_factor = self.gross_profit / self.gross_loss
        elif self.gross_profit > 0.0:
            profit_factor = 999.999
        else:
            profit_factor = 0.0
        expectancy_r = (self.sum_r / trades) if trades > 0 else 0.0
        if self.roundtrip_notional > 0.0:
            breakeven_bps = (
                self.gross_pnl / self.roundtrip_notional
            ) * 10_000.0
        else:
            breakeven_bps = 0.0
        return {
            "trades": trades,
            "win_rate": win_rate,
            "gross_pnl": self.gross_pnl,
            "profit_factor": profit_factor,
            "exp_r": expectancy_r,
            "max_dd_pct": self.max_dd_pct,
            "breakeven_bps": breakeven_bps,
        }


class StreamingSweepEvaluator:
    """Per-configuration state machine for the single-pass 90-combo sweep.

    Execution assumptions (identical for every grid point):

    * a signal is detected on the close of bar ``t`` and filled at the open of
      bar ``t + 1`` (never on the signal bar's own wick);
    * the hard stop is ``-1.0 * ATR14`` from the fill and is always checked
      before the median/fixed target, so a bar that spans both books a loss;
    * ``Exit_A_Median`` uses the previous completed bar's composite median as
      its target and keeps the mandatory ATR stop;
    * trades are booked into independent in-sample (first ``is_ratio``) and
      out-of-sample (remaining) ledgers by entry bar;
    * if ``zero_friction`` is set, fee, slippage and spread are exactly zero.
    """

    __slots__ = (
        "cfg",
        "zero_friction",
        "fee_rate",
        "slippage_rate",
        "spread_usd",
        "initial_equity",
        "min_trades",
        "is_ledger",
        "oos_ledger",
        "_z_thresh",
        "_trend_filter",
        "_notional",
        "_is_median_exit",
        "_tp_multiple",
        "pos_side",
        "entry_price",
        "qty",
        "sl_price",
        "tp_price",
        "risk_usd",
        "entry_is",
        "pending_side",
        "pending_atr",
    )

    def __init__(
        self,
        cfg: SweepParamConfig,
        initial_equity: float = 1000.0,
        zero_friction: bool = True,
        fee_rate: float = 0.0005,
        slippage_rate: float = 0.0001,
        spread_usd: float = 0.10,
        min_trades: int = EDGE_MIN_IS_TRADES,
    ) -> None:
        self.cfg = cfg
        self.zero_friction = zero_friction
        self.fee_rate = 0.0 if zero_friction else fee_rate
        self.slippage_rate = 0.0 if zero_friction else slippage_rate
        self.spread_usd = 0.0 if zero_friction else spread_usd
        self.initial_equity = float(initial_equity)
        self.min_trades = int(min_trades)
        self.is_ledger = _SplitLedger(self.initial_equity)
        self.oos_ledger = _SplitLedger(self.initial_equity)

        self._z_thresh = float(cfg.z_thresh)
        self._trend_filter = bool(cfg.trend_filter)
        self._notional = float(cfg.notional_usd)
        self._is_median_exit = cfg.exit_type == ExitModel.EXIT_A_MEDIAN
        self._tp_multiple = cfg.exit_type.tp_r_multiple

        self.pos_side = 0
        self.entry_price = 0.0
        self.qty = 0.0
        self.sl_price = 0.0
        self.tp_price = 0.0
        self.risk_usd = 0.0
        self.entry_is = True
        self.pending_side = 0
        self.pending_atr = 0.0

    @property
    def trades(self) -> int:
        return self.is_ledger.trades + self.oos_ledger.trades

    @property
    def wins(self) -> int:
        return self.is_ledger.wins + self.oos_ledger.wins

    @property
    def net_pnl(self) -> float:
        return self.is_ledger.net_pnl + self.oos_ledger.net_pnl

    def _enter(self, bar: SweepBar) -> None:
        side = self.pending_side
        atr = self.pending_atr
        self.pending_side = 0
        price = bar.open
        if side == 0 or atr <= 0.0 or price <= 0.0:
            return

        qty = self._notional / price
        risk_usd = atr * qty
        self.pos_side = side
        self.entry_price = price
        self.qty = qty
        self.risk_usd = risk_usd
        self.entry_is = bar.in_is
        if side == 1:
            self.sl_price = price - atr
            self.tp_price = (
                price + self._tp_multiple * atr
                if self._tp_multiple is not None
                else 0.0
            )
        else:
            self.sl_price = price + atr
            self.tp_price = (
                price - self._tp_multiple * atr
                if self._tp_multiple is not None
                else 0.0
            )

    def _close(self, exit_price: float) -> None:
        side = self.pos_side
        qty = self.qty
        entry_price = self.entry_price
        risk_usd = self.risk_usd
        gross = (exit_price - entry_price) * qty * side

        if self.zero_friction:
            friction = 0.0
        else:
            friction = (
                (entry_price + exit_price)
                * qty
                * (self.fee_rate + self.slippage_rate)
                + self.spread_usd * qty
            )
        net = gross - friction
        roundtrip_notional = (entry_price + exit_price) * qty
        ledger = self.is_ledger if self.entry_is else self.oos_ledger
        ledger.record(gross, net, risk_usd, roundtrip_notional)

        self.pos_side = 0
        self.entry_price = 0.0
        self.qty = 0.0
        self.sl_price = 0.0
        self.tp_price = 0.0
        self.risk_usd = 0.0

    def _manage(self, bar: SweepBar) -> None:
        side = self.pos_side
        if side == 1:
            # Gap through the stop: fill at the (worse) open.
            if bar.open <= self.sl_price:
                self._close(bar.open)
                return
            # Pessimistic intrabar rule: the hard stop always wins a tie.
            if bar.low <= self.sl_price:
                self._close(self.sl_price)
                return
            if self._is_median_exit:
                target = bar.prev_median
                if target is None or target <= 0.0:
                    return
                if bar.open >= target:
                    self._close(bar.open)
                elif bar.high >= target:
                    self._close(target)
                return
            if bar.open >= self.tp_price:
                self._close(bar.open)
            elif bar.high >= self.tp_price:
                self._close(self.tp_price)
            return

        if bar.open >= self.sl_price:
            self._close(bar.open)
            return
        if bar.high >= self.sl_price:
            self._close(self.sl_price)
            return
        if self._is_median_exit:
            target = bar.prev_median
            if target is None or target <= 0.0:
                return
            if bar.open <= target:
                self._close(bar.open)
            elif bar.low <= target:
                self._close(target)
            return
        if bar.open <= self.tp_price:
            self._close(bar.open)
        elif bar.low <= self.tp_price:
            self._close(self.tp_price)

    def on_bar(self, bar: SweepBar, z_score: Optional[float]) -> None:
        if self.pending_side != 0:
            self._enter(bar)

        if self.pos_side != 0:
            self._manage(bar)
            if self.pos_side != 0:
                return

        if z_score is None or bar.atr is None or bar.atr <= 0.0:
            return

        if z_score < -self._z_thresh:
            side = 1
            if not bar.long_setup:
                return
        elif z_score > self._z_thresh:
            side = -1
            if not bar.short_setup:
                return
        else:
            return

        # V2 regime gate: only block actively counter-trend setups.
        if self._trend_filter and bar.htf_trend == -side:
            return
        if bar.open <= 0.0:
            return

        self.pending_side = side
        self.pending_atr = bar.atr

    def finalize(self, last_close: float) -> None:
        """Mark any still-open position to the final close."""

        if self.pos_side != 0 and last_close > 0.0:
            self._close(last_close)

    def summary_row(self) -> dict[str, object]:
        in_sample = self.is_ledger.stats()
        out_sample = self.oos_ledger.stats()
        is_trades = int(in_sample["trades"])
        is_exp_r = float(in_sample["exp_r"])
        oos_exp_r = float(out_sample["exp_r"])
        is_edge = (
            is_trades >= self.min_trades
            and is_exp_r > EDGE_MIN_IS_EXP_R
            and oos_exp_r > EDGE_MIN_OOS_EXP_R
        )

        return {
            "Z_Thresh": self.cfg.z_thresh,
            "Window": self.cfg.z_window,
            "Exit_Type": self.cfg.exit_type.value,
            "Trend_Filter": "Enabled" if self.cfg.trend_filter else "Disabled",
            "IS_Trades": is_trades,
            "IS_Win_Rate%": round(float(in_sample["win_rate"]), 2),
            "IS_Gross_PnL": round(float(in_sample["gross_pnl"]), 2),
            "IS_Profit_Factor": round(float(in_sample["profit_factor"]), 3),
            "IS_Exp_R": round(is_exp_r, 4),
            "IS_Max_DD%": round(float(in_sample["max_dd_pct"]), 2),
            "OOS_Trades": int(out_sample["trades"]),
            "OOS_Win_Rate%": round(float(out_sample["win_rate"]), 2),
            "OOS_Exp_R": round(oos_exp_r, 4),
            "Max_Breakeven_Fee_bps": round(
                float(in_sample["breakeven_bps"]), 3
            ),
            "Edge_Flag": "EDGE" if is_edge else "",
        }


# Backwards-compatible name: the sweep evaluator supersedes the earlier
# close-fill simulator.  New code should import ``StreamingSweepEvaluator``.
StreamingScalpEvaluator = StreamingSweepEvaluator
