"""Step 4-7: stateful, lookahead-free cross-chunk execution simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import polars as pl

from .metrics import TradeRecord

__all__ = ["EngineConfig", "BacktestEngine", "ExecutionEngine", "in_utc_session"]

_MS_PER_DAY = 86_400_000
_MS_PER_HOUR = 3_600_000
_MS_PER_MINUTE = 60_000


def in_utc_session(timestamp_ms: int, start_hour: int = 8, end_hour: int = 20) -> bool:
    """True for entry timestamps inside the London/NY UTC window [start, end)."""

    hour = (int(timestamp_ms) // _MS_PER_HOUR) % 24
    return start_hour <= hour < end_hour


@dataclass(frozen=True)
class EngineConfig:
    capital: float = 100.0
    risk_pct: float = 0.03
    compounding: bool = False
    fee_bps: float = 5.0
    tick_size: float = 0.10
    min_rr: float = 3.0
    max_leverage: float = 25.0
    min_stop_floor: float = 0.001
    stop_buffer_ticks: float = 2.0
    session_start_hour: int = 8
    session_end_hour: int = 20
    # Fixed-lot / fixed-USD comparison profile.  ``lot_size=None`` retains the
    # legacy R-based BacktestEngine path unchanged.
    lot_size: float | None = None
    risk_mode: str = "r_based"
    spread_pips: float = 0.0
    pip_size: float = 1.0
    tp_usd: float = 1.50
    sl_usd: float = 3.00
    use_session_filter: bool = False
    # Mode C: a live composite median may extend the fixed TP floor upward
    # (long) or downward (short).  Baseline Mode B and Mode D keep it off.
    dynamic_composite_tp: bool = False

    def __post_init__(self) -> None:
        if self.capital <= 0:
            raise ValueError("capital must be positive")
        if not 0 < self.risk_pct <= 1:
            raise ValueError("risk_pct must be in (0, 1]")
        if self.fee_bps < 0 or self.tick_size < 0:
            raise ValueError("fee_bps and tick_size must be non-negative")
        if self.min_rr <= 0 or self.max_leverage <= 0:
            raise ValueError("min_rr and max_leverage must be positive")
        if not 0 <= self.session_start_hour < self.session_end_hour <= 24:
            raise ValueError("require 0 <= session_start_hour < session_end_hour <= 24")
        if self.risk_mode not in {
            "r_based",
            "unbounded",
            "guarded",
            "mode_c",
            "mode_d",
        }:
            raise ValueError(
                "risk_mode must be 'r_based', 'unbounded', 'guarded', "
                "'mode_c' or 'mode_d'"
            )
        if self.lot_size is not None and self.lot_size <= 0:
            raise ValueError("lot_size must be positive when supplied")
        if self.spread_pips < 0 or self.pip_size <= 0:
            raise ValueError("spread_pips must be non-negative and pip_size positive")
        if self.tp_usd <= 0 or self.sl_usd <= 0:
            raise ValueError("tp_usd and sl_usd must be positive")

    @property
    def fee_rate(self) -> float:
        return self.fee_bps / 10_000.0

    @property
    def spread_usd(self) -> float:
        """Full bid/ask spread in quote currency units."""

        return self.spread_pips * self.pip_size

    @property
    def half_spread(self) -> float:
        return self.spread_usd / 2.0


@dataclass(slots=True)
class _PendingSignal:
    side: int
    signal_ts: int
    sl_anchor: float


@dataclass(slots=True)
class _PositionState:
    side: int
    entry_ts: int
    entry_fill: float
    size: float
    stop: float
    tp_3r: float
    unit_risk: float
    risk_budget: float
    entry_fee: float
    entry_slippage: float


class BacktestEngine:
    """Consumes post-halo signal frames and emits only closed trades."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.equity = self.config.capital
        self.trades: list[TradeRecord] = []
        self.equity_snapshots: list[tuple[int, float]] = []
        self.skipped_entries = 0
        self._position: _PositionState | None = None
        self._pending: _PendingSignal | None = None
        self._last_day: int | None = None
        self._last_close: float | None = None
        self._last_ts: int | None = None
        self._halted = False
        self._finalized = False

    # ------------------------------------------------------------------ public
    def consume(self, frame: pl.DataFrame) -> None:
        required = (
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "median_12h",
            "sl_anchor",
            "signal",
        )
        missing = [name for name in required if name not in frame.columns]
        if missing:
            raise ValueError(f"Signal frame is missing columns: {missing}")
        if frame.height == 0:
            return

        # Zero-copy NumPy views of only the minimal post-halo columns.
        arrays = {name: frame[name].to_numpy() for name in required}
        signals = arrays["signal"]
        timestamps = arrays["timestamp"]

        signal_bars = np.flatnonzero(signals != 0)
        days = timestamps // _MS_PER_DAY
        day_bars = np.flatnonzero(days[1:] != days[:-1]) + 1
        events = np.union1d(np.union1d(signal_bars, day_bars), np.array([0], dtype=np.int64))

        count = frame.height
        cursor = 0
        pointer = 0
        while cursor < count:
            self._process_bar(cursor, arrays)
            if self._position is not None or self._pending is not None:
                cursor += 1
            else:
                # Flat with nothing pending: jump straight to the next event.
                pointer = int(np.searchsorted(events, cursor, side="right"))
                cursor = int(events[pointer]) if pointer < events.size else count

    def finalize(self) -> tuple[TradeRecord, ...]:
        """Force-close any open position at the last observed close."""

        if self._finalized:
            return tuple(self.trades)
        self._finalized = True

        if self._position is not None and self._last_close is not None:
            position = self._position
            raw_exit = float(self._last_close)
            exit_fill = raw_exit - self.config.tick_size if position.side == 1 else (
                raw_exit + self.config.tick_size
            )
            self._close_position(exit_fill, raw_exit, "EOD_FORCE", int(self._last_ts or 0))

        if not self.equity_snapshots:
            self.equity_snapshots.append((int(self._last_ts or 0), self.equity))
        elif self.equity_snapshots[-1][1] != self.equity:
            self.equity_snapshots.append((int(self._last_ts or 0), self.equity))
        return tuple(self.trades)

    # ----------------------------------------------------------------- private
    def _process_bar(self, index: int, arrays: dict[str, np.ndarray]) -> None:
        timestamp = int(arrays["timestamp"][index])
        open_price = float(arrays["open"][index])
        high = float(arrays["high"][index])
        low = float(arrays["low"][index])
        close = float(arrays["close"][index])

        self._last_close = close
        self._last_ts = timestamp
        self._append_daily_snapshot(timestamp)

        if self._halted:
            return

        exited_this_bar = False
        if self._pending is not None and self._position is None:
            self._try_entry(open_price, timestamp)
        if self._position is not None:
            exited_this_bar = self._manage_position(
                index, open_price, high, low, close, timestamp, arrays
            )

        signal = int(arrays["signal"][index])
        if signal != 0 and self._position is None and not exited_this_bar:
            anchor = float(arrays["sl_anchor"][index])
            if math.isfinite(anchor) and anchor > 0:
                self._pending = _PendingSignal(signal, timestamp, anchor)

    def _append_daily_snapshot(self, timestamp: int) -> None:
        day = timestamp // _MS_PER_DAY
        if self._last_day is None:
            self._last_day = day
            self.equity_snapshots.append((timestamp, self.equity))
        elif day != self._last_day:
            self._last_day = day
            self.equity_snapshots.append((timestamp, self.equity))

    def _try_entry(self, open_price: float, timestamp: int) -> None:
        pending = self._pending
        self._pending = None
        assert pending is not None
        if self._halted or self.equity <= 0:
            self._halted = True
            return
        if not in_utc_session(
            timestamp,
            self.config.session_start_hour,
            self.config.session_end_hour,
        ):
            self.skipped_entries += 1
            return

        cfg = self.config
        tick = cfg.tick_size
        side = pending.side
        anchor = pending.sl_anchor
        fill = open_price + tick if side == 1 else open_price - tick

        # Gap invalidation: never enter once price has crossed the rejection anchor.
        if (side == 1 and open_price <= anchor) or (side == -1 and open_price >= anchor):
            self.skipped_entries += 1
            return

        buffer = cfg.stop_buffer_ticks * tick
        stop = anchor - buffer if side == 1 else anchor + buffer
        floor_distance = fill * cfg.min_stop_floor
        if side == 1:
            stop = min(stop, fill - floor_distance)
        else:
            stop = max(stop, fill + floor_distance)
        if (side == 1 and stop >= fill) or (side == -1 and stop <= fill):
            self.skipped_entries += 1
            return

        # Stop distance + exit slippage + round-trip fees => a stop-out is -1R.
        unit_risk = (
            abs(fill - stop) + tick + cfg.fee_rate * (fill + stop)
        )
        if unit_risk <= 0:
            self.skipped_entries += 1
            return

        risk_budget = (
            self.equity * cfg.risk_pct if cfg.compounding else cfg.capital * cfg.risk_pct
        )
        size = risk_budget / unit_risk
        max_notional = self.equity * cfg.max_leverage
        if size * fill > max_notional:
            size = max_notional / fill
        if size <= 0:
            self.skipped_entries += 1
            return

        entry_fee = size * fill * cfg.fee_rate
        self._position = _PositionState(
            side=side,
            entry_ts=timestamp,
            entry_fill=fill,
            size=size,
            stop=stop,
            tp_3r=fill + cfg.min_rr * unit_risk if side == 1 else fill - cfg.min_rr * unit_risk,
            unit_risk=unit_risk,
            risk_budget=risk_budget,
            entry_fee=entry_fee,
            entry_slippage=tick * size,
        )

    def _manage_position(
        self,
        index: int,
        open_price: float,
        high: float,
        low: float,
        close: float,
        timestamp: int,
        arrays: dict[str, np.ndarray],
    ) -> bool:
        position = self._position
        assert position is not None
        cfg = self.config
        tick = cfg.tick_size
        side = position.side

        # Gap through the stop at the fill bar: exit at the open, adverse tick.
        if side == 1 and open_price <= position.stop:
            raw_exit = open_price
            exit_fill = raw_exit - tick
            reason = "SL"
        elif side == -1 and open_price >= position.stop:
            raw_exit = open_price
            exit_fill = raw_exit + tick
            reason = "SL"
        else:
            median = float(arrays["median_12h"][index])
            if math.isfinite(median):
                target = max(position.tp_3r, median) if side == 1 else min(position.tp_3r, median)
            else:
                target = position.tp_3r

            stop_hit = low <= position.stop if side == 1 else high >= position.stop
            target_hit = high >= target if side == 1 else low <= target

            if stop_hit:
                # Conservative conflict rule: SL always wins over TP on the same bar.
                raw_exit = position.stop
                exit_fill = raw_exit - tick if side == 1 else raw_exit + tick
                reason = "SL"
            elif target_hit:
                raw_exit = target
                exit_fill = raw_exit - tick if side == 1 else raw_exit + tick
                reason = (
                    "TP_MEDIAN"
                    if abs(target - position.tp_3r) > 1e-9 and math.isfinite(median)
                    else "TP_3R"
                )
            else:
                return False

        self._close_position(exit_fill, raw_exit, reason, timestamp)
        return True

    def _close_position(
        self,
        exit_fill: float,
        raw_exit: float,
        reason: str,
        timestamp: int,
    ) -> None:
        position = self._position
        assert position is not None
        self._position = None

        cfg = self.config
        exit_fee = position.size * exit_fill * cfg.fee_rate
        exit_slippage = abs(exit_fill - raw_exit) * position.size
        gross = (
            (exit_fill - position.entry_fill) * position.size
            if position.side == 1
            else (position.entry_fill - exit_fill) * position.size
        )
        net = gross - position.entry_fee - exit_fee
        self.equity += net
        if self.equity <= 0:
            self.equity = 0.0
            self._halted = True

        self.trades.append(
            TradeRecord(
                entry_ts=position.entry_ts,
                exit_ts=timestamp,
                side=position.side,
                entry_price=position.entry_fill,
                exit_price=exit_fill,
                size=position.size,
                gross_pnl=gross,
                net_pnl=net,
                fees=position.entry_fee + exit_fee,
                slippage=position.entry_slippage + exit_slippage,
                r_multiple=(
                    net / position.risk_budget if position.risk_budget > 0 else 0.0
                ),
                exit_reason=reason,
                hold_minutes=max(
                    0, int((timestamp - position.entry_ts) // _MS_PER_MINUTE)
                ),
            )
        )


@dataclass(slots=True)
class _PendingFixed:
    side: int
    signal_ts: int


@dataclass(slots=True)
class _FixedPosition:
    side: int
    entry_ts: int
    entry_fill: float
    qty: float
    tp_fill: float
    sl_fill: float | None
    liq_fill: float | None
    entry_fee: float
    bars_held: int = 0


class ExecutionEngine:
    """Fixed-lot, spread-aware, lookahead-free execution simulator.

    A signal observed on bar ``t`` is filled at bar ``t+1``'s open.  All state
    (pending entry, open position, ``bars_held``, equity) lives on the instance,
    so positions survive chunk boundaries.  Mode A has no stop and liquidates
    exactly when round-trip fees plus the bid/ask fill drain equity to zero;
    Modes B/C/D carry a fixed USD stop.  Mode C may extend its TP floor to the
    live composite median.  Intrabar conflicts always resolve against the
    trader (liquidation first in A, stop first everywhere else).
    """

    _REQUIRED = (
        "ts_ms",
        "open",
        "high",
        "low",
        "close",
        "composite_median",
        "signal",
    )

    def __init__(self, config: EngineConfig | None = None) -> None:
        cfg = config or EngineConfig()
        if cfg.risk_mode not in {"unbounded", "guarded", "mode_c", "mode_d"}:
            raise ValueError(
                "ExecutionEngine requires a fixed-lot risk_mode "
                "('unbounded', 'guarded', 'mode_c' or 'mode_d')"
            )
        if cfg.lot_size is None:
            raise ValueError("ExecutionEngine requires a fixed lot_size")
        self.config = cfg
        self.equity = cfg.capital
        self.trades: list[TradeRecord] = []
        self.equity_snapshots: list[tuple[int, float]] = []
        self.skipped_entries = 0
        self.blown_account = False
        self._position: _FixedPosition | None = None
        self._pending: _PendingFixed | None = None
        self._last_day: int | None = None
        self._last_ts: int | None = None
        self._last_close: float | None = None
        self._halted = False
        self._finalized = False

    # ------------------------------------------------------------------ public
    @property
    def status(self) -> str:
        return "LIQUIDATED" if self.blown_account else "SURVIVED"

    def consume(self, frame: pl.DataFrame) -> None:
        missing = [name for name in self._REQUIRED if name not in frame.columns]
        if missing:
            raise ValueError(f"Signal frame is missing columns: {missing}")
        if frame.height == 0:
            return

        arrays = {name: frame[name].to_numpy() for name in self._REQUIRED}
        for index in range(frame.height):
            self._process_bar(index, arrays)

    def finalize(self) -> tuple[TradeRecord, ...]:
        """Force-close any open position at the last observed close."""

        if self._finalized:
            return tuple(self.trades)
        self._finalized = True

        if self._position is not None and self._last_close is not None:
            position = self._position
            half = self.config.half_spread
            exit_fill = (
                float(self._last_close) - half
                if position.side == 1
                else float(self._last_close) + half
            )
            self._close_position(exit_fill, "EOD", int(self._last_ts or 0))

        if not self.equity_snapshots:
            self.equity_snapshots.append((int(self._last_ts or 0), self.equity))
        elif self.equity_snapshots[-1][1] != self.equity:
            self.equity_snapshots.append((int(self._last_ts or 0), self.equity))
        return tuple(self.trades)

    # ----------------------------------------------------------------- private
    def _process_bar(self, index: int, arrays: dict[str, np.ndarray]) -> None:
        timestamp = int(arrays["ts_ms"][index])
        open_price = float(arrays["open"][index])
        high = float(arrays["high"][index])
        low = float(arrays["low"][index])
        close = float(arrays["close"][index])
        composite = float(arrays["composite_median"][index])

        self._last_ts = timestamp
        self._last_close = close
        self._append_daily_snapshot(timestamp)
        if self._halted:
            return

        if self._position is not None:
            self._position.bars_held += 1
        exited = False
        if self._pending is not None and self._position is None:
            self._try_entry(open_price, timestamp)
        if self._position is not None:
            exited = self._manage_position(high, low, composite, timestamp)

        signal = int(arrays["signal"][index])
        if signal in (1, -1) and self._position is None and not exited:
            self._pending = _PendingFixed(signal, timestamp)

    def _append_daily_snapshot(self, timestamp: int) -> None:
        day = timestamp // _MS_PER_DAY
        if self._last_day is None:
            self._last_day = day
            self.equity_snapshots.append((timestamp, self.equity))
        elif day != self._last_day:
            self._last_day = day
            self.equity_snapshots.append((timestamp, self.equity))

    def _try_entry(self, open_price: float, timestamp: int) -> None:
        pending = self._pending
        self._pending = None
        assert pending is not None
        cfg = self.config
        side = pending.side
        qty = float(cfg.lot_size)
        half = cfg.half_spread
        fill = open_price + half if side == 1 else open_price - half

        if self.equity <= 0.0:
            self.skipped_entries += 1
            self._halted = True
            return
        required_margin = qty * fill / cfg.max_leverage
        if self.equity < required_margin:
            self.skipped_entries += 1
            return
        if cfg.use_session_filter and not in_utc_session(
            timestamp, cfg.session_start_hour, cfg.session_end_hour
        ):
            self.skipped_entries += 1
            return

        entry_fee = qty * fill * cfg.fee_rate
        tp_fill = fill + cfg.tp_usd / qty if side == 1 else fill - cfg.tp_usd / qty
        sl_fill: float | None = None
        if cfg.risk_mode in {"guarded", "mode_c", "mode_d"}:
            sl_fill = fill - cfg.sl_usd / qty if side == 1 else fill + cfg.sl_usd / qty
        # Guarded modes are protected by a fixed stop; the naked margin-call
        # floor is a Mode A (unbounded) concept only.
        liq_fill = (
            self._liquidation_fill(side, fill, qty)
            if cfg.risk_mode == "unbounded"
            else None
        )

        self._position = _FixedPosition(
            side=side,
            entry_ts=timestamp,
            entry_fill=fill,
            qty=qty,
            tp_fill=tp_fill,
            sl_fill=sl_fill,
            liq_fill=liq_fill,
            entry_fee=entry_fee,
            bars_held=1,
        )

    def _liquidation_fill(self, side: int, fill: float, qty: float) -> float:
        """Fill price at which fees + unrealised loss drain equity to zero.

        Because entry is paid at the ask and exit received at the bid, the
        spread is already embedded in the fill-to-fill PnL; it is not charged
        a second time.  ``inf``/``-inf`` means liquidation is out of reach.
        """

        cfg = self.config
        fee = cfg.fee_rate
        if fee >= 1.0:
            return math.copysign(math.inf, -side)
        if side == 1:
            denominator = qty * (1.0 - fee)
            if denominator <= 0:
                return -math.inf
            price = (qty * fill * (1.0 + fee) - self.equity) / denominator
            return price if price < fill else -math.inf
        denominator = qty * (1.0 + fee)
        if denominator <= 0:
            return math.inf
        price = (qty * fill * (1.0 - fee) + self.equity) / denominator
        return price if price > fill else math.inf

    def _manage_position(
        self,
        high: float,
        low: float,
        composite: float,
        timestamp: int,
    ) -> bool:
        position = self._position
        assert position is not None
        cfg = self.config
        half = cfg.half_spread
        side = position.side

        # Conservative intrabar order: liquidation first (A), then the fixed
        # stop, and only then the take-profit touch.
        if position.liq_fill is not None and math.isfinite(position.liq_fill):
            touch = position.liq_fill + half if side == 1 else position.liq_fill - half
            hit = low <= touch if side == 1 else high >= touch
            if hit:
                self._close_position(position.liq_fill, "LIQUIDATION", timestamp)
                return True
        if position.sl_fill is not None:
            touch = position.sl_fill + half if side == 1 else position.sl_fill - half
            hit = low <= touch if side == 1 else high >= touch
            if hit:
                self._close_position(position.sl_fill, "SL", timestamp)
                return True

        # Mode C lifts the TP floor to the live composite equilibrium.  The
        # target is expressed in fill space (same space as ``tp_fill``); the
        # raw bar must cross it by the exit half-spread.
        target_px = position.tp_fill
        extended = False
        if cfg.dynamic_composite_tp and math.isfinite(composite):
            if side == 1:
                extended = composite > target_px
                target_px = max(target_px, composite)
            else:
                extended = composite < target_px
                target_px = min(target_px, composite)

        tp_touch = target_px + half if side == 1 else target_px - half
        hit = high >= tp_touch if side == 1 else low <= tp_touch
        if hit:
            if extended:
                reason = "TP_COMPOSITE"
            elif cfg.risk_mode in {"mode_c", "mode_d"}:
                reason = "TP_FIXED"
            else:
                reason = "TP"  # Baseline Mode B keeps its original label.
            self._close_position(target_px, reason, timestamp)
            return True
        return False

    def _close_position(
        self, exit_fill: float, reason: str, timestamp: int
    ) -> None:
        position = self._position
        assert position is not None
        self._position = None
        cfg = self.config
        fee = cfg.fee_rate
        exit_fee = position.qty * exit_fill * fee
        gross = (
            (exit_fill - position.entry_fill) * position.qty
            if position.side == 1
            else (position.entry_fill - exit_fill) * position.qty
        )
        total_fees = position.entry_fee + exit_fee
        net = gross - total_fees
        self.equity += net

        if reason == "LIQUIDATION" or self.equity <= 0.0:
            self.equity = 0.0
            self.blown_account = True
            self._halted = True
            self._pending = None

        # Fixed-USD-risk modes use the exact stop distance as 1R, so Mode C/D
        # expectancy and R-multiples are directly comparable.
        risk_unit = (
            cfg.sl_usd
            if cfg.risk_mode in {"guarded", "mode_c", "mode_d"}
            else cfg.tp_usd
        )
        self.trades.append(
            TradeRecord(
                entry_ts=position.entry_ts,
                exit_ts=timestamp,
                side=position.side,
                entry_price=position.entry_fill,
                exit_price=exit_fill,
                size=position.qty,
                gross_pnl=gross,
                net_pnl=net,
                fees=total_fees,
                slippage=0.0,
                r_multiple=net / risk_unit if risk_unit > 0 else 0.0,
                exit_reason=reason,
                hold_minutes=max(
                    0, int((timestamp - position.entry_ts) // _MS_PER_MINUTE)
                ),
                total_spread_cost_usd=position.qty * cfg.spread_usd,
                total_fees_usd=total_fees,
                bars_held=position.bars_held,
            )
        )
