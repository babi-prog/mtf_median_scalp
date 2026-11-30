"""CLI entry point for the memory-bounded M1 backtesting engine.

Three strategy profiles are available: the original R-based median reversion
strategy (unchanged), the V1 composite median scalper (Mode A / Mode B), and
the V2 refined scalper with asymmetric Mode C / Mode D execution.
"""

from __future__ import annotations

import argparse
import csv
import gc
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Iterator

# Polars' multi-threaded streaming buffers alone can push peak RSS past the
# 150 MB ceiling on Windows.  A single worker keeps allocations auditable.
os.environ.setdefault("POLARS_MAX_THREADS", "1")

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from core.data_loader import StreamingParquetLoader, parquet_row_count
from core.engine import BacktestEngine, EngineConfig, ExecutionEngine
from core.metrics import (
    compute_metrics,
    export_trades_csv,
    format_comparison_report,
    format_report,
    format_v2_comparison_report,
    get_peak_rss_mb as _os_peak_rss_mb,
    trim_working_set,
)
from strategies.median_reversion import MedianReversionStrategy, StrategyConfig
from strategies.mtf_median_scalp import (
    EDGE_MIN_IS_EXP_R,
    EDGE_MIN_IS_TRADES,
    EDGE_MIN_OOS_EXP_R,
    ExitModel,
    MtfMedianScalpStrategy,
    StrategyConfig as MtfStrategyConfig,
    StreamingSweepEvaluator,
    StreamingV2SweepState,
    SweepBar,
    SweepParamConfig,
)

DEFAULT_DATA = "./output/BTCUSDT_M1.parquet"
DEFAULT_SWEEP_OUT = "./output/mtf_median_zero_friction_sweep.csv"
DEFAULT_IS_RATIO = 0.70

SWEEP_CSV_COLUMNS = [
    "Z_Thresh",
    "Window",
    "Exit_Type",
    "Trend_Filter",
    "IS_Trades",
    "IS_Win_Rate%",
    "IS_Gross_PnL",
    "IS_Profit_Factor",
    "IS_Exp_R",
    "IS_Max_DD%",
    "OOS_Trades",
    "OOS_Win_Rate%",
    "OOS_Exp_R",
    "Max_Breakeven_Fee_bps",
    "Edge_Flag",
]

# A row is [EDGE] only when all three anti-overfitting gates pass: enough
# in-sample trades, positive net IS expectancy, and a positive OOS holdout.
EDGE_EXPECTANCY_MIN = EDGE_MIN_IS_EXP_R
EDGE_OOS_EXPECTANCY_MIN = EDGE_MIN_OOS_EXP_R

# Explicit CLI overrides are layered on top of these per-mode presets.
MODE_PRESETS: dict[str, dict[str, object]] = {
    "unbounded": {
        "v2_filters": False,
        "tp_usd": 1.50,
        "sl_usd": 3.00,
        "dynamic_composite_tp": False,
    },
    "guarded": {
        "v2_filters": False,
        "tp_usd": 1.50,
        "sl_usd": 3.00,
        "dynamic_composite_tp": False,
    },
    "compare": {
        "v2_filters": False,
        "tp_usd": 1.50,
        "sl_usd": 3.00,
        "dynamic_composite_tp": False,
    },
    "mode_c": {
        "v2_filters": True,
        "tp_usd": 4.50,
        "sl_usd": 2.25,
        "dynamic_composite_tp": True,
    },
    "mode_d": {
        "v2_filters": True,
        "tp_usd": 6.00,
        "sl_usd": 2.00,
        "dynamic_composite_tp": False,
    },
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Memory-bounded M1 BTCUSDT strategy backtester"
    )
    parser.add_argument(
        "--data", type=Path, default=Path(DEFAULT_DATA), help="Parquet input path"
    )
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument(
        "--strategy",
        choices=("median_reversion", "mtf_median_scalp"),
        # Retained for backwards compatibility: an unqualified single run keeps
        # the historical default.  Pass --strategy explicitly to select MTF.
        default="median_reversion",
    )
    parser.add_argument(
        "--risk-mode",
        choices=(
            "unbounded",
            "guarded",
            "mode_c",
            "mode_d",
            "compare",
            "compare_v2",
        ),
        default="unbounded",
    )
    parser.add_argument("--capital", type=float, default=100.0)
    parser.add_argument("--risk-pct", type=float, default=0.03)
    parser.add_argument("--compounding", action="store_true")
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--tick-size", type=float, default=0.10)
    parser.add_argument("--min-rr", type=float, default=3.0)
    parser.add_argument(
        "--max-leverage",
        type=float,
        default=None,
        help="Default 25 for median_reversion, 200 for mtf_median_scalp",
    )
    # Legacy R-based strategy parameters.
    parser.add_argument("--envelope", choices=("std", "atr"), default="std")
    parser.add_argument("--stretch-mult", type=float, default=2.5)
    parser.add_argument("--atr-scale", type=float, default=4.0)
    parser.add_argument("--max-drift-mult", type=float, default=1.5)
    parser.add_argument("--min-confirm", type=int, default=3)
    parser.add_argument("--max-confirm", type=int, default=5)
    # Fixed-lot / friction / risk parameters.  None means "use the preset for
    # the selected risk mode"; an explicit value always wins.
    parser.add_argument("--lot-size", type=float, default=0.02)
    parser.add_argument("--tp-usd", type=float, default=None)
    parser.add_argument("--sl-usd", type=float, default=None)
    parser.add_argument("--spread-pips", type=float, default=2.0)
    parser.add_argument("--pip-size", type=float, default=1.0)
    parser.add_argument("--min-body-ratio", type=float, default=0.55)
    parser.add_argument("--displacement-mult", type=float, default=1.20)
    # V2 signal refinements.
    parser.add_argument("--z-window", type=int, default=60)
    parser.add_argument("--z-threshold", type=float, default=2.0)
    parser.add_argument("--htf-slope-bars", type=int, default=15)
    parser.add_argument(
        "--disable-v2-filters",
        action="store_true",
        help="Force the exact V1 trigger path for any risk mode",
    )
    # Zero-friction / raw-edge discovery system.
    parser.add_argument(
        "--zero-friction",
        action="store_true",
        help=(
            "Force taker fee, maker fee, slippage and spread to exactly $0.00 "
            "(single-run and sweep modes)"
        ),
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Run the 90-combination MTF Median Scalper V2 parameter sweep",
    )
    parser.add_argument(
        "--sweep-out",
        type=Path,
        default=Path(DEFAULT_SWEEP_OUT),
        help="CSV destination for the parameter sweep results",
    )
    parser.add_argument(
        "--is-ratio",
        type=float,
        default=DEFAULT_IS_RATIO,
        help="Chronological in-sample fraction (first N bars); rest is OOS",
    )
    parser.add_argument(
        "--min-trades",
        type=int,
        default=EDGE_MIN_IS_TRADES,
        help="Minimum IS trades required before a row can be flagged [EDGE]",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32_768,
        help="Arrow record batch size for the streaming sweep",
    )
    parser.add_argument(
        "--max-rss-mb",
        type=float,
        default=150.0,
        help="Peak OS RSS budget enforced by the sweep telemetry",
    )
    parser.add_argument("--initial-equity", type=float, default=1000.0)
    parser.add_argument("--export-trades", type=str, default=None)
    parser.add_argument(
        "--generate-sample",
        type=int,
        default=None,
        metavar="N",
        help="Generate an N-bar synthetic OU M1 Parquet file at --data and exit",
    )
    return parser


def generate_sample(
    path: str | Path,
    rows: int,
    *,
    seed: int = 20260101,
    batch_size: int = 100_000,
) -> int:
    """Write a synthetic OU M1 dataset via batched Parquet parts + streaming sink."""

    if rows <= 0:
        raise ValueError("--generate-sample must be positive")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    start_ms = int(
        datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000
    )
    level = 30_000.0
    theta = 0.02
    sigma = 110.0
    previous_close = level

    scratch = Path(
        tempfile.mkdtemp(prefix="ou_m1_", dir=str(destination.parent))
    )
    parts: list[str] = []
    try:
        for offset, batch_index in zip(
            range(0, rows, batch_size), range((rows + batch_size - 1) // batch_size)
        ):
            size = min(batch_size, rows - offset)
            closes = np.empty(size, dtype=np.float64)
            for j in range(size):
                previous_close += theta * (level - previous_close) + sigma * rng.standard_normal()
                closes[j] = round(previous_close, 2)

            opens = np.empty(size, dtype=np.float64)
            opens[0] = round(level if offset == 0 else closes[0] - rng.normal(0, 30), 2)
            opens[1:] = closes[:-1]
            opens += rng.normal(0, 6.0, size)
            opens = np.round(opens, 2)

            lower_wick = 2.0 + rng.exponential(55.0, size)
            upper_wick = 2.0 + rng.exponential(55.0, size)
            # Periodic exhaustion clusters make the smoke test deterministic.
            for j in range(17, size, 53):
                lower_wick[j] += 210.0 if (j // 53) % 2 == 0 else 0.0
                upper_wick[j] += 210.0 if (j // 53) % 2 == 1 else 0.0

            highs = np.maximum(opens, closes) + upper_wick
            lows = np.maximum(0.01, np.minimum(opens, closes) - lower_wick)
            volume = 1.0 + rng.exponential(18.0, size)
            timestamps = start_ms + np.arange(offset, offset + size, dtype=np.int64) * 60_000

            frame = pl.DataFrame(
                {
                    "timestamp": timestamps,
                    "open": opens,
                    "high": np.round(highs, 2),
                    "low": np.round(lows, 2),
                    "close": closes,
                    "volume": np.round(volume, 6),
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
            part = scratch / f"part_{batch_index:05d}.parquet"
            frame.write_parquet(str(part), compression="zstd")
            parts.append(str(part))
            del frame, closes, opens, highs, lows, volume, timestamps
            gc.collect()
            trim_working_set()

        pl.scan_parquet(parts, glob=False).sink_parquet(
            str(destination), compression="zstd"
        )
        trim_working_set()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    return int(parquet_row_count(destination))


def _max_leverage(args: argparse.Namespace) -> float:
    if args.max_leverage is not None:
        return args.max_leverage
    return 25.0 if args.strategy == "median_reversion" else 200.0


def _mode_settings(
    args: argparse.Namespace, risk_mode: str
) -> dict[str, object]:
    """Resolve preset defaults, then apply explicit CLI overrides."""

    settings = dict(MODE_PRESETS[risk_mode])
    if args.tp_usd is not None:
        settings["tp_usd"] = args.tp_usd
    if args.sl_usd is not None:
        settings["sl_usd"] = args.sl_usd
    if args.disable_v2_filters:
        settings["v2_filters"] = False
    return settings


def _max_breakeven_fee_bps(
    trades: object,
) -> tuple[float, float, float]:
    """Round-trip fee (bps) that would wipe out gross PnL.

    ``fee_bps`` is charged on both entry and exit notional, so the breakeven
    rate is ``gross_pnl / (entry_notional + exit_notional) * 10_000``.
    """

    gross_pnl = 0.0
    roundtrip_notional = 0.0
    for trade in trades:  # type: ignore[union-attr]
        gross_pnl += float(getattr(trade, "gross_pnl", 0.0))
        size = float(getattr(trade, "size", 0.0))
        entry = float(getattr(trade, "entry_price", 0.0))
        exit_price = float(getattr(trade, "exit_price", 0.0))
        roundtrip_notional += size * (entry + exit_price)
    if roundtrip_notional > 0.0:
        breakeven = gross_pnl / roundtrip_notional * 10_000.0
    else:
        breakeven = 0.0
    return breakeven, gross_pnl, roundtrip_notional


def _print_single_run_breakeven(trades: object) -> None:
    breakeven, gross_pnl, notional = _max_breakeven_fee_bps(trades)
    print(
        f"Max Breakeven Fee (round-trip): {breakeven:.3f} bps | "
        f"Gross PnL: ${gross_pnl:,.2f} | "
        f"Round-trip notional: ${notional:,.2f}"
    )


def _run_legacy(args: argparse.Namespace, data_path: Path) -> tuple[object, int]:
    """Original R-based engine path; behaviour is intentionally unchanged."""

    strategy_cfg = StrategyConfig(
        stretch_mult=args.stretch_mult,
        envelope=args.envelope,
        atr_scale=args.atr_scale,
        max_drift_mult=args.max_drift_mult,
        min_confirm=args.min_confirm,
        max_confirm=args.max_confirm,
    )
    strategy = MedianReversionStrategy(strategy_cfg)
    engine = BacktestEngine(
        EngineConfig(
            capital=args.capital,
            risk_pct=args.risk_pct,
            compounding=args.compounding,
            # Zero-friction: fees and the tick-based fill/slippage model are
            # both removed, so entries and exits fill at the raw price.
            fee_bps=0.0 if args.zero_friction else args.fee_bps,
            tick_size=0.0 if args.zero_friction else args.tick_size,
            min_rr=args.min_rr,
            max_leverage=_max_leverage(args),
        )
    )

    total_rows = parquet_row_count(data_path)
    loader = StreamingParquetLoader(
        data_path, args.chunk_size, strategy=strategy
    )
    start = time.perf_counter()
    for chunk, valid_start_idx in loader:
        signals = strategy.generate_signals(chunk, valid_start_idx)
        engine.consume(signals)
        del signals, chunk
        gc.collect()
        trim_working_set()

    engine.finalize()
    runtime = max(time.perf_counter() - start, 1e-9)
    report = compute_metrics(
        trades=engine.trades,
        equity_snapshots=engine.equity_snapshots,
        initial_capital=args.capital,
        rows_streamed=total_rows,
        runtime_s=runtime,
        peak_mb=get_peak_rss_mb(),
        skipped_entries=engine.skipped_entries,
    )
    _print_single_run_breakeven(engine.trades)
    return report, total_rows


def _run_mtf_mode(
    args: argparse.Namespace,
    data_path: Path,
    risk_mode: str,
    settings: dict[str, object],
) -> tuple[object, int, object]:
    """One fixed-lot run; the engine instance is returned for trade export."""

    strategy = MtfMedianScalpStrategy(
        MtfStrategyConfig(
            min_body_ratio=args.min_body_ratio,
            displacement_mult=args.displacement_mult,
            v2_filters=bool(settings["v2_filters"]),
            z_window=args.z_window,
            z_threshold=args.z_threshold,
            htf_slope_bars=args.htf_slope_bars,
        )
    )
    engine = ExecutionEngine(
        EngineConfig(
            capital=args.capital,
            # Zero-friction: no commission and no bid/ask spread, so fills are
            # exactly the bar price and net PnL equals gross PnL.
            fee_bps=0.0 if args.zero_friction else args.fee_bps,
            max_leverage=_max_leverage(args),
            lot_size=args.lot_size,
            risk_mode=risk_mode,
            spread_pips=0.0 if args.zero_friction else args.spread_pips,
            pip_size=args.pip_size,
            tp_usd=float(settings["tp_usd"]),
            sl_usd=float(settings["sl_usd"]),
            dynamic_composite_tp=bool(settings["dynamic_composite_tp"]),
        )
    )

    total_rows = parquet_row_count(data_path)
    # The loader derives its halo from strategy.required_halo() (1472 in V1,
    # 1536 in V2), so Z-score and HTF lookbacks are exact at every seam.
    loader = StreamingParquetLoader(
        data_path, args.chunk_size, strategy=strategy
    )
    start = time.perf_counter()
    for chunk, valid_start_idx in loader:
        signals = strategy.generate_signals(chunk, valid_start_idx)
        engine.consume(signals)
        del signals, chunk
        gc.collect()
        trim_working_set()

    engine.finalize()
    runtime = max(time.perf_counter() - start, 1e-9)
    report = compute_metrics(
        trades=engine.trades,
        equity_snapshots=engine.equity_snapshots,
        initial_capital=args.capital,
        rows_streamed=total_rows,
        runtime_s=runtime,
        peak_mb=get_peak_rss_mb(),
        skipped_entries=engine.skipped_entries,
        blown_account=engine.blown_account,
    )
    _print_single_run_breakeven(engine.trades)
    return report, total_rows, engine


def _export(path: str | None, engine: object, suffix: str = "") -> None:
    if not path:
        return
    destination = Path(path)
    if suffix:
        destination = destination.with_name(
            f"{destination.stem}{suffix}{destination.suffix}"
        )
    written = export_trades_csv(engine.trades, destination)
    print(f"Exported {written:,} closed trades -> {destination}\n")


def _release() -> None:
    """Reclaim allocator arenas after an engine has been dropped by the caller."""

    gc.collect()
    trim_working_set()


def get_peak_rss_mb() -> float:
    """Return peak OS RSS in MB across Windows, Linux and macOS.

    Windows has no ``resource`` module.  ``psutil`` exposes the OS
    ``PeakWorkingSetSize`` high-water mark (``memory_info().peak_wset``), with
    the repository's ``ctypes`` ``K32GetProcessMemoryInfo`` reader as a
    fallback.  POSIX uses ``resource.getrusage(RUSAGE_SELF).ru_maxrss``.
    """

    if sys.platform == "win32":
        try:
            import psutil

            info = psutil.Process().memory_info()
            peak_wset = getattr(info, "peak_wset", None)
            if peak_wset:
                return float(peak_wset) / (1024.0 * 1024.0)
        except (ImportError, OSError, AttributeError):  # pragma: no cover
            pass
        # ctypes GetProcessMemoryInfo / K32GetProcessMemoryInfo fallback.
        return _os_peak_rss_mb()

    try:
        import resource
    except ImportError:  # pragma: no cover - non-Windows oddball
        return _os_peak_rss_mb()

    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def stream_ohlc_batches(
    parquet_path: Path,
    batch_size: int = 32_768,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Yield fixed-size (open, high, low, close) float64 arrays from Parquet.

    Only the four price columns are projected, so the 3.1M-row file is never
    materialised as a DataFrame or a full Arrow table.  Lower/upper-case
    schemas (``Open`` grown-export vs ``open``) are resolved per column.
    """

    parquet = pq.ParquetFile(parquet_path)
    schema_cols = {name.lower(): name for name in parquet.schema.names}
    col_map = [schema_cols[c] for c in ("open", "high", "low", "close")]

    for batch in parquet.iter_batches(batch_size=batch_size, columns=col_map):
        opens = batch.column(0).to_numpy(zero_copy_only=False).astype(
            np.float64, copy=False
        )
        highs = batch.column(1).to_numpy(zero_copy_only=False).astype(
            np.float64, copy=False
        )
        lows = batch.column(2).to_numpy(zero_copy_only=False).astype(
            np.float64, copy=False
        )
        closes = batch.column(3).to_numpy(zero_copy_only=False).astype(
            np.float64, copy=False
        )
        yield opens, highs, lows, closes
        del batch, opens, highs, lows, closes


def build_sweep_configs(notional_usd: float = 100.0) -> list[SweepParamConfig]:
    """Generate the 5 x 3 x 3 x 2 = 90 parameter grid.

    Risk is ATR-normalised inside the evaluator: 1R is one ATR(14) in USD, so
    the legacy fixed-dollar fields are retained only for API compatibility.
    """

    z_thresholds = [1.2, 1.5, 1.8, 2.0, 2.5]
    z_windows = [30, 60, 120]
    exit_models = [
        ExitModel.EXIT_A_MEDIAN,
        ExitModel.EXIT_B_FIXED_1_5R,
        ExitModel.EXIT_C_FIXED_2_0R,
    ]
    trend_filters = [True, False]

    return [
        SweepParamConfig(
            z_thresh=z_thresh,
            z_window=window,
            exit_type=exit_model,
            trend_filter=trend_filter,
            atr_period=14,
            atr_floor_usd=0.01,
            sl_usd=2.00,
            risk_unit_usd=2.00,
            notional_usd=notional_usd,
        )
        for z_thresh, window, exit_model, trend_filter in product(
            z_thresholds, z_windows, exit_models, trend_filters
        )
    ]


def run_parameter_sweep(
    parquet_path: Path,
    csv_out: Path,
    zero_friction: bool = True,
    initial_equity: float = 1000.0,
    notional_usd: float = 100.0,
    batch_size: int = 32_768,
    max_rss_mb: float = 150.0,
    is_ratio: float = DEFAULT_IS_RATIO,
    min_trades: int = EDGE_MIN_IS_TRADES,
) -> list[dict[str, object]]:
    """Stream the Parquet file once and score all 90 configurations together.

    A single shared V2/ATR/Z-score state is advanced per bar and fanned out to
    90 lightweight evaluator state machines.  Bars are split chronologically:
    the first ``is_ratio`` fraction is in-sample (ranking/selection) and the
    tail is the untouched out-of-sample holdout.
    """

    if not 0.0 < float(is_ratio) < 1.0:
        raise ValueError("--is-ratio must be strictly between 0 and 1")
    if int(batch_size) <= 0:
        raise ValueError("--batch-size must be positive")

    t0 = time.perf_counter()
    configs = build_sweep_configs(notional_usd=notional_usd)
    shared_state = StreamingV2SweepState(
        z_windows=(30, 60, 120),
        htf_slope_bars=15,
        atr_period=14,
        atr_floor_usd=0.01,
    )
    evaluators = [
        StreamingSweepEvaluator(
            cfg=config,
            initial_equity=initial_equity,
            zero_friction=zero_friction,
            min_trades=min_trades,
        )
        for config in configs
    ]

    windows = (30, 60, 120)
    # Dispatch tiering: only evaluators whose threshold is inside the current
    # |Z| band are stepped on a signal bar.  Open positions are tracked in a
    # small active set and are always stepped so SL/TP management is exact.
    tiers: dict[int, list[tuple[float, list[StreamingSweepEvaluator]]]] = {
        window: [] for window in windows
    }
    grouped: dict[int, dict[float, list[StreamingSweepEvaluator]]] = {
        window: {} for window in windows
    }
    for evaluator in evaluators:
        grouped[evaluator.cfg.z_window].setdefault(
            evaluator.cfg.z_thresh, []
        ).append(evaluator)
    for window in windows:
        tiers[window] = sorted(grouped[window].items())
    min_threshold = min(config.z_thresh for config in configs)
    active: set[StreamingSweepEvaluator] = set()

    expected_bars = int(pq.ParquetFile(parquet_path).metadata.num_rows)
    split_index = max(
        1, min(expected_bars, int(round(expected_bars * float(is_ratio))))
    )

    total_bars = 0
    bar_index = 0
    batch_idx = 0
    last_close = 0.0
    rss_breached = False
    peak_rss_seen = 0.0

    for opens, highs, lows, closes in stream_ohlc_batches(
        parquet_path, batch_size=batch_size
    ):
        batch_idx += 1
        # ``tolist`` converts the whole batch in C; far cheaper than calling
        # float() on every NumPy scalar inside the hot loop.
        batch_opens = opens.tolist()
        batch_highs = highs.tolist()
        batch_lows = lows.tolist()
        batch_closes = closes.tolist()

        for open_price, high, low, close in zip(
            batch_opens, batch_highs, batch_lows, batch_closes
        ):
            last_close = close
            (
                median,
                htf_trend,
                z_map,
                atr,
                long_setup,
                short_setup,
                prev_median,
            ) = shared_state.update(open_price, high, low, close)
            bar = SweepBar(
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
                in_is=bar_index < split_index,
            )
            bar_index += 1

            # 1) Step open positions first: SL-first exits must never be
            #    displaced by signal dispatch on the same bar.
            if active:
                for evaluator in tuple(active):
                    evaluator.on_bar(bar, z_map.get(evaluator.cfg.z_window))
                    if (
                        evaluator.pos_side == 0
                        and evaluator.pending_side == 0
                    ):
                        active.discard(evaluator)

            # 2) Dispatch fresh signals only when the V2 candle/median setup
            #    is actually present and |Z| clears the lowest grid threshold.
            if atr is not None and (long_setup or short_setup):
                for window in windows:
                    z_score = z_map.get(window)
                    if z_score is None:
                        continue
                    if z_score < -min_threshold:
                        if not long_setup:
                            continue
                    elif z_score > min_threshold:
                        if not short_setup:
                            continue
                    else:
                        continue
                    magnitude = -z_score if z_score < 0.0 else z_score
                    for threshold, group in tiers[window]:
                        if magnitude < threshold:
                            continue
                        for evaluator in group:
                            if evaluator in active:
                                continue
                            evaluator.on_bar(bar, z_score)
                            if (
                                evaluator.pos_side != 0
                                or evaluator.pending_side != 0
                            ):
                                active.add(evaluator)

        total_bars += len(batch_closes)
        del batch_opens, batch_highs, batch_lows, batch_closes

        # Periodic allocator hygiene: drop Arrow/Polars scratch buffers and
        # collect cycles so the OS working set stays flat on Windows.
        if batch_idx % 10 == 0:
            pa.default_memory_pool().release_unused()
            gc.collect()
            trim_working_set()
            peak_rss_seen = max(peak_rss_seen, get_peak_rss_mb())
            if peak_rss_seen > max_rss_mb and not rss_breached:
                rss_breached = True
                print(
                    f"[WARN] Peak RSS {peak_rss_seen:.1f} MB exceeded budget "
                    f"({max_rss_mb:.1f} MB) at bar {total_bars:,}",
                    file=sys.stderr,
                )
        if batch_idx % 20 == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"[sweep] {total_bars:,}/{expected_bars:,} bars | "
                f"{get_peak_rss_mb():.1f} MB | {elapsed:.1f}s",
                file=sys.stderr,
            )

    # Mark any position still open at the final print to market, then freeze.
    for evaluator in evaluators:
        evaluator.finalize(last_close)

    pa.default_memory_pool().release_unused()
    gc.collect()
    trim_working_set()

    rows = [evaluator.summary_row() for evaluator in evaluators]
    rows.sort(
        key=lambda row: (
            float(row["IS_Exp_R"]),
            float(row["OOS_Exp_R"]),
            int(row["IS_Trades"]),
        ),
        reverse=True,
    )

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SWEEP_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    elapsed = time.perf_counter() - t0
    peak_rss = get_peak_rss_mb()
    is_bars = min(split_index, total_bars)
    oos_bars = max(total_bars - is_bars, 0)
    print_ranked_sweep_table(
        rows=rows,
        total_bars=total_bars,
        is_bars=is_bars,
        oos_bars=oos_bars,
        elapsed_sec=elapsed,
        peak_rss_mb=peak_rss,
        max_rss_mb=max_rss_mb,
        zero_friction=zero_friction,
        csv_out=csv_out,
        rss_breached=rss_breached,
        min_trades=min_trades,
    )
    return rows


def print_ranked_sweep_table(
    rows: list[dict[str, object]],
    total_bars: int,
    is_bars: int,
    oos_bars: int,
    elapsed_sec: float,
    peak_rss_mb: float,
    max_rss_mb: float,
    zero_friction: bool,
    csv_out: Path,
    rss_breached: bool = False,
    min_trades: int = EDGE_MIN_IS_TRADES,
) -> None:
    GREEN = "\033[92m"
    BOLD = "\033[1m"
    RESET = "\033[0m"
    mode_tag = (
        "ZERO-FRICTION ($0.00 FEE/SLIP/SPREAD)"
        if zero_friction
        else "LIVE-FRICTION"
    )

    print(
        f"\n{BOLD}=== MTF MEDIAN SCALPER V2 RAW EDGE SWEEP [{mode_tag}] ==={RESET}"
    )
    print(
        f"Grid Combos: {len(rows)} | Elapsed: {elapsed_sec:.2f}s | "
        f"CSV: {csv_out}"
    )
    if zero_friction:
        print(
            "Execution friction: taker_fee=$0.00 | maker_fee=$0.00 | "
            "slippage=$0.00 | spread=$0.00"
        )
    rss_ok = (not rss_breached) and peak_rss_mb < max_rss_mb
    print(
        f"RSS guard: {'PASS' if rss_ok else 'FAIL'} "
        f"(peak {peak_rss_mb:.2f} MB < {max_rss_mb:.1f} MB)"
    )

    header = (
        f"{'Rank':>4} | {'Flag':^6} | {'Z_Thresh':>8} | {'Window':>6} | "
        f"{'Exit_Type':<14} | {'Trend_Filter':<12} | {'IS_Trades':>9} | "
        f"{'IS_Win%':>8} | {'IS_Gross$':>10} | {'IS_PF':>7} | "
        f"{'IS_Exp_R':>9} | {'IS_DD%':>7} | {'OOS_Trades':>10} | "
        f"{'OOS_Win%':>8} | {'OOS_Exp_R':>9} | {'BE_Fee_bps':>10}"
    )
    separator = "-" * len(header)
    print(separator)
    print(header)
    print(separator)

    edge_hits = 0
    for index, row in enumerate(rows, start=1):
        is_edge = str(row.get("Edge_Flag", "")) == "EDGE"
        if is_edge:
            edge_hits += 1
        flag = "[EDGE]" if is_edge else ""
        line = (
            f"{index:>4} | {flag:^6} | {float(row['Z_Thresh']):>8.1f} | "
            f"{int(row['Window']):>6} | {str(row['Exit_Type']):<14} | "
            f"{str(row['Trend_Filter']):<12} | {int(row['IS_Trades']):>9,} | "
            f"{float(row['IS_Win_Rate%']):>7.2f}% | "
            f"{float(row['IS_Gross_PnL']):>10.2f} | "
            f"{float(row['IS_Profit_Factor']):>7.3f} | "
            f"{float(row['IS_Exp_R']):>+9.4f} | "
            f"{float(row['IS_Max_DD%']):>6.2f}% | "
            f"{int(row['OOS_Trades']):>10,} | "
            f"{float(row['OOS_Win_Rate%']):>7.2f}% | "
            f"{float(row['OOS_Exp_R']):>+9.4f} | "
            f"{float(row['Max_Breakeven_Fee_bps']):>10.3f}"
        )
        if is_edge:
            print(f"{GREEN}{BOLD}{line}{RESET}")
        else:
            print(line)

    print(separator)
    print(
        f"Total bars processed: {total_bars:,} "
        f"(IS: {is_bars:,} | OOS: {oos_bars:,})"
    )
    print(
        f"Peak OS RSS: {peak_rss_mb:.2f} MB "
        f"({'PASS' if rss_ok else 'FAIL'} < {max_rss_mb:.1f} MB)"
    )
    print(
        f"[EDGE] candidates (IS_Trades >= {min_trades:,} & "
        f"IS_Exp_R > +{EDGE_EXPECTANCY_MIN:.2f}R & "
        f"OOS_Exp_R > {EDGE_OOS_EXPECTANCY_MIN:+.2f}R): "
        f"{edge_hits} / {len(rows)}"
    )


def run(args: argparse.Namespace) -> tuple[object, int]:
    if args.generate_sample is not None:
        written = generate_sample(args.data, args.generate_sample)
        print(f"Synthetic OU M1 dataset written: {args.data} ({written:,} rows)\n")

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Parquet input not found: {data_path}")

    if args.sweep:
        # The sweep is intrinsically the MTF Median Scalper V2 grid; --strategy
        # only selects the single-run engine path below.
        rows = run_parameter_sweep(
            parquet_path=data_path,
            csv_out=Path(args.sweep_out),
            zero_friction=bool(args.zero_friction),
            initial_equity=float(args.initial_equity),
            batch_size=int(args.batch_size),
            max_rss_mb=float(args.max_rss_mb),
            is_ratio=float(args.is_ratio),
            min_trades=int(args.min_trades),
        )
        return rows, 0

    if args.zero_friction:
        print(
            "Zero-friction overrides active: taker_fee=$0.00 | maker_fee=$0.00 | "
            "slippage=$0.00 | spread=$0.00"
        )

    pl.Config.set_streaming_chunk_size(max(1, int(args.chunk_size)))

    if args.strategy == "median_reversion":
        report, total_rows = _run_legacy(args, data_path)
        print(format_report(report))
        return report, total_rows

    if args.risk_mode == "compare":
        baseline = _mode_settings(args, "guarded")
        report_a, total_rows, engine_a = _run_mtf_mode(
            args, data_path, "unbounded", baseline
        )
        _export(args.export_trades, engine_a, ".mode_a")
        del engine_a
        _release()

        report_b, _, engine_b = _run_mtf_mode(
            args, data_path, "guarded", baseline
        )
        _export(args.export_trades, engine_b, ".mode_b")
        del engine_b
        _release()
        print(
            format_comparison_report(report_a, report_b)
            + "\n\nPeak OS RSS (process high-water mark): "
            f"{max(report_a.peak_rss_mb, report_b.peak_rss_mb):.2f} MB "
            f"[{report_b.status}]"
        )
        return report_b, total_rows

    if args.risk_mode == "compare_v2":
        report_b, total_rows, engine_b = _run_mtf_mode(
            args, data_path, "guarded", _mode_settings(args, "guarded")
        )
        _export(args.export_trades, engine_b, ".mode_b")
        del engine_b
        _release()

        report_c, _, engine_c = _run_mtf_mode(
            args, data_path, "mode_c", _mode_settings(args, "mode_c")
        )
        _export(args.export_trades, engine_c, ".mode_c")
        del engine_c
        _release()

        report_d, _, engine_d = _run_mtf_mode(
            args, data_path, "mode_d", _mode_settings(args, "mode_d")
        )
        _export(args.export_trades, engine_d, ".mode_d")
        del engine_d
        _release()
        print(
            format_v2_comparison_report(report_b, report_c, report_d)
            + "\n\nPeak OS RSS (process high-water mark): "
            f"{max(report_b.peak_rss_mb, report_c.peak_rss_mb, report_d.peak_rss_mb):.2f} MB "
            f"[{report_d.status}]"
        )
        return report_d, total_rows

    settings = _mode_settings(args, args.risk_mode)
    report, total_rows, engine = _run_mtf_mode(
        args, data_path, args.risk_mode, settings
    )
    _export(args.export_trades, engine)
    del engine
    _release()
    print(format_report(report))
    return report, total_rows


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except Exception as exc:  # pragma: no cover - CLI diagnostics
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
