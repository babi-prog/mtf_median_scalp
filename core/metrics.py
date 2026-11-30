"""Institutional telemetry: risk/return metrics, RSS audit and CSV export."""

from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

__all__ = [
    "TradeRecord",
    "BacktestReport",
    "peak_rss_mb",
    "get_peak_rss_mb",
    "trim_working_set",
    "compute_metrics",
    "format_report",
    "format_comparison_report",
    "format_v2_comparison_report",
    "PerformanceSummary",
    "export_trades_csv",
]

RSS_CEILING_MB = 150.0
TRADING_DAYS_PER_YEAR = 365


@dataclass(slots=True)
class TradeRecord:
    entry_ts: int
    exit_ts: int
    side: int
    entry_price: float
    exit_price: float
    size: float
    gross_pnl: float
    net_pnl: float
    fees: float
    slippage: float
    r_multiple: float
    exit_reason: str
    hold_minutes: int
    total_spread_cost_usd: float = 0.0
    total_fees_usd: float = 0.0
    bars_held: int = 0


@dataclass(frozen=True)
class BacktestReport:
    rows_streamed: int
    runtime_s: float
    rows_per_second: float
    peak_rss_mb: float
    initial_equity: float
    final_equity: float
    net_pnl: float
    net_pnl_pct: float
    gross_pnl: float
    total_fees: float
    total_slippage: float
    total_trades: int
    long_trades: int
    short_trades: int
    win_rate: float
    profit_factor: float
    expectancy_dollar: float
    expectancy_r: float
    sharpe: float
    sortino: float
    max_dd_pct: float
    max_dd_dollar: float
    avg_hold_minutes: float
    sl_pct: float
    tp_3r_pct: float
    tp_median_pct: float
    eod_pct: float
    r_mean: float
    r_median: float
    r_std: float
    r_min: float
    r_p25: float
    r_p75: float
    r_p90: float
    r_max: float
    r_histogram: tuple[tuple[str, int], ...]
    skipped_entries: int = 0
    total_fees_usd: float = 0.0
    total_spread_cost: float = 0.0
    blown_account: bool = False
    status: str = "SURVIVED"
    max_hold_minutes: int = 0
    tp_pct: float = 0.0
    tp_fixed_pct: float = 0.0
    tp_composite_pct: float = 0.0
    liquidation_pct: float = 0.0

    @property
    def rss_pass(self) -> bool:
        return self.peak_rss_mb < RSS_CEILING_MB


def get_peak_rss_mb() -> float:
    """Peak OS working set in MiB, including native Rust/Polars allocations.

    Windows uses ``K32GetProcessMemoryInfo`` (with a ``psapi`` fallback) and
    reads ``PeakWorkingSetSize``.  ``tracemalloc`` is deliberately not used:
    it cannot see allocator arenas owned by Polars.
    """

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

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        process = kernel32.GetCurrentProcess()

        candidates = (
            (kernel32, "K32GetProcessMemoryInfo"),
            ("psapi", "GetProcessMemoryInfo"),
        )
        errors: list[str] = []
        for dll, name in candidates:
            try:
                library = (
                    ctypes.WinDLL(dll, use_last_error=True)
                    if isinstance(dll, str)
                    else dll
                )
                query = getattr(library, name)
            except (AttributeError, OSError) as exc:  # pragma: no cover - legacy builds
                errors.append(f"{name}: {exc}")
                continue
            query.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            query.restype = wintypes.BOOL
            if query(process, ctypes.byref(counters), counters.cb):
                return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
            errors.append(f"{name}: {ctypes.get_last_error()}")
        raise OSError("Unable to read OS peak working set (" + "; ".join(errors) + ")")

    import resource

    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Linux reports KiB, macOS reports bytes.
    return value if sys.platform == "darwin" else value / 1024.0


def peak_rss_mb() -> float:
    """Backwards-compatible alias for :func:`get_peak_rss_mb`."""

    return get_peak_rss_mb()


def trim_working_set() -> None:
    """Return idle pages to the OS after a chunk so peak RSS stays bounded.

    Polars keeps its own allocator arenas alive; garbage collection alone does
    not shrink the Windows working set.  Trimming after each 100k-row chunk
    keeps the OS high-water mark flat across multi-million-row runs.
    """

    if sys.platform == "win32":
        import ctypes
        import ctypes.wintypes as wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.SetProcessWorkingSetSizeEx.argtypes = [
            wintypes.HANDLE,
            ctypes.c_size_t,
            ctypes.c_size_t,
            wintypes.DWORD,
        ]
        kernel32.SetProcessWorkingSetSizeEx.restype = wintypes.BOOL
        kernel32.SetProcessWorkingSetSizeEx(
            kernel32.GetCurrentProcess(),
            ctypes.c_size_t(-1),
            ctypes.c_size_t(-1),
            0,
        )
    elif sys.platform.startswith("linux"):
        import ctypes

        try:
            libc = ctypes.CDLL(None)
            libc.malloc_trim.argtypes = [ctypes.c_size_t]
            libc.malloc_trim.restype = ctypes.c_int
            libc.malloc_trim(0)
        except (AttributeError, OSError):
            pass
    # macOS has no portable equivalent; Polars' chunked scans remain bounded.


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def compute_metrics(
    trades: Sequence[TradeRecord],
    equity_snapshots: Sequence[tuple[int, float]],
    initial_capital: float,
    rows_streamed: int,
    runtime_s: float,
    peak_mb: float,
    skipped_entries: int = 0,
    *,
    blown_account: bool = False,
) -> BacktestReport:
    count = len(trades)
    pnls = np.array([trade.net_pnl for trade in trades], dtype=np.float64)
    gross = np.array([trade.gross_pnl for trade in trades], dtype=np.float64)
    r_values = np.array([trade.r_multiple for trade in trades], dtype=np.float64)
    fees = sum(trade.fees for trade in trades)
    spread_cost = sum(trade.total_spread_cost_usd for trade in trades)
    slippage = sum(trade.slippage for trade in trades)

    wins = int(np.count_nonzero(pnls > 0)) if count else 0
    gross_profit = float(pnls[pnls > 0].sum()) if count else 0.0
    gross_loss = float(-pnls[pnls < 0].sum()) if count else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else math.inf

    final_equity = float(equity_snapshots[-1][1]) if equity_snapshots else initial_capital
    net_pnl = final_equity - initial_capital

    if len(equity_snapshots) >= 2:
        equity_curve = np.array([snapshot[1] for snapshot in equity_snapshots], dtype=np.float64)
        daily_returns = np.diff(equity_curve) / np.maximum(np.abs(equity_curve[:-1]), 1e-12)
        mean_return = float(daily_returns.mean())
        std_return = float(daily_returns.std(ddof=1)) if len(daily_returns) > 1 else 0.0
        downside = math.sqrt(
            float(np.mean(np.minimum(daily_returns, 0.0) ** 2))
        )
        annual = math.sqrt(TRADING_DAYS_PER_YEAR)
        sharpe = mean_return / std_return * annual if std_return > 0 else 0.0
        sortino = mean_return / downside * annual if downside > 0 else 0.0
    else:
        sharpe = sortino = 0.0

    if count:
        trade_curve = np.concatenate(
            (
                np.array([initial_capital], dtype=np.float64),
                initial_capital + np.cumsum(pnls),
            )
        )
        running_peak = np.maximum.accumulate(trade_curve)
        drawdowns = trade_curve - running_peak
        worst_index = int(np.argmin(drawdowns))
        max_dd_dollar = float(-drawdowns[worst_index])
        max_dd_pct = 100.0 * max_dd_dollar / float(running_peak[worst_index])
    else:
        max_dd_dollar = max_dd_pct = 0.0

    reason_counts = {
        "SL": sum(1 for trade in trades if trade.exit_reason == "SL"),
        "TP_3R": sum(1 for trade in trades if trade.exit_reason == "TP_3R"),
        "TP_MEDIAN": sum(1 for trade in trades if trade.exit_reason == "TP_MEDIAN"),
        "TP": sum(1 for trade in trades if trade.exit_reason.startswith("TP")),
        "TP_FIXED": sum(
            1
            for trade in trades
            if trade.exit_reason in {"TP", "TP_FIXED"}
        ),
        "TP_COMPOSITE": sum(
            1 for trade in trades if trade.exit_reason == "TP_COMPOSITE"
        ),
        "LIQUIDATION": sum(
            1 for trade in trades if trade.exit_reason == "LIQUIDATION"
        ),
        "EOD": sum(
            1
            for trade in trades
            if trade.exit_reason in {"EOD", "EOD_FORCE"}
        ),
        "EOD_FORCE": sum(1 for trade in trades if trade.exit_reason == "EOD_FORCE"),
    }
    liquidated = blown_account or reason_counts["LIQUIDATION"] > 0

    if count:
        percentiles = np.percentile(r_values, [25, 50, 75, 90])
        r_mean, r_std, r_min, r_max = (
            float(r_values.mean()),
            float(r_values.std(ddof=1)) if count > 1 else 0.0,
            float(r_values.min()),
            float(r_values.max()),
        )
        r_median, r_p25, r_p75, r_p90 = (float(x) for x in percentiles)
    else:
        r_mean = r_median = r_std = r_min = r_p25 = r_p75 = r_p90 = r_max = 0.0

    buckets = (
        ("<= -1.0R", int(np.count_nonzero(r_values <= -1.0))),
        ("(-1.0R, 0R)", int(np.count_nonzero((r_values > -1.0) & (r_values < 0.0)))),
        ("[0R, 2.5R)", int(np.count_nonzero((r_values >= 0.0) & (r_values < 2.5)))),
        ("[2.5R, 3.5R)", int(np.count_nonzero((r_values >= 2.5) & (r_values < 3.5)))),
        ("[3.5R, 5.0R)", int(np.count_nonzero((r_values >= 3.5) & (r_values < 5.0)))),
        (">= 5.0R", int(np.count_nonzero(r_values >= 5.0))),
    ) if count else tuple((label, 0) for label, _ in (
        ("<= -1.0R", 0), ("(-1.0R, 0R)", 0), ("[0R, 2.5R)", 0),
        ("[2.5R, 3.5R)", 0), ("[3.5R, 5.0R)", 0), (">= 5.0R", 0),
    ))

    return BacktestReport(
        rows_streamed=rows_streamed,
        runtime_s=runtime_s,
        rows_per_second=_safe_div(float(rows_streamed), runtime_s),
        peak_rss_mb=peak_mb,
        initial_equity=initial_capital,
        final_equity=final_equity,
        net_pnl=net_pnl,
        net_pnl_pct=100.0 * net_pnl / initial_capital if initial_capital else 0.0,
        gross_pnl=float(gross.sum()) if count else 0.0,
        total_fees=fees,
        total_slippage=slippage,
        total_trades=count,
        long_trades=sum(1 for trade in trades if trade.side == 1),
        short_trades=sum(1 for trade in trades if trade.side == -1),
        win_rate=100.0 * wins / count if count else 0.0,
        profit_factor=profit_factor,
        expectancy_dollar=float(pnls.mean()) if count else 0.0,
        expectancy_r=float(r_values.mean()) if count else 0.0,
        sharpe=sharpe,
        sortino=sortino,
        max_dd_pct=max_dd_pct,
        max_dd_dollar=max_dd_dollar,
        avg_hold_minutes=float(
            np.mean([trade.hold_minutes for trade in trades], dtype=np.float64)
        ) if count else 0.0,
        sl_pct=100.0 * reason_counts["SL"] / count if count else 0.0,
        tp_3r_pct=100.0 * reason_counts["TP_3R"] / count if count else 0.0,
        tp_median_pct=100.0 * reason_counts["TP_MEDIAN"] / count if count else 0.0,
        eod_pct=100.0 * reason_counts["EOD"] / count if count else 0.0,
        tp_pct=100.0 * reason_counts["TP"] / count if count else 0.0,
        tp_fixed_pct=100.0 * reason_counts["TP_FIXED"] / count if count else 0.0,
        tp_composite_pct=100.0 * reason_counts["TP_COMPOSITE"] / count if count else 0.0,
        liquidation_pct=100.0 * reason_counts["LIQUIDATION"] / count if count else 0.0,
        r_mean=r_mean,
        r_median=r_median,
        r_std=r_std,
        r_min=r_min,
        r_p25=r_p25,
        r_p75=r_p75,
        r_p90=r_p90,
        r_max=r_max,
        r_histogram=buckets,
        skipped_entries=skipped_entries,
        total_fees_usd=fees,
        total_spread_cost=spread_cost,
        blown_account=liquidated,
        status="LIQUIDATED" if liquidated else "SURVIVED",
        max_hold_minutes=max(
            (trade.hold_minutes for trade in trades), default=0
        ),
    )


def _fmt_number(value: float, decimals: int = 2) -> str:
    if math.isinf(value):
        return "inf"
    if math.isnan(value):
        return "n/a"
    return f"{value:,.{decimals}f}"


def format_report(report: BacktestReport) -> str:
    badge = (
        f"PASS (< {RSS_CEILING_MB:.0f} MB)"
        if report.rss_pass
        else f"FAIL (>= {RSS_CEILING_MB:.0f} MB)"
    )
    sections: list[tuple[str, list[tuple[str, str]]]] = [
        (
            "THROUGHPUT & MEMORY AUDIT",
            [
                ("Status", report.status),
                ("Rows streamed", f"{report.rows_streamed:,}"),
                ("Throughput (rows/s)", f"{report.rows_per_second:,.0f}"),
                ("Runtime (s)", _fmt_number(report.runtime_s, 3)),
                ("Peak OS RSS (MB)", _fmt_number(report.peak_rss_mb, 2)),
                ("RSS ceiling status", badge),
                ("Gap-invalidated entries skipped", f"{report.skipped_entries:,}"),
            ],
        ),
        (
            "CAPITAL & FRICTION",
            [
                ("Initial equity", f"${_fmt_number(report.initial_equity)}"),
                ("Final equity", f"${_fmt_number(report.final_equity)}"),
                ("Net PnL", f"${_fmt_number(report.net_pnl)}"),
                ("Net PnL (%)", f"{_fmt_number(report.net_pnl_pct)}%"),
                ("Gross PnL", f"${_fmt_number(report.gross_pnl)}"),
                ("Total taker fees", f"${_fmt_number(report.total_fees)}"),
                ("Total spread cost", f"${_fmt_number(report.total_spread_cost)}"),
                ("Total slippage cost", f"${_fmt_number(report.total_slippage)}"),
            ],
        ),
        (
            "TRADE QUALITY",
            [
                ("Total trades", f"{report.total_trades:,}"),
                ("Long / Short", f"{report.long_trades:,} / {report.short_trades:,}"),
                ("Win rate", f"{_fmt_number(report.win_rate)}%"),
                ("Profit factor", _fmt_number(report.profit_factor)),
                ("Expectancy ($)", f"${_fmt_number(report.expectancy_dollar)}"),
                ("Expectancy (R)", f"{_fmt_number(report.expectancy_r, 3)}R"),
                ("Avg holding time (min)", _fmt_number(report.avg_hold_minutes, 1)),
                ("Max holding time (min)", f"{report.max_hold_minutes:,}"),
            ],
        ),
        (
            "RISK-ADJUSTED PERFORMANCE",
            [
                ("Sharpe (daily, 365d)", _fmt_number(report.sharpe, 3)),
                ("Sortino (daily, 365d)", _fmt_number(report.sortino, 3)),
                ("Trade-curve max DD", f"{_fmt_number(report.max_dd_pct)}%"),
                ("Trade-curve max DD ($)", f"${_fmt_number(report.max_dd_dollar)}"),
            ],
        ),
        (
            "EXIT REASON BREAKDOWN",
            [
                ("Stop loss", f"{_fmt_number(report.sl_pct)}%"),
                ("Take profit 3R", f"{_fmt_number(report.tp_3r_pct)}%"),
                ("Take profit median", f"{_fmt_number(report.tp_median_pct)}%"),
                ("Take profit (all)", f"{_fmt_number(report.tp_pct)}%"),
                ("Take profit fixed", f"{_fmt_number(report.tp_fixed_pct)}%"),
                ("Take profit composite", f"{_fmt_number(report.tp_composite_pct)}%"),
                ("Liquidation", f"{_fmt_number(report.liquidation_pct)}%"),
                ("End-of-data force", f"{_fmt_number(report.eod_pct)}%"),
            ],
        ),
        (
            "R-MULTIPLE DISTRIBUTION",
            [
                ("Mean R", f"{_fmt_number(report.r_mean, 3)}R"),
                ("Median R", f"{_fmt_number(report.r_median, 3)}R"),
                ("Std R", f"{_fmt_number(report.r_std, 3)}R"),
                ("Min R", f"{_fmt_number(report.r_min, 3)}R"),
                ("P25", f"{_fmt_number(report.r_p25, 3)}R"),
                ("P75", f"{_fmt_number(report.r_p75, 3)}R"),
                ("P90", f"{_fmt_number(report.r_p90, 3)}R"),
                ("Max R", f"{_fmt_number(report.r_max, 3)}R"),
            ],
        ),
    ]

    label_width = max(
        len("Metric"),
        *(len(label) for _, rows in sections for label, _ in rows),
    )
    value_width = max(
        len("Value"),
        *(len(value) for _, rows in sections for value, _ in rows),
    )
    inner_width = label_width + value_width + 3
    lines = [
        "+" + "=" * inner_width + "+",
        "|" + "INSTITUTIONAL BACKTEST SUMMARY".center(inner_width) + "|",
        "+" + "=" * inner_width + "+",
    ]

    for title, rows in sections:
        lines.append("+" + "-" * inner_width + "+")
        lines.append(f"| {title:<{inner_width - 2}} |")
        lines.append("+" + "-" * inner_width + "+")
        for label, value in rows:
            lines.append(
                f"| {label:<{label_width}} : {value:>{value_width}} |"
            )
    lines.append("+" + "=" * inner_width + "+")

    largest_bucket = max((count for _, count in report.r_histogram), default=0)
    bar_width = 40
    lines.append("")
    lines.append("R-MULTIPLE HISTOGRAM")
    lines.append("+" + "-" * 68 + "+")
    for label, count in report.r_histogram:
        filled = int(round(bar_width * count / largest_bucket)) if largest_bucket else 0
        bar = "#" * filled + "." * (bar_width - filled)
        lines.append(f"| {label:<14} | {bar} | {count:>8,} |")
    lines.append("+" + "-" * 68 + "+")
    return "\n".join(lines)


# The comparison formatter consumes the same immutable telemetry object as the
# single-mode report; the alias keeps both names available to callers.
PerformanceSummary = BacktestReport


def format_comparison_report(
    mode_a: PerformanceSummary, mode_b: PerformanceSummary
) -> str:
    """Side-by-side 4-column institutional summary (including deltas)."""

    rows: list[tuple[str, str, str, str]] = []

    def add(label: str, a: str, b: str, delta: str = "-") -> None:
        rows.append((label, a, b, delta))

    def add_float(
        label: str,
        a: float,
        b: float,
        decimals: int = 2,
        prefix: str = "",
        suffix: str = "",
    ) -> None:
        difference = b - a
        sign = "+" if difference > 0 else ""
        add(
            label,
            f"{prefix}{_fmt_number(a, decimals)}{suffix}",
            f"{prefix}{_fmt_number(b, decimals)}{suffix}",
            f"{sign}{_fmt_number(difference, decimals)}{suffix}",
        )

    def badge(report: PerformanceSummary) -> str:
        return "PASS" if report.rss_pass else "FAIL"

    add("Status", mode_a.status, mode_b.status)
    add_float("Bars streamed", mode_a.rows_streamed, mode_b.rows_streamed, 0)
    add_float("Runtime (s)", mode_a.runtime_s, mode_b.runtime_s, 3)
    add(
        "Peak OS RSS (MB)",
        f"{_fmt_number(mode_a.peak_rss_mb)} [{badge(mode_a)}]",
        f"{_fmt_number(mode_b.peak_rss_mb)} [{badge(mode_b)}]",
        f"{_fmt_number(mode_b.peak_rss_mb - mode_a.peak_rss_mb)}",
    )
    add("RSS ceiling", f"< {RSS_CEILING_MB:.0f} MB", f"< {RSS_CEILING_MB:.0f} MB")
    add_float("Initial equity", mode_a.initial_equity, mode_b.initial_equity, 2, "$")
    add_float("Final equity", mode_a.final_equity, mode_b.final_equity, 2, "$")
    add_float("Net PnL", mode_a.net_pnl, mode_b.net_pnl, 2, "$")
    add_float("Net PnL (%)", mode_a.net_pnl_pct, mode_b.net_pnl_pct, 2, "", "%")
    add_float("Gross PnL", mode_a.gross_pnl, mode_b.gross_pnl, 2, "$")
    add_float("Total fees paid", mode_a.total_fees_usd, mode_b.total_fees_usd, 2, "$")
    add_float(
        "Total spread cost",
        mode_a.total_spread_cost,
        mode_b.total_spread_cost,
        2,
        "$",
    )
    add(
        "Total trades (L / S)",
        f"{mode_a.total_trades:,} ({mode_a.long_trades:,} / {mode_a.short_trades:,})",
        f"{mode_b.total_trades:,} ({mode_b.long_trades:,} / {mode_b.short_trades:,})",
        f"{mode_b.total_trades - mode_a.total_trades:+,}",
    )
    add_float("Win rate", mode_a.win_rate, mode_b.win_rate, 2, "", "%")
    add_float("Profit factor", mode_a.profit_factor, mode_b.profit_factor, 2)
    add_float(
        "Expectancy ($)", mode_a.expectancy_dollar, mode_b.expectancy_dollar, 4, "$"
    )
    add_float("Expectancy (R)", mode_a.expectancy_r, mode_b.expectancy_r, 3, "", "R")
    add_float("Sharpe (365d)", mode_a.sharpe, mode_b.sharpe, 3)
    add_float("Sortino (365d)", mode_a.sortino, mode_b.sortino, 3)
    add_float("Max drawdown", mode_a.max_dd_pct, mode_b.max_dd_pct, 2, "", "%")
    add_float("Max drawdown ($)", mode_a.max_dd_dollar, mode_b.max_dd_dollar, 2, "$")
    add_float(
        "Avg holding time (min)", mode_a.avg_hold_minutes, mode_b.avg_hold_minutes, 1
    )
    add_float(
        "Max holding time (min)",
        mode_a.max_hold_minutes,
        mode_b.max_hold_minutes,
        0,
    )
    add_float("Exit: TP", mode_a.tp_pct, mode_b.tp_pct, 2, "", "%")
    add_float("Exit: SL", mode_a.sl_pct, mode_b.sl_pct, 2, "", "%")
    add_float(
        "Exit: Liquidation", mode_a.liquidation_pct, mode_b.liquidation_pct, 2, "", "%"
    )
    add_float("Exit: EOD", mode_a.eod_pct, mode_b.eod_pct, 2, "", "%")

    headers = ("Metric", "Mode A (Unbounded)", "Mode B (Guarded -$3 SL)", "Delta")
    widths = [len(header) for header in headers]
    for row in rows:
        widths = [max(width, len(value)) for width, value in zip(widths, row)]

    rule = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    total_width = sum(widths) + 3 * 3 + 2

    def render(values: tuple[str, ...]) -> str:
        return "| " + " | ".join(
            value.ljust(width) for value, width in zip(values, widths)
        ) + " |"

    lines = [
        rule,
        "|" + "INSTITUTIONAL BACKTEST COMPARISON".center(total_width) + "|",
        rule,
        render(headers),
        rule,
    ]
    lines.extend(render(row) for row in rows)
    lines.append(rule)
    return "\n".join(lines)


def format_v2_comparison_report(
    mode_b: PerformanceSummary,
    mode_c: PerformanceSummary,
    mode_d: PerformanceSummary,
) -> str:
    """Three-way institutional table: Baseline Mode B vs Mode C vs Mode D."""

    reports = (mode_b, mode_c, mode_d)
    rows: list[tuple[str, str, str, str]] = []

    def add(label: str, *values: str) -> None:
        rows.append((label, *values))

    def add_number(
        label: str,
        attribute: str,
        decimals: int = 2,
        prefix: str = "",
        suffix: str = "",
    ) -> None:
        add(
            label,
            *(
                f"{prefix}{_fmt_number(float(getattr(report, attribute)), decimals)}"
                f"{suffix}"
                for report in reports
            ),
        )

    add("Status", *(report.status for report in reports))
    add_number("Bars streamed", "rows_streamed", 0)
    add_number("Runtime (s)", "runtime_s", 3)
    add(
        "Peak OS RSS (MB)",
        *(
            f"{_fmt_number(report.peak_rss_mb)} [{badge(report)}]"
            for report in reports
        ),
    )
    ceiling = f"< {RSS_CEILING_MB:.0f} MB"
    add("RSS ceiling", *(ceiling for _ in reports))
    add(
        "Total trades (L / S)",
        *(
            f"{report.total_trades:,} ({report.long_trades:,} / "
            f"{report.short_trades:,})"
            for report in reports
        ),
    )
    add_number("Win rate", "win_rate", 2, suffix="%")
    add_number("Profit factor", "profit_factor", 2)
    add_number("Expectancy ($)", "expectancy_dollar", 4, "$")
    add_number("Expectancy (R)", "expectancy_r", 3, suffix="R")
    add_number("Gross PnL ($)", "gross_pnl", 2, "$")
    add_number("Total fees paid ($)", "total_fees_usd", 2, "$")
    add_number("Total spread cost ($)", "total_spread_cost", 2, "$")
    add(
        "Total friction / trade ($)",
        *(
            f"${_fmt_number((report.total_fees_usd + report.total_spread_cost) / report.total_trades, 4)}"
            if report.total_trades
            else "$0.0000"
            for report in reports
        ),
    )
    add_number("Net PnL ($)", "net_pnl", 2, "$")
    add_number("Net PnL (%)", "net_pnl_pct", 2, suffix="%")
    add_number("Net equity ($)", "final_equity", 2, "$")
    add_number("Max drawdown", "max_dd_pct", 2, suffix="%")
    add_number("Max drawdown ($)", "max_dd_dollar", 2, "$")
    add_number("Sharpe (365d)", "sharpe", 3)
    add_number("Avg holding time (min)", "avg_hold_minutes", 1)
    add_number("Exit: SL", "sl_pct", 2, suffix="%")
    add_number("Exit: TP Fixed", "tp_fixed_pct", 2, suffix="%")
    add_number("Exit: TP Composite", "tp_composite_pct", 2, suffix="%")

    headers = ("Metric", "Baseline Mode B", "Mode C (V2 2R+)", "Mode D (V2 3R)")
    widths = [len(header) for header in headers]
    for row in rows:
        widths = [max(width, len(value)) for width, value in zip(widths, row)]

    rule = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    total_width = sum(widths) + 3 * 3 + 2

    def render(values: tuple[str, ...]) -> str:
        return "| " + " | ".join(
            value.ljust(width) for value, width in zip(values, widths)
        ) + " |"

    lines = [
        rule,
        "|" + "MTF MEDIAN SCALPER V2 - INSTITUTIONAL COMPARISON".center(total_width) + "|",
        rule,
        render(headers),
        rule,
    ]
    lines.extend(render(row) for row in rows)
    lines.append(rule)
    return "\n".join(lines)


def badge(report: PerformanceSummary) -> str:
    """RSS ceiling badge for a completed run."""

    return "PASS" if report.rss_pass else "FAIL"


_CSV_FIELDS = (
    "entry_ts",
    "exit_ts",
    "side",
    "entry_price",
    "exit_price",
    "size",
    "gross_pnl",
    "net_pnl",
    "fees",
    "slippage",
    "r_multiple",
    "exit_reason",
    "hold_minutes",
    "total_spread_cost_usd",
    "total_fees_usd",
    "bars_held",
)


def export_trades_csv(trades: Iterable[TradeRecord], path: str | Path) -> int:
    """Stream closed trades to disk; never materialise a parallel trade table."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(_CSV_FIELDS)
        for trade in trades:
            writer.writerow(
                (
                    trade.entry_ts,
                    trade.exit_ts,
                    trade.side,
                    f"{trade.entry_price:.8f}",
                    f"{trade.exit_price:.8f}",
                    f"{trade.size:.10f}",
                    f"{trade.gross_pnl:.6f}",
                    f"{trade.net_pnl:.6f}",
                    f"{trade.fees:.6f}",
                    f"{trade.slippage:.6f}",
                    f"{trade.r_multiple:.6f}",
                    trade.exit_reason,
                    trade.hold_minutes,
                    f"{trade.total_spread_cost_usd:.6f}",
                    f"{trade.total_fees_usd:.6f}",
                    trade.bars_held,
                )
            )
            written += 1
    return written
