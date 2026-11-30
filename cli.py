"""Executable CLI for streaming, checkpointing and auditing M1 OHLCV data."""

from __future__ import annotations

import csv
import gc
import logging
import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import psutil
import typer
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table

from adapters.binance import BinanceAdapter
from adapters.dukascopy import DukascopyAdapter
from config.instruments import InstrumentConfig, resolve_symbols
from core.cleaner import CleanStats, clean_ohlcv
from core.state import StateManager
from core.writer import CSV_HEADER, CSVWriter, export_parquet_sidecar

MB = 1024.0 * 1024.0
WARN_RSS_MB = 1024.0
FAIL_RSS_MB = 1500.0
CSV_FIELDS = CSV_HEADER.split(",")
app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()
_LOGGER: logging.Logger | None = None


def _setup_logging() -> logging.Logger:
    global _LOGGER
    if _LOGGER is not None:
        return _LOGGER
    log_dir = Path("./logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("ohlcv_pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(log_dir / "pipeline.log", encoding="utf-8")
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    logger.addHandler(handler)
    logger.propagate = False
    for noisy in ("httpx", "httpcore", "urllib3", "http.client"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _LOGGER = logger
    return logger


@dataclass
class Telemetry:
    """Mutable renderable snapshot of the live run state."""

    symbol: str = "-"
    source: str = "-"
    chunk_id: str = "-"
    rows_written: int = 0
    input_rows: int = 0
    dropped_rows: int = 0
    rss_mb: float = 0.0
    peak_rss_mb: float = 0.0
    overall_completed: int = 0
    overall_total: int = 0
    chunk_completed: int = 0
    chunk_total: int = 0

    def render(self) -> Panel:
        table = Table(show_header=False, box=None, padding=(0, 1), expand=False)
        table.add_column("Field", style="bold cyan")
        table.add_column("Value")
        table.add_row("Active symbol", self.symbol)
        table.add_row("Data source", self.source)
        table.add_row("Current chunk", self.chunk_id)
        table.add_row(
            "Overall instruments",
            ProgressBar(
                total=max(1, self.overall_total),
                completed=self.overall_completed,
                width=32,
            ),
        )
        table.add_row(
            "Current symbol chunks",
            ProgressBar(
                total=max(1, self.chunk_total),
                completed=self.chunk_completed,
                width=32,
            ),
        )
        table.add_row("Session rows written", f"{self.rows_written:,}")
        table.add_row("Rows in / dropped", f"{self.input_rows:,} / {self.dropped_rows:,}")
        table.add_row("RSS now / peak MB", f"{self.rss_mb:.1f} / {self.peak_rss_mb:.1f}")
        return Panel(table, title="OHLCV Streaming Pipeline", border_style="green")


def _guard_memory(logger: logging.Logger, peak: float) -> tuple[float, float]:
    """Sample RSS, warn at 1 GB, and fail fast beyond 1.5 GB."""

    rss = psutil.Process().memory_info().rss / MB
    peak = max(peak, rss)
    if rss > WARN_RSS_MB:
        logger.warning(
            "event=memory_guard threshold=warn rss_mb=%.1f peak_mb=%.1f action=gc",
            rss,
            peak,
        )
        gc.collect()
        rss = psutil.Process().memory_info().rss / MB
        peak = max(peak, rss)
    if rss > FAIL_RSS_MB:
        raise RuntimeError(
            f"Memory ceiling breached: RSS {rss:.1f} MB exceeds {FAIL_RSS_MB:.1f} MB; "
            "aborting before an OS OOM kill"
        )
    return peak, rss


def _adapter_for(
    instrument: InstrumentConfig,
) -> DukascopyAdapter | BinanceAdapter:
    if instrument.source == "dukascopy":
        return DukascopyAdapter()
    if instrument.source == "binance":
        return BinanceAdapter()
    raise ValueError(f"Unsupported source for {instrument.symbol}: {instrument.source}")


@dataclass
class Audit:
    symbol: str
    present: bool
    header_ok: bool
    rows: int
    first_utc: str
    last_utc: str
    order_errors: int
    duplicate_errors: int
    value_errors: int
    gaps_gt_1m: int
    gaps_gt_60m: int
    max_gap_min: float

    @property
    def has_error(self) -> bool:
        return (
            not self.present
            or not self.header_ok
            or self.order_errors > 0
            or self.duplicate_errors > 0
            or self.value_errors > 0
        )


def _audit_symbol(symbol: str, output_dir: Path) -> Audit:
    path = output_dir / f"{symbol}_M1.csv"
    if not path.exists():
        return Audit(symbol, False, False, 0, "-", "-", 0, 0, 0, 0, 0, 0.0)

    rows = 0
    first_utc = "-"
    last_utc = "-"
    order_errors = 0
    duplicate_errors = 0
    value_errors = 0
    gaps_gt_1m = 0
    gaps_gt_60m = 0
    max_gap_min = 0.0
    previous: int | None = None

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        header_ok = header == CSV_FIELDS
        for row in reader:
            rows += 1
            if len(row) != 7:
                value_errors += 1
                continue
            try:
                stamp = f"{row[0]} {row[1]}"
                parsed = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").replace(
                    tzinfo=timezone.utc
                )
                timestamp = int(parsed.timestamp())
                prices = [float(row[2]), float(row[3]), float(row[4]), float(row[5])]
                volume = float(row[6])
            except (ValueError, OverflowError):
                value_errors += 1
                continue

            o, h, l, c = prices
            if (
                not all(math.isfinite(p) and p > 0.0 for p in prices)
                or not math.isfinite(volume)
                or volume < 0.0
                or h < max(o, c)
                or l > min(o, c)
                or h < l
            ):
                value_errors += 1

            if first_utc == "-":
                first_utc = stamp
            last_utc = stamp

            if previous is not None:
                if timestamp < previous:
                    order_errors += 1
                elif timestamp == previous:
                    duplicate_errors += 1
                else:
                    gap_seconds = timestamp - previous
                    if gap_seconds > 60:
                        gaps_gt_1m += 1
                    if gap_seconds > 3600:
                        gaps_gt_60m += 1
                    max_gap_min = max(max_gap_min, gap_seconds / 60.0)
            previous = timestamp

    return Audit(
        symbol,
        True,
        header_ok,
        rows,
        first_utc,
        last_utc,
        order_errors,
        duplicate_errors,
        value_errors,
        gaps_gt_1m,
        gaps_gt_60m,
        max_gap_min,
    )


def _render_audit(audits: list[Audit]) -> None:
    table = Table(title="CSV Integrity Audit")
    columns = [
        "Symbol",
        "Present",
        "Header",
        "Rows",
        "First UTC",
        "Last UTC",
        "Order Err",
        "Dup Err",
        "OHLCV Err",
        ">1m",
        ">60m",
        "Max Gap (m)",
    ]
    for column in columns:
        table.add_column(column)
    for audit in audits:
        table.add_row(
            audit.symbol,
            "yes" if audit.present else "NO",
            "ok" if audit.header_ok else "BAD",
            f"{audit.rows:,}",
            audit.first_utc,
            audit.last_utc,
            str(audit.order_errors),
            str(audit.duplicate_errors),
            str(audit.value_errors),
            str(audit.gaps_gt_1m),
            str(audit.gaps_gt_60m),
            f"{audit.max_gap_min:.1f}",
        )
    console.print(table)


def _run_backfill(
    instruments: list[InstrumentConfig],
    start_date: date,
    end_date: date,
    output_dir: Path,
    state_db: Path,
    parquet: bool,
) -> tuple[int, float]:
    logger = _setup_logging()
    output_dir.mkdir(parents=True, exist_ok=True)
    state_db.parent.mkdir(parents=True, exist_ok=True)
    telemetry = Telemetry(overall_total=len(instruments))
    peak = 0.0
    session_rows = 0

    with StateManager(state_db) as state, Live(
        telemetry.render(), console=console, refresh_per_second=4
    ) as live:
        writer = CSVWriter(
            output_dir,
            state,
            {instrument.symbol: instrument.price_decimals for instrument in instruments},
        )
        for index, instrument in enumerate(instruments):
            telemetry.symbol = instrument.symbol
            telemetry.source = instrument.source
            telemetry.chunk_id = "-"
            telemetry.input_rows = 0
            telemetry.dropped_rows = 0
            telemetry.chunk_completed = 0

            with _adapter_for(instrument) as adapter:
                telemetry.chunk_total = adapter.estimate_total_chunks(
                    instrument, start_date, end_date
                )
                stats = CleanStats()
                is_done = lambda chunk_id: state.is_chunk_done(instrument.symbol, chunk_id)
                for chunk_number, result in enumerate(
                    adapter.iter_chunks(
                        instrument, start_date, end_date, is_done=is_done
                    ),
                    start=1,
                ):
                    bars = result.bars
                    telemetry.chunk_id = result.chunk_id
                    telemetry.chunk_completed = chunk_number
                    telemetry.input_rows += len(bars)

                    if result.skipped:
                        logger.info(
                            "event=chunk_skip symbol=%s chunk=%s",
                            instrument.symbol,
                            result.chunk_id,
                        )
                    elif result.empty:
                        state.mark_chunk_done(
                            instrument.symbol, result.chunk_id, 0, status="NO_DATA"
                        )
                        logger.info(
                            "event=chunk_no_data symbol=%s chunk=%s",
                            instrument.symbol,
                            result.chunk_id,
                        )
                    else:
                        cleaned = clean_ohlcv(bars, stats=stats)
                        written = writer.write_chunk(
                            instrument.symbol, result.chunk_id, cleaned
                        )
                        telemetry.rows_written += written
                        session_rows += written
                        telemetry.dropped_rows = stats.dropped_total
                        logger.info(
                            "event=chunk_done symbol=%s chunk=%s rows=%d dropped=%d",
                            instrument.symbol,
                            result.chunk_id,
                            written,
                            stats.dropped_total,
                        )
                        del cleaned

                    del bars, result
                    peak, telemetry.rss_mb = _guard_memory(logger, peak)
                    telemetry.peak_rss_mb = peak
                    live.update(telemetry.render())
                    gc.collect()

                if parquet:
                    telemetry.chunk_id = "parquet_sidecar"
                    live.update(telemetry.render())
                    sidecar = export_parquet_sidecar(instrument.symbol, output_dir)
                    logger.info(
                        "event=parquet_export symbol=%s path=%s",
                        instrument.symbol,
                        str(sidecar) if sidecar else "none",
                    )
                    peak, telemetry.rss_mb = _guard_memory(logger, peak)
                    telemetry.peak_rss_mb = peak
                    live.update(telemetry.render())
                    del sidecar
                    gc.collect()

            telemetry.overall_completed = index + 1
            live.update(telemetry.render())
            logger.info(
                "event=symbol_done symbol=%s rows=%s peak_mb=%.1f",
                instrument.symbol,
                f"{session_rows:,}",
                peak,
            )
            gc.collect()

    return session_rows, peak


def run(
    symbols: str | None = typer.Option(
        None, "--symbols", help="Comma-separated symbols; defaults to all 10."
    ),
    start: str = typer.Option("2021-01-01", "--start", help="UTC start date (inclusive)."),
    end: str = typer.Option("2026-11-27", "--end", help="UTC end date (inclusive)."),
    parquet: bool = typer.Option(
        False, "--parquet", help="Export crash-safe Parquet sidecars after each symbol."
    ),
    verify_only: bool = typer.Option(
        False, "--verify-only", help="Audit existing CSVs and exit non-zero on errors."
    ),
    output_dir: Path = typer.Option(Path("./output"), "--output-dir"),
    state_db: Path = typer.Option(Path("./state/pipeline_state.db"), "--state-db"),
) -> None:
    """Download, clean, checkpoint and audit 5 years of M1 OHLCV data."""

    try:
        instruments = resolve_symbols(symbols)
    except ValueError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    try:
        start_date = date.fromisoformat(start)
        end_date = date.fromisoformat(end)
    except ValueError as exc:
        console.print(f"[red]Invalid date:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    if start_date > end_date:
        console.print("[red]--start must be on or before --end[/red]")
        raise typer.Exit(code=2)

    output_dir = Path(output_dir)
    state_db = Path(state_db)
    logger = _setup_logging()
    logger.info(
        "event=run_start symbols=%s start=%s end=%s parquet=%s verify=%s",
        ",".join(item.symbol for item in instruments),
        start_date,
        end_date,
        parquet,
        verify_only,
    )

    if verify_only:
        audits = [_audit_symbol(item.symbol, output_dir) for item in instruments]
        _render_audit(audits)
        failed = [audit.symbol for audit in audits if audit.has_error]
        if failed:
            console.print(f"[red]Integrity errors found for: {', '.join(failed)}[/red]")
            raise typer.Exit(code=1)
        console.print("[green]All audited CSVs passed integrity checks.[/green]")
        return

    try:
        rows, peak = _run_backfill(
            instruments, start_date, end_date, output_dir, state_db, parquet
        )
    except KeyboardInterrupt:
        logger.warning("event=interrupted checkpoint_state=intact")
        console.print("[yellow]Interrupted; SQLite checkpoints remain intact.[/yellow]")
        raise typer.Exit(code=130) from None
    except Exception as exc:
        logger.exception("event=run_failed error=%s", exc)
        console.print(f"[red]Pipeline failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    logger.info("event=run_done rows=%d peak_mb=%.1f", rows, peak)
    console.print(
        Group(
            f"[green]Backfill complete.[/green] Rows written this session: {rows:,}",
            f"Measured peak RSS: {peak:.1f} MB",
        )
    )


app.command()(run)


if __name__ == "__main__":
    app()
