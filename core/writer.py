"""Append-only CSV writer and optional crash-safe Parquet sidecar exporter."""

from __future__ import annotations

import csv
import gc
import math
import os
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable, Sequence

from .cleaner import OHLCVBar, format_utc_timestamp
from .state import StateManager

CSV_HEADER = "Date,Time,Open,High,Low,Close,Volume"


def _format_volume(value: float) -> str:
    """Render a volume as fixed-point decimal text with no exponent notation."""

    if value is None or not math.isfinite(float(value)) or float(value) < 0.0:
        return "0"
    try:
        text = format(Decimal(str(value)), "f")
    except (InvalidOperation, ValueError):
        return "0"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _recover_last_timestamp(path: Path) -> int | None:
    """Read the final CSV row using only the last 4 KB of the file.

    Returns ``None`` when the file is empty, header-only, or unparseable.
    """

    size = path.stat().st_size
    if size == 0:
        return None
    with path.open("rb") as handle:
        handle.seek(max(0, size - 4096))
        tail = handle.read().decode("utf-8", errors="replace")

    lines = [line for line in tail.splitlines() if line.strip()]
    if not lines:
        return None
    try:
        fields = next(csv.reader([lines[-1]]))
    except (csv.Error, StopIteration):
        return None
    if len(fields) < 2:
        return None
    try:
        stamp = f"{fields[0].strip()} {fields[1].strip()}"
        moment = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    return int(moment.replace(tzinfo=timezone.utc).timestamp())


class CSVWriter:
    """Streams validated bars into ``./output/{SYMBOL}_M1.csv``.

    The CSV file is the durable source of truth. Each chunk is flushed and
    ``fsync``-ed before its SQLite checkpoint is committed, after which any
    bar at or before the committed watermark is discarded on resume.
    """

    def __init__(
        self,
        output_dir: str | Path,
        state: StateManager,
        price_decimals_by_symbol: dict[str, int],
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.state = state
        self.price_decimals_by_symbol = dict(price_decimals_by_symbol)

    def path_for(self, symbol: str) -> Path:
        return self.output_dir / f"{symbol}_M1.csv"

    def _effective_last_timestamp(self, symbol: str, path: Path) -> int | None:
        last_ts = self.state.get_last_timestamp(symbol)
        if last_ts is not None:
            return last_ts
        if path.exists() and path.stat().st_size > 0:
            recovered = _recover_last_timestamp(path)
            if recovered is not None:
                self.state.update_last_timestamp(symbol, recovered)
                return recovered
        return None

    def write_chunk(
        self,
        symbol: str,
        chunk_id: str,
        bars: Iterable[Sequence[float]],
    ) -> int:
        """Append one chronologically ordered chunk and checkpoint it.

        Returns the number of rows physically appended.
        """

        path = self.path_for(symbol)
        needs_header = not path.exists() or path.stat().st_size == 0
        last_ts = self._effective_last_timestamp(symbol, path)
        decimals = self.price_decimals_by_symbol[symbol]

        incoming = list(bars)
        fresh = [bar for bar in incoming if last_ts is None or int(bar[0]) > last_ts]
        del incoming

        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            if needs_header:
                writer.writerow(CSV_HEADER.split(","))
            for bar in fresh:
                timestamp = int(bar[0])
                date_text, time_text = format_utc_timestamp(timestamp)
                writer.writerow(
                    [
                        date_text,
                        time_text,
                        f"{float(bar[1]):.{decimals}f}",
                        f"{float(bar[2]):.{decimals}f}",
                        f"{float(bar[3]):.{decimals}f}",
                        f"{float(bar[4]):.{decimals}f}",
                        _format_volume(float(bar[5])),
                    ]
                )
            handle.flush()
            os.fsync(handle.fileno())

        new_watermark = max((int(bar[0]) for bar in fresh), default=None)
        self.state.mark_chunk_done(
            symbol,
            chunk_id,
            len(fresh),
            status="DONE",
            last_timestamp=new_watermark,
        )
        return len(fresh)


def export_parquet_sidecar(
    symbol: str,
    output_dir: str | Path = Path("./output"),
) -> Path | None:
    """Stream-convert a completed CSV into an atomically replaced Parquet file.

    Arrow imports are intentionally lazy so default CSV-only runs never pay
    their memory or startup cost. Returns ``None`` when no CSV exists.
    """

    import pyarrow as pa
    import pyarrow.csv as pacsv
    import pyarrow.parquet as pq

    directory = Path(output_dir)
    csv_path = directory / f"{symbol}_M1.csv"
    if not csv_path.exists():
        return None

    final_path = directory / f"{symbol}_M1.parquet"
    tmp_path = directory / f"{symbol}_M1.parquet.tmp"
    if tmp_path.exists():
        tmp_path.unlink()

    column_types: dict[str, str] = {
        "Date": "string",
        "Time": "string",
        "Open": "float64",
        "High": "float64",
        "Low": "float64",
        "Close": "float64",
        "Volume": "float64",
    }
    read_options = pacsv.ReadOptions(block_size=8 * 1024 * 1024)
    convert_options = pacsv.ConvertOptions(column_types=column_types)
    parse_options = pacsv.ParseOptions(newlines_in_values=False)

    writer: pq.ParquetWriter | None = None
    try:
        source = pacsv.open_csv(
            csv_path,
            read_options=read_options,
            parse_options=parse_options,
            convert_options=convert_options,
        )
        writer = pq.ParquetWriter(str(tmp_path), source.schema, compression="snappy")
        batch_count = 0
        for batch in source:
            if batch.num_rows:
                writer.write_batch(batch)
                batch_count += 1
            del batch
            if batch_count % 16 == 0:
                gc.collect()
        writer.close()
        writer = None
        gc.collect()
        os.replace(tmp_path, final_path)
        return final_path
    except Exception:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        if tmp_path.exists():
            tmp_path.unlink()
        raise


__all__ = ["CSV_HEADER", "CSVWriter", "export_parquet_sidecar"]
