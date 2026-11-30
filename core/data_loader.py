"""Lazy Parquet ingestion with projection pushdown and halo-overlapped chunking.

The module deliberately avoids pandas, pyarrow table loads and numba.  Every read
goes through :func:`polars.scan_parquet`; only one 100k-row window (plus a small
lookback halo) is materialised at a time.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import polars as pl

__all__ = [
    "CANONICAL_COLUMNS",
    "MIN_HALO_BARS",
    "DEFAULT_HALO_BARS",
    "parquet_row_count",
    "build_lazy_frame",
    "clean_frame",
    "iter_halo_chunks",
    "StreamingParquetLoader",
]

CANONICAL_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
)

# 720 (12H median) + 5 (max confirm) + 8 safety bars, rounded up.
MIN_HALO_BARS = 736
DEFAULT_HALO_BARS = 736

_INTEGER_DTYPES = (
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
)


@dataclass(frozen=True)
class _ResolvedSchema:
    timestamp_expr: pl.Expr
    ohlcv_map: dict[str, str]


def _lower_name_map(schema: pl.Schema) -> dict[str, str]:
    return {name.lower(): name for name in schema.names()}


def _epoch_ms_expr(column: str) -> pl.Expr:
    """Normalise epoch integers (s/ms/us/ns) into Int64 milliseconds.

    Thresholds are absolute and value-based, so the same expression is
    bit-identical for every chunk without needing a global sample.
    """

    value = pl.col(column).cast(pl.Int64, strict=False)
    magnitude = value.abs()
    return (
        pl.when(magnitude >= 100_000_000_000_000_000)  # ns
        .then(value // 1_000_000)
        .when(magnitude >= 100_000_000_000_000)  # us
        .then(value // 1_000)
        .when(magnitude >= 100_000_000_000)  # ms
        .then(value)
        .otherwise(value * 1_000)  # s
        .cast(pl.Int64)
    )


def _string_timestamp_expr(column: str) -> pl.Expr:
    raw = pl.col(column).cast(pl.String).str.strip_chars()
    parsed = pl.coalesce(
        raw.str.to_datetime(time_zone="UTC", strict=False),
        raw.str.to_datetime(format="%Y-%m-%dT%H:%M:%S%.f", time_zone="UTC", strict=False),
        raw.str.to_datetime(format="%Y-%m-%d %H:%M:%S%.f", time_zone="UTC", strict=False),
        raw.str.to_datetime(format="%Y-%m-%dT%H:%M:%S", time_zone="UTC", strict=False),
        raw.str.to_datetime(format="%Y-%m-%d %H:%M:%S", time_zone="UTC", strict=False),
    )
    return parsed.cast(pl.Datetime("ms", time_zone="UTC")).cast(pl.Int64)


def _resolve_schema(schema: pl.Schema) -> _ResolvedSchema:
    lowered = _lower_name_map(schema)

    ts_aliases = (
        "timestamp",
        "ts",
        "ts_ms",
        "datetime",
        "date_time",
        "epoch",
        "epoch_ms",
        "epoch_us",
        "epoch_ns",
    )
    ts_name = next((lowered[alias] for alias in ts_aliases if alias in lowered), None)

    if ts_name is not None:
        dtype = schema[ts_name]
        if isinstance(dtype, pl.Datetime):
            timestamp_expr = (
                pl.col(ts_name)
                .cast(pl.Datetime("ms", time_zone="UTC"))
                .cast(pl.Int64)
                .alias("timestamp")
            )
        elif dtype in _INTEGER_DTYPES:
            timestamp_expr = _epoch_ms_expr(ts_name).alias("timestamp")
        elif dtype == pl.String:
            timestamp_expr = _string_timestamp_expr(ts_name).alias("timestamp")
        else:
            raise TypeError(
                f"Unsupported timestamp dtype {dtype!r} for column {ts_name!r}"
            )
    else:
        # Legacy flat-file schema used by the existing pipeline: Date + Time.
        date_name = lowered.get("date")
        time_name = lowered.get("time")
        if date_name is None or time_name is None:
            raise ValueError(
                "Schema must expose a timestamp column or a Date/Time column pair; "
                f"found {schema.names()}"
            )
        # The flat-file schema is fixed-width UTC ``YYYY-MM-DD`` + ``HH:MM:SS``.
        # Integer calendar arithmetic avoids Arrow's heavyweight datetime parse
        # and keeps peak RSS flat across many chunks.
        date_text = pl.col(date_name).cast(pl.String).str.strip_chars()
        time_text = pl.col(time_name).cast(pl.String).str.strip_chars()
        year = date_text.str.slice(0, 4).cast(pl.Int64, strict=False)
        month = date_text.str.slice(5, 2).cast(pl.Int64, strict=False)
        day = date_text.str.slice(8, 2).cast(pl.Int64, strict=False)
        hour = time_text.str.slice(0, 2).cast(pl.Int64, strict=False)
        minute = time_text.str.slice(3, 2).cast(pl.Int64, strict=False)
        second = time_text.str.slice(6, 2).cast(pl.Int64, strict=False)

        shifted_year = year - pl.when(month <= 2).then(1).otherwise(0)
        era = shifted_year // 400
        year_of_era = shifted_year - era * 400
        shifted_month = month + pl.when(month > 2).then(-3).otherwise(9)
        day_of_year = (153 * shifted_month + 2) // 5 + day - 1
        day_of_era = (
            year_of_era * 365
            + year_of_era // 4
            - year_of_era // 100
            + day_of_year
        )
        epoch_days = era * 146_097 + day_of_era - 719_468
        timestamp_expr = (
            epoch_days * 86_400_000
            + hour * 3_600_000
            + minute * 60_000
            + second * 1_000
        ).cast(pl.Int64).alias("timestamp")

    ohlcv_map: dict[str, str] = {}
    for name in ("open", "high", "low", "close", "volume"):
        actual = lowered.get(name)
        if actual is None:
            raise ValueError(f"Required OHLCV column {name!r} is missing: {schema.names()}")
        ohlcv_map[name] = actual

    return _ResolvedSchema(timestamp_expr=timestamp_expr, ohlcv_map=ohlcv_map)


def parquet_row_count(path: str | Path) -> int:
    """Read row count from Parquet metadata without materialising the dataset."""

    lazy = pl.scan_parquet(str(path), low_memory=True, glob=False)
    return int(lazy.select(pl.len()).collect(engine="streaming").item())


def build_lazy_frame(
    path: str | Path, *, with_row_index: bool = True
) -> pl.LazyFrame:
    """Scan the file lazily, projecting/normalising only the required columns."""

    source = pl.scan_parquet(str(path), low_memory=True, glob=False)
    resolved = _resolve_schema(source.collect_schema())
    projections: list[pl.Expr] = [resolved.timestamp_expr]
    projections.extend(
        pl.col(actual).cast(pl.Float64).alias(canonical)
        for canonical, actual in resolved.ohlcv_map.items()
    )
    lazy = source.select(projections)
    if with_row_index:
        lazy = lazy.with_row_index("_rid")
    return lazy


def hygiene_expression() -> pl.Expr:
    return (
        pl.col("open").is_finite()
        & pl.col("high").is_finite()
        & pl.col("low").is_finite()
        & pl.col("close").is_finite()
        & pl.col("volume").is_finite()
        & (pl.col("open") > 0)
        & (pl.col("low") > 0)
        & (pl.col("high") >= pl.col("low"))
    )


def clean_frame(frame: pl.DataFrame) -> pl.DataFrame:
    """Apply Step-1 OHLCV hygiene to an already-materialised small chunk."""

    return frame.filter(hygiene_expression())


def iter_halo_chunks(
    path: str | Path,
    chunk_size: int = 100_000,
    halo_bars: int = DEFAULT_HALO_BARS,
) -> Iterator[tuple[pl.DataFrame, int]]:
    """Yield ``(chunk_df, valid_start_idx)`` with a lookback halo on every chunk.

    Chunk 0 starts at row 0 (its leading rows naturally lack full rolling
    history, exactly as in an unchunked pass).  Every later chunk prepends
    ``halo_bars`` real rows so rolling windows and shift chains reproduce the
    unchunked result bit-for-bit.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    halo = max(int(halo_bars), MIN_HALO_BARS)

    total_rows = parquet_row_count(path)
    # No global row-index node: attaching it after the slice avoids forcing the
    # streaming engine to walk the entire file on every chunk.
    lazy = build_lazy_frame(path, with_row_index=False)

    for start in range(0, total_rows, chunk_size):
        halo_start = 0 if start == 0 else max(0, start - halo)
        window = min(chunk_size, total_rows - start) + (start - halo_start)

        raw = (
            lazy.slice(halo_start, window)
            .with_row_index("_rid", offset=halo_start)
            .collect(engine="streaming")
        )
        chunk = clean_frame(raw)
        valid_start_idx = int(chunk.filter(pl.col("_rid") < start).height)

        yield chunk, valid_start_idx

        del raw, chunk
        gc.collect()


class StreamingParquetLoader:
    """Halo-aware iterator whose lookback is adopted from the strategy itself.

    ``halo_bars=None`` resolves the lookback from ``strategy.required_halo()``
    (or the equivalent ``required_halo`` property/config), so adding a new
    long-window strategy never requires touching the loader or the CLI.
    """

    def __init__(
        self,
        path: str | Path,
        chunk_size: int = 100_000,
        halo_bars: int | None = None,
        *,
        strategy: object | None = None,
    ) -> None:
        self.path = Path(path)
        self.chunk_size = int(chunk_size)
        self.halo_bars = self._resolve_halo(strategy, halo_bars)

    @staticmethod
    def _resolve_halo(strategy: object | None, halo_bars: int | None) -> int:
        if halo_bars is not None:
            return int(halo_bars)
        if strategy is not None:
            halo = getattr(strategy, "required_halo", None)
            if callable(halo):
                return int(halo())
            if isinstance(halo, int):
                return int(halo)
            config = getattr(strategy, "config", None)
            halo = getattr(config, "required_halo", None) if config is not None else None
            if callable(halo):
                return int(halo())
            if isinstance(halo, int):
                return int(halo)
        return DEFAULT_HALO_BARS

    def row_count(self) -> int:
        return parquet_row_count(self.path)

    def __iter__(self) -> Iterator[tuple[pl.DataFrame, int]]:
        return iter_halo_chunks(
            self.path, chunk_size=self.chunk_size, halo_bars=self.halo_bars
        )

