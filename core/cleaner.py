"""Deterministic OHLCV validation, sanitization, sorting and deduplication."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, NamedTuple, Sequence


class OHLCVBar(NamedTuple):
    """Canonical bar: UTC epoch seconds, open, high, low, close, volume."""

    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class CleanStats:
    """Per-run accounting for validator decisions."""

    input_rows: int = 0
    output_rows: int = 0
    dropped_invalid_price: int = 0
    dropped_invalid_geometry: int = 0
    clamped_negative_volume: int = 0
    dropped_duplicates: int = 0

    @property
    def dropped_total(self) -> int:
        return (
            self.dropped_invalid_price
            + self.dropped_invalid_geometry
            + self.dropped_duplicates
        )

    def as_dict(self) -> dict[str, int]:
        return {
            "input_rows": self.input_rows,
            "output_rows": self.output_rows,
            "dropped_invalid_price": self.dropped_invalid_price,
            "dropped_invalid_geometry": self.dropped_invalid_geometry,
            "clamped_negative_volume": self.clamped_negative_volume,
            "dropped_duplicates": self.dropped_duplicates,
        }


class CleanedBars(list[OHLCVBar]):
    """A plain list of canonical bars that also exposes its ``CleanStats``."""

    def __init__(
        self,
        iterable: Iterable[OHLCVBar] = (),
        stats: CleanStats | None = None,
    ) -> None:
        super().__init__(iterable)
        self.stats: CleanStats = stats if stats is not None else CleanStats()


def format_utc_timestamp(ts_seconds: int) -> tuple[str, str]:
    """Format UTC epoch seconds as strict ``(YYYY-MM-DD, HH:MM:SS)`` strings."""

    moment = datetime.fromtimestamp(int(ts_seconds), tz=timezone.utc)
    return moment.strftime("%Y-%m-%d"), moment.strftime("%H:%M:%S")


def _coerce_timestamp(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        as_float = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(as_float) or as_float < 0:
        return None
    as_int = int(as_float)
    if as_float != as_int:
        return None
    return as_int


def _coerce_price(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(value) or value <= 0.0:
        return None
    return value


def _coerce_volume(raw: Any) -> tuple[float, bool]:
    """Return ``(volume, was_clamped)``; invalid volumes become 0.0."""

    if raw is None or isinstance(raw, bool):
        return 0.0, True
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return 0.0, True
    if not math.isfinite(value) or value < 0.0:
        return 0.0, True
    return value, False


def clean_ohlcv(rows: Iterable[Sequence[Any]], stats: CleanStats | None = None) -> CleanedBars:
    """Validate and canonicalize an iterable of six-field OHLCV rows.

    Rules, in order: reject non-finite/non-positive prices and bad timestamps,
    reject impossible OHLC geometry, clamp bad volumes to zero, sort by UTC
    timestamp, then drop duplicate timestamps while keeping the first valid bar
    encountered in the input stream.

    ``stats`` may be supplied to accumulate counters across many chunks. The
    returned :class:`CleanedBars` exposes the same stats object for convenience.
    """

    account = stats if stats is not None else CleanStats()
    candidates: list[tuple[int, int, OHLCVBar]] = []
    for order, row in enumerate(rows):
        account.input_rows += 1
        if row is None or len(row) < 6:
            account.dropped_invalid_geometry += 1
            continue

        timestamp = _coerce_timestamp(row[0])
        if timestamp is None:
            account.dropped_invalid_geometry += 1
            continue

        open_price = _coerce_price(row[1])
        high_price = _coerce_price(row[2])
        low_price = _coerce_price(row[3])
        close_price = _coerce_price(row[4])
        if None in (open_price, high_price, low_price, close_price):
            account.dropped_invalid_price += 1
            continue

        assert open_price is not None
        assert high_price is not None
        assert low_price is not None
        assert close_price is not None

        volume, clamped = _coerce_volume(row[5])
        if clamped:
            account.clamped_negative_volume += 1

        if (
            high_price < max(open_price, close_price)
            or low_price > min(open_price, close_price)
            or high_price < low_price
        ):
            account.dropped_invalid_geometry += 1
            continue

        candidates.append(
            (
                timestamp,
                order,
                OHLCVBar(timestamp, open_price, high_price, low_price, close_price, volume),
            )
        )

    candidates.sort(key=lambda item: (item[0], item[1]))
    cleaned: list[OHLCVBar] = []
    last_timestamp: int | None = None
    for timestamp, _order, bar in candidates:
        if last_timestamp is not None and timestamp == last_timestamp:
            account.dropped_duplicates += 1
            continue
        cleaned.append(bar)
        last_timestamp = timestamp

    account.output_rows += len(cleaned)
    return CleanedBars(cleaned, stats=account)


__all__ = [
    "OHLCVBar",
    "CleanStats",
    "CleanedBars",
    "clean_ohlcv",
    "format_utc_timestamp",
]
