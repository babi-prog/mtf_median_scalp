"""Immutable instrument registry for the OHLCV streaming pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class InstrumentConfig:
    """Static, immutable definition of one tradable instrument.

    ``divisor`` is the raw-price scaling factor applied by the source adapter.
    ``price_decimals`` is the exact fixed-point precision used in CSV output.
    ``earliest_date`` is the first UTC date for which the source has data.
    """

    symbol: str
    category: str
    source: str
    source_ticker: str
    divisor: float
    price_decimals: int
    earliest_date: str


INSTRUMENTS: dict[str, InstrumentConfig] = {
    "EURUSD": InstrumentConfig(
        symbol="EURUSD",
        category="forex",
        source="dukascopy",
        source_ticker="EURUSD",
        divisor=1e5,
        price_decimals=5,
        earliest_date="2003-05-05",
    ),
    "GBPUSD": InstrumentConfig(
        symbol="GBPUSD",
        category="forex",
        source="dukascopy",
        source_ticker="GBPUSD",
        divisor=1e5,
        price_decimals=5,
        earliest_date="2003-05-05",
    ),
    "USDJPY": InstrumentConfig(
        symbol="USDJPY",
        category="forex",
        source="dukascopy",
        source_ticker="USDJPY",
        divisor=1e3,
        price_decimals=3,
        earliest_date="2003-05-05",
    ),
    "US100": InstrumentConfig(
        symbol="US100",
        category="indices",
        source="dukascopy",
        source_ticker="USATECHIDXUSD",
        divisor=1e3,
        price_decimals=3,
        earliest_date="2011-09-19",
    ),
    "US500": InstrumentConfig(
        symbol="US500",
        category="indices",
        source="dukascopy",
        source_ticker="USA500IDXUSD",
        divisor=1e3,
        price_decimals=3,
        earliest_date="2011-09-19",
    ),
    "XAUUSD": InstrumentConfig(
        symbol="XAUUSD",
        category="commodities",
        source="dukascopy",
        source_ticker="XAUUSD",
        divisor=1e3,
        price_decimals=3,
        earliest_date="2003-05-05",
    ),
    "USOIL": InstrumentConfig(
        symbol="USOIL",
        category="commodities",
        source="dukascopy",
        source_ticker="LIGHTCMDUSD",
        divisor=1e3,
        price_decimals=3,
        earliest_date="2012-03-01",
    ),
    "BTCUSDT": InstrumentConfig(
        symbol="BTCUSDT",
        category="crypto",
        source="binance",
        source_ticker="BTCUSDT",
        divisor=1.0,
        price_decimals=2,
        earliest_date="2017-08-17",
    ),
    "ETHUSDT": InstrumentConfig(
        symbol="ETHUSDT",
        category="crypto",
        source="binance",
        source_ticker="ETHUSDT",
        divisor=1.0,
        price_decimals=2,
        earliest_date="2017-08-17",
    ),
    "SOLUSDT": InstrumentConfig(
        symbol="SOLUSDT",
        category="crypto",
        source="binance",
        source_ticker="SOLUSDT",
        divisor=1.0,
        price_decimals=4,
        earliest_date="2020-08-11",
    ),
}


def resolve_symbols(symbols_csv: str | None) -> list[InstrumentConfig]:
    """Resolve a comma-separated ticker list into immutable instrument configs.

    A blank or omitted selector means every registered instrument, in registry
    order. Unknown or empty tickers raise ``ValueError`` with actionable text.
    Duplicate tickers are collapsed while preserving the caller's order.
    """

    if symbols_csv is None or not symbols_csv.strip():
        return list(INSTRUMENTS.values())

    requested: list[str] = []
    for token in symbols_csv.split(","):
        ticker = token.strip().upper()
        if not ticker:
            raise ValueError("Empty ticker in --symbols list; expected comma-separated symbols")
        requested.append(ticker)

    unknown = [ticker for ticker in requested if ticker not in INSTRUMENTS]
    if unknown:
        raise ValueError(
            f"Unknown symbol(s): {', '.join(unknown)}. "
            f"Valid symbols: {', '.join(INSTRUMENTS)}"
        )

    seen: set[str] = set()
    resolved: list[InstrumentConfig] = []
    for ticker in requested:
        if ticker not in seen:
            seen.add(ticker)
            resolved.append(INSTRUMENTS[ticker])
    return resolved


__all__ = ["InstrumentConfig", "INSTRUMENTS", "resolve_symbols"]
