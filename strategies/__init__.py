"""Vectorized strategy modules for the M1 backtesting engine."""

from .median_reversion import MedianReversionStrategy, StrategyConfig
from .mtf_median_scalp import (
    MtfMedianScalpStrategy,
    StrategyConfig as MtfStrategyConfig,
    generate_signals as mtf_generate_signals,
    required_halo as mtf_required_halo,
)

__all__ = [
    "MedianReversionStrategy",
    "StrategyConfig",
    "MtfMedianScalpStrategy",
    "MtfStrategyConfig",
    "mtf_generate_signals",
    "mtf_required_halo",
]
