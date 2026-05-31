"""AlphaForge Strategy Abstraction Layer.

This package isolates concrete strategy implementations from the core
trading system.  All external code should import from here rather than
reaching into submodules directly.
"""

from app.strategy.adapter import ExecutionMetrics, StrategyAdapter
from app.strategy.base import BaseStrategy, Signal
from app.strategy.config_schema import (
    StrategyConfig,
    StrategyMetadata,
    StrategyParamSchema,
)
from app.strategy.registry import StrategyNotFoundError, StrategyRegistry
from app.strategy.signal_generator import SignalBatch, SignalGenerator

__all__ = [
    "BaseStrategy",
    "Signal",
    "StrategyAdapter",
    "ExecutionMetrics",
    "StrategyRegistry",
    "StrategyNotFoundError",
    "StrategyConfig",
    "StrategyParamSchema",
    "StrategyMetadata",
    "SignalGenerator",
    "SignalBatch",
]
