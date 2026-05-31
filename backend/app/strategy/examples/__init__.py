"""AlphaForge built-in example strategies.

This package contains reference implementations of trading strategies
that demonstrate the BaseStrategy interface. They serve as both
educational examples and baselines for backtesting.

Strategies:
    - DualMovingAverageStrategy: Classic fast/slow MA crossover.
    - XGBoostAlphaStrategy: ML-based alpha using Qlib predictions.
    - MultiFactorRankStrategy: Composite multi-factor ranking.
"""

from .dual_ma import DualMovingAverageStrategy
from .multi_factor_rank import MultiFactorRankStrategy
from .xgboost_alpha import XGBoostAlphaStrategy

__all__ = [
    "DualMovingAverageStrategy",
    "MultiFactorRankStrategy",
    "XGBoostAlphaStrategy",
]
