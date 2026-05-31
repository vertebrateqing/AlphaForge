"""AlphaForge built-in example strategies.

This package contains reference implementations of trading strategies
that demonstrate the BaseStrategy interface. They serve as both
educational examples and baselines for backtesting.

Strategies:
    - DualMovingAverageStrategy: Classic fast/slow MA crossover.
    - MultiFactorRankStrategy: Composite multi-factor ranking.
    - XGBoostAlphaStrategy: ML-based alpha using XGBoost predictions.
    - LightGBMAlphaStrategy: ML-based alpha using LightGBM predictions (A-share best performer).
    - LSTMAlphaStrategy: Deep-learning alpha using LSTM sequence prediction.
    - TransformerAlphaStrategy: Deep-learning alpha using Transformer attention.
    - EnsembleAlphaStrategy: Ensemble composition of multiple sub-strategies.
"""

# Lazy imports to avoid loading heavy dependencies (numpy/pandas/xgboost/torch)
# when the package is merely inspected by pkgutil.
__all__ = [
    "DualMovingAverageStrategy",
    "MultiFactorRankStrategy",
    "XGBoostAlphaStrategy",
    "LightGBMAlphaStrategy",
    "LSTMAlphaStrategy",
    "TransformerAlphaStrategy",
    "EnsembleAlphaStrategy",
]
