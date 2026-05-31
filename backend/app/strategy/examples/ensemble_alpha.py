"""Ensemble Alpha strategy.

This strategy combines predictions from multiple sub-strategies (each
implementing :class:`BaseStrategy`) into a unified trading signal.  It
demonstrates how AlphaForge's strategy composition layer can aggregate
diverse alpha sources — rule-based, ML-based, and deep-learning-based —
into a single portfolio-level decision.

Aggregation Modes:
    - ``average``: Simple mean of sub-strategy prediction scores.
    - ``weighted``: Weighted average using ``sub_strategy_weights``.
    - ``vote``: Majority vote (buy if majority of sub-strategies say buy).

A-Share Considerations:
    - Ensemble methods can reduce idiosyncratic risk from any single
      model, which is valuable in A-shares where regime shifts are common.
    - T+1 settlement applies to the final ensemble signal (handled by
      the backtest engine).
    - Sub-strategies should be trained on non-overlapping feature sets
      or time periods to maximize diversification benefit.

References:
    - AttCLX: ARIMA + Attention-CNN + LSTM + XGBoost ensemble
    - LSTM-XGBoost hybrid architectures for A-share prediction
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from app.strategy.base import BaseStrategy, Signal
from app.strategy.config_schema import StrategyParamSchema
from app.strategy.registry import StrategyRegistry

logger = logging.getLogger(__name__)


@dataclass
class EnsembleAlphaStrategy(BaseStrategy):
    """Ensemble strategy that aggregates signals from multiple sub-strategies.

    Parameters:
        sub_strategy_names: List of registered strategy IDs to ensemble.
        sub_strategy_params: Optional dict mapping strategy_id to parameter dict.
        sub_strategy_weights: Optional dict mapping strategy_id to weight.
            If omitted, equal weights are used.
        aggregation_mode: How to combine predictions — "average", "weighted",
            or "vote".
        top_k: Number of top-ranked stocks to hold after ensemble scoring.
        rebalance_freq: Minimum bars between rebalances.
        min_prediction_threshold: Minimum ensemble score to trigger a buy.

    Example:
        >>> strategy = EnsembleAlphaStrategy(
        ...     sub_strategy_names=["lightgbm_alpha", "lstm_alpha", "dual_ma"],
        ...     sub_strategy_weights={"lightgbm_alpha": 0.5, "lstm_alpha": 0.3, "dual_ma": 0.2},
        ...     aggregation_mode="weighted",
        ...     top_k=50,
        ... )
    """

    sub_strategy_names: list[str] = field(default_factory=list)
    sub_strategy_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    sub_strategy_weights: dict[str, float] = field(default_factory=dict)
    aggregation_mode: str = "average"
    top_k: int = 50
    rebalance_freq: int = 5
    min_prediction_threshold: float = 0.0
    position_pct: float = field(init=False)

    def __post_init__(self) -> None:
        if not self.sub_strategy_names:
            raise ValueError("sub_strategy_names must not be empty.")
        if self.top_k <= 0:
            raise ValueError(f"top_k must be positive, got {self.top_k}")
        if self.rebalance_freq <= 0:
            raise ValueError(
                f"rebalance_freq must be positive, got {self.rebalance_freq}"
            )
        if self.aggregation_mode not in ("average", "weighted", "vote"):
            raise ValueError(
                f"aggregation_mode must be 'average', 'weighted', or 'vote', "
                f"got {self.aggregation_mode}"
            )

        # Default equal weights if not provided in weighted mode
        if self.aggregation_mode == "weighted" and not self.sub_strategy_weights:
            n = len(self.sub_strategy_names)
            self.sub_strategy_weights = {name: 1.0 / n for name in self.sub_strategy_names}

        # Validate weights sum to ~1.0 in weighted mode
        if self.aggregation_mode == "weighted":
            total = sum(
                self.sub_strategy_weights.get(name, 0.0)
                for name in self.sub_strategy_names
            )
            if not np.isclose(total, 1.0):
                raise ValueError(
                    f"sub_strategy_weights must sum to 1.0, got {total}"
                )

        self.position_pct = 1.0 / self.top_k
        self._bars_since_rebalance: int = 0
        self._current_holdings: set[str] = set()
        self._sub_strategies: dict[str, BaseStrategy] = {}
        self._registry = StrategyRegistry()

    @classmethod
    def get_param_schema(cls) -> list[StrategyParamSchema]:
        return [
            StrategyParamSchema(
                name="sub_strategy_names",
                param_type="str",
                default="",
                description="Comma-separated list of registered strategy IDs to ensemble.",
            ),
            StrategyParamSchema(
                name="aggregation_mode",
                param_type="choice",
                default="average",
                choices=["average", "weighted", "vote"],
                description="How to combine sub-strategy predictions.",
            ),
            StrategyParamSchema(
                name="top_k",
                param_type="int",
                default=50,
                min=1,
                max=1000,
                description="Number of top-ranked stocks to hold.",
            ),
            StrategyParamSchema(
                name="rebalance_freq",
                param_type="int",
                default=5,
                min=1,
                max=252,
                description="Minimum bars between rebalances.",
            ),
            StrategyParamSchema(
                name="min_prediction_threshold",
                param_type="float",
                default=0.0,
                description="Minimum ensemble score to trigger a buy.",
            ),
        ]

    @property
    def name(self) -> str:
        return "ensemble_alpha"

    def get_params(self) -> dict[str, Any]:
        return {
            "sub_strategy_names": self.sub_strategy_names,
            "sub_strategy_params": self.sub_strategy_params,
            "sub_strategy_weights": self.sub_strategy_weights,
            "aggregation_mode": self.aggregation_mode,
            "top_k": self.top_k,
            "rebalance_freq": self.rebalance_freq,
            "min_prediction_threshold": self.min_prediction_threshold,
        }

    def set_params(self, params: dict[str, Any]) -> None:
        """Override set_params to handle list-of-strings serialization.

        The frontend may pass ``sub_strategy_names`` as a comma-separated
        string; we split it into a list here.
        """
        if "sub_strategy_names" in params:
            val = params["sub_strategy_names"]
            if isinstance(val, str):
                params = {**params, "sub_strategy_names": [v.strip() for v in val.split(",") if v.strip()]}
        super().set_params(params)

    def on_init(self, context: Any) -> None:
        """Instantiate all sub-strategies from the registry."""
        self._bars_since_rebalance = 0
        self._current_holdings = set()
        self._sub_strategies = {}

        for strategy_id in self.sub_strategy_names:
            try:
                params = self.sub_strategy_params.get(strategy_id, {})
                instance = self._registry.instantiate(strategy_id, params)
                self._sub_strategies[strategy_id] = instance
                instance.on_init(context)
                logger.info("Ensemble loaded sub-strategy '%s'", strategy_id)
            except Exception as exc:
                logger.warning(
                    "Failed to load sub-strategy '%s': %s", strategy_id, exc
                )

    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        """Aggregate sub-strategy signals and emit an ensemble signal.

        Args:
            context: Strategy context.
            bar: Current market bar (symbol-level).

        Returns:
            Unified Signal if the ensemble decides to buy or sell,
            otherwise None.
        """
        self._bars_since_rebalance += 1

        row = self._extract_bar(bar)
        if row is None:
            return None

        symbol = row["symbol"]

        if self._bars_since_rebalance < self.rebalance_freq:
            return None

        # Collect sub-strategy predictions
        scores: list[float] = []
        votes_buy = 0
        votes_sell = 0

        for strategy_id, strategy in self._sub_strategies.items():
            try:
                signal = strategy.on_bar(context, bar)
            except Exception as exc:
                logger.debug(
                    "Sub-strategy '%s' raised %s on %s: %s",
                    strategy_id,
                    type(exc).__name__,
                    symbol,
                    exc,
                )
                continue

            if signal is None:
                continue

            weight = self.sub_strategy_weights.get(strategy_id, 1.0)

            if signal.side == "buy":
                votes_buy += 1
                # Treat buy as positive score, sell as negative
                scores.append(weight * signal.weight)
            elif signal.side == "sell":
                votes_sell += 1
                scores.append(-weight * signal.weight)

        if not scores:
            return None

        # Aggregate
        if self.aggregation_mode == "vote":
            ensemble_score = float(votes_buy - votes_sell)
        elif self.aggregation_mode == "weighted":
            ensemble_score = float(np.sum(scores))
        else:  # average
            ensemble_score = float(np.mean(scores))

        should_hold = (
            ensemble_score >= self.min_prediction_threshold
        )

        signal: Optional[Signal] = None
        if should_hold and symbol not in self._current_holdings:
            signal = Signal(
                symbol=symbol,
                side="buy",
                weight=self.position_pct,
                reason=(
                    f"Ensemble alpha ({self.aggregation_mode}): "
                    f"score={ensemble_score:.6f}, "
                    f"sub-strategies={list(self._sub_strategies.keys())}"
                ),
            )
            self._current_holdings.add(symbol)
        elif not should_hold and symbol in self._current_holdings:
            signal = Signal(
                symbol=symbol,
                side="sell",
                weight=self.position_pct,
                reason=(
                    f"Ensemble alpha ({self.aggregation_mode}): "
                    f"score={ensemble_score:.6f}. Dropping from portfolio."
                ),
            )
            self._current_holdings.discard(symbol)

        self._bars_since_rebalance = 0
        return signal

    def _extract_bar(self, bar: Any) -> Optional[dict[str, Any]]:
        """Normalize bar input to a plain dictionary."""
        if isinstance(bar, dict):
            return {
                "symbol": bar.get("symbol", bar.get("order_book_id")),
                "date": str(bar.get("date", bar.get("datetime"))),
                "close": float(bar["close"]),
            }
        if isinstance(bar, pd.Series):
            return {
                "symbol": bar.get("symbol", bar.get("order_book_id")),
                "date": str(bar.get("date", bar.name)),
                "close": float(bar["close"]),
            }
        symbol = getattr(bar, "symbol", getattr(bar, "order_book_id", None))
        date = getattr(bar, "date", getattr(bar, "datetime", None))
        close = getattr(bar, "close", None)
        if symbol is None or close is None:
            return None
        return {
            "symbol": str(symbol),
            "date": str(date) if date is not None else None,
            "close": float(close),
        }
