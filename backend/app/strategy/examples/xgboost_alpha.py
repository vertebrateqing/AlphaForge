"""XGBoost-based Alpha strategy stub.

This strategy loads pre-trained model predictions from the Research Engine
and generates buy/sell signals based on predicted return rankings.

This is a **framework stub** — it defines the interface and orchestration
logic but does not include the full model training pipeline. Model training
is performed by the Research Engine (see ``backend/app/research/``).

A-Share Considerations:
    - Predictions are typically trained on Alpha158 or Alpha360 factor sets.
    - Label horizon should account for T+1 settlement (use t+2 returns).
    - Walk-forward validation is essential to avoid overfitting.
    - LightGBM is recommended as the primary model; XGBoost is used when
      multi-objective optimization (risk + return) is required.

References:
    - Qlib benchmark models: https://github.com/microsoft/qlib/tree/main/examples/benchmarks
    - XGBoost-Based Multi-Factor Stock Selection Model (ACM 2023)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from app.strategy.base import BaseStrategy, Signal
from app.strategy.config_schema import StrategyParamSchema


@dataclass
class XGBoostAlphaStrategy(BaseStrategy):
    """XGBoost Alpha strategy using pre-computed model predictions.

    Parameters:
        model_path: Path to the serialized Qlib model (pickle file).
        predictions_path: Path to pre-computed predictions Parquet file.
        top_k: Number of top-ranked stocks to hold.
        prediction_horizon: Forecast horizon in days (5 for weekly, 20 for monthly).
        rebalance_freq: Minimum bars between rebalances.
        min_prediction_threshold: Minimum predicted return to trigger a buy.

    Example:
        >>> strategy = XGBoostAlphaStrategy(
        ...     model_path="/data/models/exp-001/model.pkl",
        ...     predictions_path="/data/models/exp-001/predictions.parquet",
        ...     top_k=50,
        ...     prediction_horizon=5,
        ... )
    """

    model_path: str = ""
    predictions_path: str = ""
    top_k: int = 50
    prediction_horizon: int = 5
    rebalance_freq: int = 5
    min_prediction_threshold: float = 0.0
    position_pct: float = field(init=False)

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError(f"top_k must be positive, got {self.top_k}")
        if self.prediction_horizon <= 0:
            raise ValueError(
                f"prediction_horizon must be positive, got {self.prediction_horizon}"
            )
        if self.rebalance_freq <= 0:
            raise ValueError(
                f"rebalance_freq must be positive, got {self.rebalance_freq}"
            )

        self.position_pct = 1.0 / self.top_k
        self._predictions: pd.DataFrame = pd.DataFrame()
        self._bars_since_rebalance: int = 0
        self._current_holdings: set[str] = set()
        self._model_loaded: bool = False

    @classmethod
    def get_param_schema(cls) -> list[StrategyParamSchema]:
        return [
            StrategyParamSchema(
                name="model_path",
                param_type="str",
                default="",
                description="Path to the serialized Qlib model (pickle file).",
            ),
            StrategyParamSchema(
                name="predictions_path",
                param_type="str",
                default="",
                description="Path to pre-computed predictions Parquet file.",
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
                name="prediction_horizon",
                param_type="int",
                default=5,
                min=1,
                max=252,
                description="Forecast horizon in days.",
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
                description="Minimum predicted return to trigger a buy.",
            ),
        ]

    @property
    def name(self) -> str:
        return "xgboost_alpha"

    def get_params(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "predictions_path": self.predictions_path,
            "top_k": self.top_k,
            "prediction_horizon": self.prediction_horizon,
            "rebalance_freq": self.rebalance_freq,
            "min_prediction_threshold": self.min_prediction_threshold,
        }

    def on_init(self, context: Any) -> None:
        """Load predictions and initialize state."""
        self._bars_since_rebalance = 0
        self._current_holdings = set()
        self._load_predictions()

    def _load_predictions(self) -> None:
        """Load pre-computed predictions from Parquet file.

        Expected schema:
            - index: (date, instrument) or columns ``date``, ``instrument``
            - ``score``: predicted return or ranking score
        """
        if not self.predictions_path:
            return

        path = Path(self.predictions_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Predictions file not found: {self.predictions_path}. "
                f"Run model training in the Research Engine first."
            )

        self._predictions = pd.read_parquet(self.predictions_path)

        # Normalize column names
        if "instrument" not in self._predictions.columns:
            if "symbol" in self._predictions.columns:
                self._predictions = self._predictions.rename(columns={"symbol": "instrument"})

        self._model_loaded = True

    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        """Generate signal based on pre-computed model predictions.

        Args:
            context: Strategy context with ``current_date`` and
                ``get_universe()`` method.
            bar: Current market bar (symbol-level). The strategy uses
                the prediction lookup table rather than computing on-the-fly.

        Returns:
            Signal if the symbol should be bought or sold, otherwise None.
        """
        self._bars_since_rebalance += 1

        if not self._model_loaded:
            return None

        # Only rebalance at specified frequency
        if self._bars_since_rebalance < self.rebalance_freq:
            return None

        row = self._extract_bar(bar)
        if row is None:
            return None

        symbol = row["symbol"]
        current_date = row["date"]

        # Lookup prediction for this symbol on this date
        prediction = self._lookup_prediction(symbol, current_date)
        if prediction is None:
            return None

        score = prediction["score"]
        rank = prediction["rank"]

        # Decision logic
        should_hold = (
            rank <= self.top_k and score >= self.min_prediction_threshold
        )

        signal: Optional[Signal] = None
        if should_hold and symbol not in self._current_holdings:
            signal = Signal(
                symbol=symbol,
                side="buy",
                weight=self.position_pct,
                reason=(
                    f"XGBoost alpha: predicted score {score:.6f}, "
                    f"rank {rank}/{self.top_k}. Horizon={self.prediction_horizon}d."
                ),
            )
            self._current_holdings.add(symbol)
        elif not should_hold and symbol in self._current_holdings:
            signal = Signal(
                symbol=symbol,
                side="sell",
                weight=self.position_pct,
                reason=(
                    f"XGBoost alpha: predicted score {score:.6f}, "
                    f"rank {rank}. Dropping from top-{self.top_k}."
                ),
            )
            self._current_holdings.discard(symbol)

        self._bars_since_rebalance = 0
        return signal

    def _lookup_prediction(
        self, symbol: str, date: str
    ) -> Optional[dict[str, Any]]:
        """Look up the prediction score and rank for a symbol on a given date.

        Returns a dict with ``score`` and ``rank``, or None if not found.
        """
        if self._predictions.empty:
            return None

        # Try multi-index lookup first
        try:
            if isinstance(self._predictions.index, pd.MultiIndex):
                score = self._predictions.loc[(date, symbol), "score"]
                rank = self._predictions.loc[(date, symbol), "rank"]
                return {"score": float(score), "rank": int(rank)}
        except KeyError:
            pass

        # Fallback to column-based filter
        mask = (
            (self._predictions["date"] == date)
            & (self._predictions["instrument"] == symbol)
        )
        if mask.any():
            row = self._predictions.loc[mask].iloc[0]
            return {
                "score": float(row["score"]),
                "rank": int(row.get("rank", -1)),
            }

        return None

    def get_top_k(self, date: str) -> pd.DataFrame:
        """Return the top-k predicted stocks for a given date.

        This is the primary interface for portfolio-level rebalancing.

        Args:
            date: Date string (YYYY-MM-DD).

        Returns:
            DataFrame with columns ``instrument``, ``score``, ``rank``
            for the top-k stocks on that date.
        """
        if self._predictions.empty:
            return pd.DataFrame(columns=["instrument", "score", "rank"])

        day_preds = self._predictions[
            self._predictions["date"] == date
        ].copy()

        if day_preds.empty and isinstance(self._predictions.index, pd.MultiIndex):
            try:
                day_preds = self._predictions.loc[date].reset_index()
            except KeyError:
                day_preds = pd.DataFrame()

        if day_preds.empty:
            return pd.DataFrame(columns=["instrument", "score", "rank"])

        day_preds = day_preds.sort_values("score", ascending=False)
        day_preds["rank"] = range(1, len(day_preds) + 1)
        return day_preds.head(self.top_k)[["instrument", "score", "rank"]]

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
