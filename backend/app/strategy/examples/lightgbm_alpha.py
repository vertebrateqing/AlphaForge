"""LightGBM-based Alpha strategy.

This strategy loads a pre-trained LightGBM model and generates buy/sell
signals based on predicted next-day return direction.  LightGBM has been
shown to achieve the best risk-adjusted returns (Sharpe ~1.77) on A-share
market microstructure features among gradient-boosting frameworks.

A-Share Considerations:
    - Label horizon should account for T+1 settlement (use t+2 returns).
    - Walk-forward validation is essential to avoid overfitting.
    - Market microstructure features (liquidity, volatility, turnover)
      dominate over fundamental factors in A-shares.
    - Limit up/down may prevent execution at desired price.

References:
    - Application of LightGBM in the Chinese stock market (ACM 2025)
    - Regime-Aware LightGBM for Stock Market Forecasting (MDPI 2025)
    - Qlib benchmark models: https://github.com/microsoft/qlib/tree/main/examples/benchmarks
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from app.strategy.base import BaseStrategy, Signal
from app.strategy.config_schema import StrategyParamSchema

logger = logging.getLogger(__name__)


@dataclass
class LightGBMAlphaStrategy(BaseStrategy):
    """LightGBM Alpha strategy using pre-computed or on-the-fly predictions.

    Parameters:
        model_path: Path to the serialized LightGBM model (pickle file).
        predictions_path: Path to pre-computed predictions Parquet file.
        top_k: Number of top-ranked stocks to hold.
        prediction_horizon: Forecast horizon in days (5 for weekly, 20 for monthly).
        rebalance_freq: Minimum bars between rebalances.
        min_prediction_threshold: Minimum predicted return to trigger a buy.
        feature_horizon: Lookback window for technical feature computation.

    Example:
        >>> strategy = LightGBMAlphaStrategy(
        ...     model_path="/data/models/lgbm_exp001/model.pkl",
        ...     predictions_path="/data/models/lgbm_exp001/predictions.parquet",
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
    feature_horizon: int = 20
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
        if self.feature_horizon <= 0:
            raise ValueError(
                f"feature_horizon must be positive, got {self.feature_horizon}"
            )

        self.position_pct = 1.0 / self.top_k
        self._predictions: pd.DataFrame = pd.DataFrame()
        self._bars_since_rebalance: int = 0
        self._current_holdings: set[str] = set()
        self._model_loaded: bool = False
        self._model: Any = None
        self._history: pd.DataFrame = pd.DataFrame()

    @classmethod
    def get_param_schema(cls) -> list[StrategyParamSchema]:
        return [
            StrategyParamSchema(
                name="model_path",
                param_type="str",
                default="",
                description="Path to the serialized LightGBM model (pickle file).",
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
            StrategyParamSchema(
                name="feature_horizon",
                param_type="int",
                default=20,
                min=5,
                max=252,
                description="Lookback window for technical feature computation.",
            ),
        ]

    @property
    def name(self) -> str:
        return "lightgbm_alpha"

    def get_params(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "predictions_path": self.predictions_path,
            "top_k": self.top_k,
            "prediction_horizon": self.prediction_horizon,
            "rebalance_freq": self.rebalance_freq,
            "min_prediction_threshold": self.min_prediction_threshold,
            "feature_horizon": self.feature_horizon,
        }

    def on_init(self, context: Any) -> None:
        """Load model and predictions, initialize state."""
        self._bars_since_rebalance = 0
        self._current_holdings = set()
        self._history = pd.DataFrame()
        self._load_model()
        self._load_predictions()

    def _load_model(self) -> None:
        """Load a pre-trained LightGBM model from disk."""
        if not self.model_path:
            return
        path = Path(self.model_path)
        if not path.exists():
            logger.warning("LightGBM model file not found: %s", self.model_path)
            return
        try:
            with open(path, "rb") as f:
                self._model = pickle.load(f)
            self._model_loaded = True
            logger.info("Loaded LightGBM model from %s", self.model_path)
        except Exception as exc:
            logger.error("Failed to load LightGBM model: %s", exc)
            self._model_loaded = False

    def _load_predictions(self) -> None:
        """Load pre-computed predictions from Parquet file."""
        if not self.predictions_path:
            return
        path = Path(self.predictions_path)
        if not path.exists():
            logger.warning("Predictions file not found: %s", self.predictions_path)
            return
        try:
            self._predictions = pd.read_parquet(path)
            if "instrument" not in self._predictions.columns:
                if "symbol" in self._predictions.columns:
                    self._predictions = self._predictions.rename(
                        columns={"symbol": "instrument"}
                    )
            logger.info("Loaded predictions from %s", self.predictions_path)
        except Exception as exc:
            logger.error("Failed to load predictions: %s", exc)

    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        """Generate signal based on LightGBM prediction.

        The strategy first attempts to use pre-computed predictions.  If
        unavailable and a model is loaded, it computes features on-the-fly
        from accumulated OHLCV history and runs inference.

        Args:
            context: Strategy context with ``current_date`` and
                ``get_universe()`` method.
            bar: Current market bar (symbol-level).

        Returns:
            Signal if the symbol should be bought or sold, otherwise None.
        """
        self._bars_since_rebalance += 1

        row = self._extract_bar(bar)
        if row is None:
            return None

        symbol = row["symbol"]
        current_date = row["date"]

        # Accumulate history for on-the-fly inference
        self._history = pd.concat(
            [self._history, pd.DataFrame([row])],
            ignore_index=True,
        )

        # Only rebalance at specified frequency
        if self._bars_since_rebalance < self.rebalance_freq:
            return None

        # Try pre-computed predictions first
        prediction = self._lookup_prediction(symbol, current_date)
        if prediction is None and self._model_loaded and self._model is not None:
            prediction = self._predict_on_the_fly(symbol)

        if prediction is None:
            return None

        score = prediction["score"]
        rank = prediction.get("rank", -1)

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
                    f"LightGBM alpha: predicted score {score:.6f}, "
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
                    f"LightGBM alpha: predicted score {score:.6f}, "
                    f"rank {rank}. Dropping from top-{self.top_k}."
                ),
            )
            self._current_holdings.discard(symbol)

        self._bars_since_rebalance = 0
        return signal

    def _lookup_prediction(
        self, symbol: str, date: str
    ) -> Optional[dict[str, Any]]:
        """Look up pre-computed prediction score and rank for a symbol/date."""
        if self._predictions.empty:
            return None
        try:
            if isinstance(self._predictions.index, pd.MultiIndex):
                score = self._predictions.loc[(date, symbol), "score"]
                rank = self._predictions.loc[(date, symbol), "rank"]
                return {"score": float(score), "rank": int(rank)}
        except KeyError:
            pass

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

    def _predict_on_the_fly(self, symbol: str) -> Optional[dict[str, Any]]:
        """Compute technical features and run LightGBM inference.

        Features engineered:
            - Returns over multiple horizons (1, 5, 10, 20 days)
            - Volume ratio vs rolling average
            - RSI (14-day)
            - MACD signal line
            - Bollinger Band position
            - ATR (Average True Range)
            - Volatility (20-day std of returns)
        """
        if len(self._history) < self.feature_horizon:
            return None

        df = self._history.copy()
        df["return_1d"] = df["close"].pct_change()
        features: dict[str, float] = {}

        closes = df["close"].values
        volumes = df["volume"].values if "volume" in df.columns else np.ones(len(df))

        # Price momentum features
        for horizon in [1, 5, 10, 20]:
            if len(closes) > horizon:
                features[f"return_{horizon}d"] = float(
                    (closes[-1] / closes[-horizon - 1]) - 1.0
                )
            else:
                features[f"return_{horizon}d"] = 0.0

        # Volume anomaly
        if len(volumes) >= 20:
            vol_ma20 = float(np.mean(volumes[-20:]))
            features["volume_ratio"] = (
                float(volumes[-1] / vol_ma20) if vol_ma20 > 0 else 1.0
            )
        else:
            features["volume_ratio"] = 1.0

        # RSI
        features["rsi_14"] = self._compute_rsi(closes, period=14)

        # MACD
        features["macd_signal"] = self._compute_macd_signal(closes)

        # Bollinger band position
        features["bb_position"] = self._compute_bb_position(closes, period=20)

        # ATR
        if all(c in df.columns for c in ["high", "low", "close"]):
            features["atr_14"] = self._compute_atr(
                df["high"].values, df["low"].values, df["close"].values, period=14
            )
        else:
            features["atr_14"] = 0.0

        # Volatility
        if len(closes) >= 20:
            returns = np.diff(closes) / closes[:-1]
            features["volatility_20d"] = float(np.std(returns[-20:]))
        else:
            features["volatility_20d"] = 0.0

        # Turnover proxy (if available)
        if "turnover" in df.columns:
            features["turnover_20d"] = float(np.mean(df["turnover"].values[-20:]))
        else:
            features["turnover_20d"] = 0.0

        try:
            X = pd.DataFrame([features])
            score = float(self._model.predict(X)[0])
            return {"score": score, "rank": -1}
        except Exception as exc:
            logger.debug("On-the-fly prediction failed for %s: %s", symbol, exc)
            return None

    @staticmethod
    def _compute_rsi(closes: np.ndarray, period: int = 14) -> float:
        """Compute RSI for the latest point."""
        if len(closes) < period + 1:
            return 50.0
        deltas = np.diff(closes)
        gains = np.where(deltas > 0, deltas, 0.0)
        losses = np.where(deltas < 0, -deltas, 0.0)
        avg_gain = float(np.mean(gains[-period:]))
        avg_loss = float(np.mean(losses[-period:]))
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    @staticmethod
    def _compute_macd_signal(
        closes: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9
    ) -> float:
        """Compute MACD signal line value for the latest point."""
        if len(closes) < slow + signal:
            return 0.0
        ema_fast = pd.Series(closes).ewm(span=fast, adjust=False).mean().values
        ema_slow = pd.Series(closes).ewm(span=slow, adjust=False).mean().values
        macd = ema_fast - ema_slow
        signal_line = pd.Series(macd).ewm(span=signal, adjust=False).mean().values
        return float(signal_line[-1])

    @staticmethod
    def _compute_bb_position(closes: np.ndarray, period: int = 20) -> float:
        """Compute position within Bollinger Bands (-1 to +1 scale)."""
        if len(closes) < period:
            return 0.0
        window = closes[-period:]
        mean = float(np.mean(window))
        std = float(np.std(window))
        if std == 0:
            return 0.0
        return float((closes[-1] - mean) / (2 * std))

    @staticmethod
    def _compute_atr(
        highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14
    ) -> float:
        """Compute Average True Range for the latest point."""
        if len(highs) < period + 1:
            return 0.0
        tr1 = highs[1:] - lows[1:]
        tr2 = np.abs(highs[1:] - closes[:-1])
        tr3 = np.abs(lows[1:] - closes[:-1])
        tr = np.maximum(np.maximum(tr1, tr2), tr3)
        return float(np.mean(tr[-period:]))

    def _extract_bar(self, bar: Any) -> Optional[dict[str, Any]]:
        """Normalize bar input to a plain dictionary."""
        if isinstance(bar, dict):
            return {
                "symbol": bar.get("symbol", bar.get("order_book_id")),
                "date": str(bar.get("date", bar.get("datetime"))),
                "close": float(bar["close"]),
                "volume": float(bar.get("volume", 0)),
                "high": float(bar.get("high", bar["close"])),
                "low": float(bar.get("low", bar["close"])),
                "open": float(bar.get("open", bar["close"])),
                "turnover": float(bar.get("turnover", 0)),
            }
        if isinstance(bar, pd.Series):
            return {
                "symbol": bar.get("symbol", bar.get("order_book_id")),
                "date": str(bar.get("date", bar.name)),
                "close": float(bar["close"]),
                "volume": float(bar.get("volume", 0)),
                "high": float(bar.get("high", bar["close"])),
                "low": float(bar.get("low", bar["close"])),
                "open": float(bar.get("open", bar["close"])),
                "turnover": float(bar.get("turnover", 0)),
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
            "volume": float(getattr(bar, "volume", 0)),
            "high": float(getattr(bar, "high", close)),
            "low": float(getattr(bar, "low", close)),
            "open": float(getattr(bar, "open", close)),
            "turnover": float(getattr(bar, "turnover", 0)),
        }

    @staticmethod
    def train(
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_valid: pd.DataFrame | None = None,
        y_valid: pd.Series | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """Train a LightGBM model with A-share recommended hyperparameters.

        This is a **stub** demonstrating the training interface.  In production,
        the Auto-Research service performs full Qlib workflow training.

        Recommended A-share hyperparameters (based on ACM 2025 study):
            - objective: "regression" or "mse"
            - metric: "mse"
            - boosting_type: "gbdt"
            - num_leaves: 210
            - max_depth: 8
            - learning_rate: 0.0421
            - feature_fraction: 0.8879
            - bagging_fraction: 0.8789
            - bagging_freq: 5
            - lambda_l1: 205.7
            - lambda_l2: 580.98
            - num_threads: 20
            - verbose: -1

        Args:
            X_train: Training features (Alpha158 / Alpha360 + custom factors).
            y_train: Training labels (next-period returns, T+1 aware).
            X_valid: Optional validation features for early stopping.
            y_valid: Optional validation labels.
            params: Optional override for LightGBM parameters.

        Returns:
            Trained LightGBM model (or None if lightgbm is not installed).
        """
        try:
            import lightgbm as lgb
        except ImportError:
            logger.error("lightgbm is not installed; cannot train model.")
            return None

        default_params: dict[str, Any] = {
            "objective": "regression",
            "metric": "mse",
            "boosting_type": "gbdt",
            "num_leaves": 210,
            "max_depth": 8,
            "learning_rate": 0.0421,
            "feature_fraction": 0.8879,
            "bagging_fraction": 0.8789,
            "bagging_freq": 5,
            "lambda_l1": 205.7,
            "lambda_l2": 580.98,
            "num_threads": 20,
            "verbose": -1,
        }
        if params:
            default_params.update(params)

        train_data = lgb.Dataset(X_train, label=y_train)
        valid_sets: list[lgb.Dataset] = [train_data]
        if X_valid is not None and y_valid is not None:
            valid_sets.append(lgb.Dataset(X_valid, label=y_valid))

        model = lgb.train(
            default_params,
            train_data,
            num_boost_round=1000,
            valid_sets=valid_sets,
            callbacks=[lgb.early_stopping(stopping_rounds=50)],
        )
        logger.info("LightGBM training completed. Best iteration: %s", model.best_iteration)
        return model
