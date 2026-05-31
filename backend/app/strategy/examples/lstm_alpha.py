"""LSTM-based Alpha strategy.

This strategy loads a pre-trained LSTM model (PyTorch) and generates
buy/sell signals based on predicted next-day return.  The LSTM consumes
a sliding window of normalized OHLCV features (default 60 days) and
outputs a single scalar representing the predicted return.

Deep learning models do not consistently outperform tree-based methods
on tabular financial datasets in Qlib benchmarks, but they can capture
temporal dependencies that gradient boosting misses.  Best used as part
of a hybrid ensemble rather than a standalone primary strategy.

A-Share Considerations:
    - T+1 settlement: predictions are made at bar close for next-day
      execution (handled by the backtest engine shift=1).
    - Input features should be normalized per-symbol to avoid
      scale differences across A-share price ranges.
    - Gracefully handles missing model file (logs warning, returns None).

References:
    - Qlib PyTorch models: https://github.com/microsoft/qlib/tree/main/examples/benchmarks
    - A-Share Quantitative Investment Strategy (ACM 2025)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from app.strategy.base import BaseStrategy, Signal
from app.strategy.config_schema import StrategyParamSchema

logger = logging.getLogger(__name__)


@dataclass
class LSTMAlphaStrategy(BaseStrategy):
    """LSTM Alpha strategy using a pre-trained PyTorch model.

    Parameters:
        model_path: Path to the serialized PyTorch model (.pt file).
        predictions_path: Path to pre-computed predictions Parquet file.
        top_k: Number of top-ranked stocks to hold.
        prediction_horizon: Forecast horizon in days.
        rebalance_freq: Minimum bars between rebalances.
        min_prediction_threshold: Minimum predicted return to trigger a buy.
        sequence_length: Number of historical bars fed into the LSTM (default 60).
        feature_columns: List of OHLCV column names used as input features.

    Example:
        >>> strategy = LSTMAlphaStrategy(
        ...     model_path="/data/models/lstm_exp001/model.pt",
        ...     predictions_path="/data/models/lstm_exp001/predictions.parquet",
        ...     top_k=50,
        ...     sequence_length=60,
        ... )
    """

    model_path: str = ""
    predictions_path: str = ""
    top_k: int = 50
    prediction_horizon: int = 5
    rebalance_freq: int = 5
    min_prediction_threshold: float = 0.0
    sequence_length: int = 60
    feature_columns: list[str] = field(default_factory=lambda: [
        "open", "high", "low", "close", "volume"
    ])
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
        if self.sequence_length <= 0:
            raise ValueError(
                f"sequence_length must be positive, got {self.sequence_length}"
            )

        self.position_pct = 1.0 / self.top_k
        self._predictions: pd.DataFrame = pd.DataFrame()
        self._bars_since_rebalance: int = 0
        self._current_holdings: set[str] = set()
        self._model_loaded: bool = False
        self._model: Any = None
        self._history: pd.DataFrame = pd.DataFrame()
        self._device: str = "cpu"

    @classmethod
    def get_param_schema(cls) -> list[StrategyParamSchema]:
        return [
            StrategyParamSchema(
                name="model_path",
                param_type="str",
                default="",
                description="Path to the serialized PyTorch model (.pt file).",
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
                name="sequence_length",
                param_type="int",
                default=60,
                min=5,
                max=252,
                description="Number of historical bars fed into the LSTM.",
            ),
        ]

    @property
    def name(self) -> str:
        return "lstm_alpha"

    def get_params(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "predictions_path": self.predictions_path,
            "top_k": self.top_k,
            "prediction_horizon": self.prediction_horizon,
            "rebalance_freq": self.rebalance_freq,
            "min_prediction_threshold": self.min_prediction_threshold,
            "sequence_length": self.sequence_length,
        }

    def on_init(self, context: Any) -> None:
        """Load model and predictions, initialize state."""
        self._bars_since_rebalance = 0
        self._current_holdings = set()
        self._history = pd.DataFrame()
        self._load_model()
        self._load_predictions()

    def _load_model(self) -> None:
        """Load a pre-trained PyTorch LSTM model from disk.

        If CUDA is available the model is moved to GPU, otherwise CPU.
        Missing model files are handled gracefully with a warning log.
        """
        if not self.model_path:
            return
        path = Path(self.model_path)
        if not path.exists():
            logger.warning("LSTM model file not found: %s", self.model_path)
            return
        try:
            import torch

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = torch.load(
                path, map_location=self._device, weights_only=False
            )
            self._model.to(self._device)
            self._model.eval()
            self._model_loaded = True
            logger.info(
                "Loaded LSTM model from %s on %s", self.model_path, self._device
            )
        except ImportError:
            logger.warning("PyTorch is not installed; LSTM inference disabled.")
        except Exception as exc:
            logger.error("Failed to load LSTM model: %s", exc)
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
        """Generate signal based on LSTM prediction.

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

        self._history = pd.concat(
            [self._history, pd.DataFrame([row])],
            ignore_index=True,
        )

        if self._bars_since_rebalance < self.rebalance_freq:
            return None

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
                    f"LSTM alpha: predicted score {score:.6f}, "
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
                    f"LSTM alpha: predicted score {score:.6f}, "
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
        """Build a normalized sequence tensor and run LSTM inference.

        Returns a dict with ``score`` and ``rank=-1``, or None if inference
        fails or insufficient history is available.
        """
        if len(self._history) < self.sequence_length:
            return None

        try:
            import torch
        except ImportError:
            return None

        seq = self._history.iloc[-self.sequence_length :].copy()

        # Ensure all feature columns exist
        for col in self.feature_columns:
            if col not in seq.columns:
                seq[col] = 0.0

        # Normalize each feature column by its mean and std within the window
        features: list[np.ndarray] = []
        for col in self.feature_columns:
            vals = seq[col].astype(float).values
            mean = np.mean(vals)
            std = np.std(vals)
            if std == 0 or np.isnan(std):
                std = 1.0
            normalized = (vals - mean) / std
            features.append(normalized)

        # Shape: (sequence_length, num_features)
        x = np.stack(features, axis=1).astype(np.float32)
        # Add batch dimension: (1, sequence_length, num_features)
        x_tensor = torch.from_numpy(x).unsqueeze(0).to(self._device)

        try:
            with torch.no_grad():
                output = self._model(x_tensor)
            # Assume output shape is (1, 1) or (1,)
            score = float(output.cpu().numpy().flatten()[0])
            return {"score": score, "rank": -1}
        except Exception as exc:
            logger.debug("LSTM on-the-fly prediction failed for %s: %s", symbol, exc)
            return None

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
        }

    @staticmethod
    def train(
        train_loader: Any,
        valid_loader: Any | None = None,
        input_size: int = 5,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        learning_rate: float = 1e-3,
        num_epochs: int = 100,
        device: str = "cpu",
    ) -> Any:
        """Train an LSTM model for next-day return prediction.

        This is a **stub** demonstrating the training interface.  In production,
        the Auto-Research service performs full training with Qlib data
        handlers and walk-forward validation.

        Args:
            train_loader: PyTorch DataLoader yielding (sequence, label) pairs.
            valid_loader: Optional validation DataLoader.
            input_size: Number of input features per timestep.
            hidden_size: Hidden dimension of LSTM layers.
            num_layers: Number of stacked LSTM layers.
            dropout: Dropout probability between LSTM layers.
            learning_rate: Adam learning rate.
            num_epochs: Training epochs.
            device: "cpu" or "cuda".

        Returns:
            Trained PyTorch model (or None if torch is not installed).
        """
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            logger.error("PyTorch is not installed; cannot train LSTM model.")
            return None

        class _LSTMModel(nn.Module):
            def __init__(
                self,
                input_size: int,
                hidden_size: int,
                num_layers: int,
                dropout: float,
            ) -> None:
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    dropout=dropout if num_layers > 1 else 0.0,
                    batch_first=True,
                )
                self.fc = nn.Linear(hidden_size, 1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                lstm_out, _ = self.lstm(x)
                # Use the last timestep's hidden state
                return self.fc(lstm_out[:, -1, :])

        model = _LSTMModel(input_size, hidden_size, num_layers, dropout).to(device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

        for epoch in range(1, num_epochs + 1):
            model.train()
            total_loss = 0.0
            for sequences, labels in train_loader:
                sequences = sequences.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                outputs = model(sequences).squeeze()
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            avg_loss = total_loss / len(train_loader)
            if epoch % 10 == 0:
                logger.info("LSTM Epoch %d/%d - Loss: %.6f", epoch, num_epochs, avg_loss)

        logger.info("LSTM training completed.")
        return model
