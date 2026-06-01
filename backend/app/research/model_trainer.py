"""Model training pipeline using LightGBM/XGBoost with factor features."""

from __future__ import annotations

import asyncio
import logging
import os
import pickle
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from app.research.experiment_tracker import ExperimentTracker
from app.research.factor_store import FactorStore

logger = logging.getLogger(__name__)


class ModelTrainingError(Exception):
    pass


class ModelTrainer:
    """Orchestrates model training with cross-validation and experiment tracking."""

    def __init__(
        self,
        experiment_tracker: ExperimentTracker,
        factor_store: FactorStore,
        models_dir: str = "/tmp/alphaforge_models",
    ) -> None:
        self._tracker = experiment_tracker
        self._factor_store = factor_store
        self._models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)

    async def train(
        self,
        experiment_id: str,
        model_type: str,
        factor_names: list[str],
        bars_df: pd.DataFrame,
        hyperparams: dict[str, Any] | None = None,
        forward_days: int = 5,
        test_ratio: float = 0.2,
    ) -> dict[str, Any]:
        """Train a model and return metrics.

        Args:
            experiment_id: Experiment ID from tracker.
            model_type: 'lightgbm' or 'xgboost'.
            factor_names: List of factor names to use as features.
            bars_df: DataFrame with OHLCV columns.
            hyperparams: Model hyperparameters.
            forward_days: N-day forward return as label.
            test_ratio: Fraction of data for test set.

        Returns:
            Metrics dict with IC, Sharpe, etc.
        """
        loop = asyncio.get_event_loop()
        metrics = await loop.run_in_executor(
            None,
            self._train_sync,
            experiment_id,
            model_type,
            factor_names,
            bars_df,
            hyperparams or {},
            forward_days,
            test_ratio,
        )
        return metrics

    def _train_sync(
        self,
        experiment_id: str,
        model_type: str,
        factor_names: list[str],
        bars_df: pd.DataFrame,
        hyperparams: dict[str, Any],
        forward_days: int,
        test_ratio: float,
    ) -> dict[str, Any]:
        """Synchronous training logic run in thread pool."""
        # Ensure chronological order to prevent temporal data leakage in train/test split
        if "date" in bars_df.columns:
            bars_df = bars_df.sort_values("date").reset_index(drop=True)

        # Compute features and apply FeaturePipeline (fillna → inf → CSRankNorm).
        # normalize=False because FeaturePipeline handles all normalisation.
        from app.alpha_research.preprocessor import FeaturePipeline  # noqa: PLC0415
        features_df = self._factor_store.compute_batch(factor_names, bars_df, normalize=False)
        features_df = FeaturePipeline.default().fit_transform(features_df)
        if features_df.empty:
            raise ModelTrainingError("No features computed - check factor names")

        # Build labels: forward N-day return
        closes = bars_df["close"].reset_index(drop=True).astype(float)
        labels = (closes.shift(-forward_days) / closes - 1.0).rename("label")

        # Align features and labels
        X = features_df.reset_index(drop=True)
        y = labels.reset_index(drop=True)

        # Drop NaN rows
        valid_idx = X.notna().all(axis=1) & y.notna()
        X = X[valid_idx]
        y = y[valid_idx]

        if len(X) < 50:
            raise ModelTrainingError(f"Insufficient data after cleaning: {len(X)} rows")

        # Time-series split (no shuffle)
        split_idx = int(len(X) * (1 - test_ratio))
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        # Train model
        model = self._build_model(model_type, hyperparams)
        model.fit(X_train.values, y_train.values)

        # Predict on test set
        y_pred = model.predict(X_test.values)

        # Compute metrics
        metrics = self._compute_model_metrics(y_test.values, y_pred)

        # Save model
        model_dir = os.path.join(self._models_dir, experiment_id)
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, "model.pkl")
        with open(model_path, "wb") as f:
            pickle.dump({"model": model, "feature_names": factor_names, "model_type": model_type}, f)

        # Save predictions
        preds_df = pd.DataFrame({"actual": y_test.values, "predicted": y_pred})
        preds_path = os.path.join(model_dir, "predictions.parquet")
        try:
            preds_df.to_parquet(preds_path, index=False)
        except Exception:
            preds_path = os.path.join(model_dir, "predictions.csv")
            preds_df.to_csv(preds_path, index=False)

        metrics["model_path"] = model_path
        metrics["predictions_path"] = preds_path
        return metrics

    def _build_model(self, model_type: str, hyperparams: dict[str, Any]) -> Any:
        """Instantiate a model."""
        if model_type == "lightgbm":
            try:
                import lightgbm as lgb  # type: ignore[import]
                params = {
                    "n_estimators": 100,
                    "learning_rate": 0.05,
                    "max_depth": 6,
                    "num_leaves": 31,
                    "colsample_bytree": 0.8,
                    "subsample": 0.8,
                    "verbose": -1,
                }
                params.update(hyperparams)
                return lgb.LGBMRegressor(**params)
            except (ImportError, OSError):
                logger.debug("lightgbm unavailable (libomp missing), trying xgboost")

        if model_type in ("xgboost", "lightgbm"):
            try:
                import xgboost as xgb  # type: ignore[import]
                params = {
                    "n_estimators": 100,
                    "learning_rate": 0.05,
                    "max_depth": 6,
                    "colsample_bytree": 0.8,
                    "subsample": 0.8,
                    "verbosity": 0,
                }
                params.update({k: v for k, v in hyperparams.items()
                                if k in params})
                return xgb.XGBRegressor(**params)
            except (ImportError, OSError, Exception) as e:
                if "libomp" in str(e) or "libxgboost" in str(e) or "XGBoostError" in type(e).__name__:
                    logger.debug("xgboost unavailable (libomp missing), using sklearn GBR")
                else:
                    raise

        # Fallback: sklearn GradientBoosting (pure Python, no native libs needed)
        from sklearn.ensemble import GradientBoostingRegressor  # type: ignore[import]
        return GradientBoostingRegressor(
            n_estimators=min(hyperparams.get("n_estimators", 100), 100),
            max_depth=hyperparams.get("max_depth", 4),
            learning_rate=hyperparams.get("learning_rate", 0.05),
        )

    def _compute_model_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> dict[str, float]:
        """Compute IC, ICIR, and simple return metrics."""
        if len(y_true) < 2:
            return {"ic": 0.0, "icir": 0.0, "rank_ic": 0.0, "rank_icir": 0.0}

        # IC = pearson correlation between prediction and actual return
        ic = float(np.corrcoef(y_pred, y_true)[0, 1])
        if np.isnan(ic):
            ic = 0.0

        # Rank IC = spearman correlation
        from scipy.stats import spearmanr  # type: ignore[import]
        try:
            rank_ic, _ = spearmanr(y_pred, y_true)
            if np.isnan(rank_ic):
                rank_ic = 0.0
        except Exception:
            rank_ic = 0.0

        # ICIR = IC / std(IC) -- approximated since we have one split
        # Use rolling window IC as a proxy
        window = min(20, len(y_true) // 5)
        rolling_ics = []
        for i in range(window, len(y_true)):
            win_pred = y_pred[i - window:i]
            win_true = y_true[i - window:i]
            if win_pred.std() > 1e-10 and win_true.std() > 1e-10:
                c = float(np.corrcoef(win_pred, win_true)[0, 1])
                if not np.isnan(c):
                    rolling_ics.append(c)

        ic_std = float(np.std(rolling_ics)) if rolling_ics else max(abs(ic), 0.001)
        icir = ic / ic_std if ic_std > 1e-10 else 0.0
        rank_icir = rank_ic / ic_std if ic_std > 1e-10 else 0.0

        # Long/short return: go long top quartile, short bottom quartile
        n = len(y_pred)
        if n >= 4:
            top_q = np.percentile(y_pred, 75)
            bot_q = np.percentile(y_pred, 25)
            long_ret = float(np.mean(y_true[y_pred >= top_q]))
            short_ret = float(np.mean(y_true[y_pred <= bot_q]))
            ls_return = long_ret - short_ret
            # Annualized (assume 5-day forward return, 252 trading days)
            annualized_return = (1 + ls_return) ** (252 / 5) - 1
        else:
            annualized_return = 0.0

        return {
            "ic": round(float(ic), 6),
            "icir": round(float(icir), 4),
            "rank_ic": round(float(rank_ic), 6),
            "rank_icir": round(float(rank_icir), 4),
            "annualized_return": round(float(annualized_return), 4),
            "test_samples": n,
        }

    async def predict(
        self, experiment_id: str, bars_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Load a trained model and generate prediction scores."""
        model_path = os.path.join(self._models_dir, experiment_id, "model.pkl")
        if not os.path.exists(model_path):
            raise ModelTrainingError(f"Model not found: {model_path}")

        with open(model_path, "rb") as f:
            checkpoint = pickle.load(f)

        model = checkpoint["model"]
        feature_names: list[str] = checkpoint["feature_names"]

        features_df = self._factor_store.compute_batch(feature_names, bars_df)
        valid_idx = features_df.notna().all(axis=1)
        X = features_df[valid_idx]

        scores = model.predict(X.values)
        result = bars_df[valid_idx][["date"]].copy() if "date" in bars_df.columns else pd.DataFrame()
        result["score"] = scores
        return result
