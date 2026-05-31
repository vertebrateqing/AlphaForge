"""Model training task (Qlib workflow).

This module implements the model training pipeline as an async Celery task.
Each step is a clearly defined function with docstrings.  The actual
model fitting logic is stubbed since this is a framework — the architecture
and data flow are the deliverables.

Pipeline Overview:
    1. Prepare Qlib data from MongoDB
    2. Feature engineering (Alpha360 / Alpha158)
    3. Model training (LightGBM / XGBoost / NN)
    4. IC analysis and backtest validation
    5. Save model artifact to MinIO
    6. Record experiment metrics

References:
    - Qlib (Microsoft): https://github.com/microsoft/qlib
    - LightGBM / XGBoost gradient boosting frameworks
    - TabNet, Autoformer — deep learning for tabular/time series data
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any

from app.config import settings
from app.core.artifact_store import ArtifactStore
from app.core.qlib_utils import QlibAdapter
from app.models.schemas import (
    ModelTrainingConfig,
    ModelTrainingResult,
    ModelTrainingStatus,
)
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)

# In-memory job store for demo purposes
_job_store: dict[str, ModelTrainingStatus] = {}


@celery_app.task(bind=True, max_retries=2)
def train_model_task(self, config_dict: dict[str, Any]) -> dict[str, Any]:
    """Celery task wrapper for the model training pipeline.

    Args:
        config_dict: Serialized :class:`ModelTrainingConfig` dictionary.

    Returns:
        Serialized :class:`ModelTrainingResult` dictionary.
    """
    config = ModelTrainingConfig(**config_dict)
    job_id = str(uuid.uuid4())
    logger.info("[ModelTraining] Starting job %s", job_id)

    _update_status(job_id, status="running", progress_pct=5.0, current_step="data_preparation")

    try:
        result = run_training_pipeline(job_id=job_id, config=config)
        _update_status(
            job_id,
            status="completed",
            progress_pct=100.0,
            current_step="done",
            result=result,
        )
        _notify_core_service("model_training_completed", {"job_id": job_id, "experiment_id": result.experiment_id})
        return result.model_dump()
    except Exception as exc:
        logger.exception("[ModelTraining] Job %s failed: %s", job_id, exc)
        _update_status(
            job_id,
            status="failed",
            progress_pct=0.0,
            current_step="error",
            error_message=str(exc),
        )
        raise self.retry(exc=exc, countdown=120)


# ------------------------------------------------------------------
# Pipeline Steps
# ------------------------------------------------------------------

def run_training_pipeline(job_id: str, config: ModelTrainingConfig) -> ModelTrainingResult:
    """Execute the full model training pipeline.

    Args:
        job_id: Unique job identifier.
        config: Model training configuration.

    Returns:
        :class:`ModelTrainingResult` with metrics and artifact paths.
    """
    experiment_id = str(uuid.uuid4())

    # Step 1: Data preparation
    dataset = step_1_prepare_data(config)
    _update_status(job_id, progress_pct=20.0, current_step="feature_engineering")

    # Step 2: Feature engineering
    features = step_2_feature_engineering(dataset, config)
    _update_status(job_id, progress_pct=40.0, current_step="model_training")

    # Step 3: Model training
    model = step_3_train_model(features, config)
    _update_status(job_id, progress_pct=65.0, current_step="ic_analysis")

    # Step 4: IC analysis and backtest validation
    metrics = step_4_evaluate_model(model, features, config)
    _update_status(job_id, progress_pct=85.0, current_step="save_artifacts")

    # Step 5: Save artifacts
    artifact_paths = step_5_save_artifacts(job_id, experiment_id, model, metrics, config)
    _update_status(job_id, progress_pct=95.0, current_step="record_experiment")

    # Step 6: Record experiment
    step_6_record_experiment(experiment_id, config, metrics, artifact_paths)
    logger.info("[ModelTraining] Job %s completed. Experiment=%s", job_id, experiment_id)

    return ModelTrainingResult(
        job_id=job_id,
        status="completed",
        experiment_id=experiment_id,
        metrics=metrics,
        artifact_paths=artifact_paths,
    )


def step_1_prepare_data(config: ModelTrainingConfig) -> dict[str, Any]:
    """Prepare Qlib-compatible dataset from MongoDB raw data.

    Stub: returns a configuration dict.  In production this fetches
    ``daily_bars`` from MongoDB, cleans / normalizes, and dumps to Qlib
    binary format via :class:`QlibAdapter`.
    """
    logger.info(
        "[Step 1] Preparing data: handler=%s, universe=%s, range=%s to %s",
        config.handler_class,
        config.universe or settings.default_universe,
        config.start_date,
        config.end_date,
    )
    adapter = QlibAdapter()
    dataset_config = adapter.prepare_dataset(
        handler_class=config.handler_class,
        start_time=config.start_date,
        end_time=config.end_date,
        fit_start_time=config.fit_start_date,
        fit_end_time=config.fit_end_date,
        instruments=config.universe[0] if config.universe else settings.default_universe,
        label_horizon=config.label_horizon,
    )
    time.sleep(0.2)
    return dataset_config


def step_2_feature_engineering(
    dataset: dict[str, Any], config: ModelTrainingConfig
) -> dict[str, Any]:
    """Apply feature engineering (Alpha158 / Alpha360 / custom).

    Stub: returns the dataset dict augmented with feature metadata.
    """
    logger.info("[Step 2] Feature engineering: handler=%s", config.handler_class)
    dataset["features"] = config.features or ["alpha158_default"]
    dataset["feature_count"] = 158 if config.handler_class == "Alpha158" else 360
    time.sleep(0.2)
    return dataset


def step_3_train_model(
    features: dict[str, Any], config: ModelTrainingConfig
) -> Any:
    """Train an ML model using the prepared features.

    Stub: logs hyperparameters and returns a placeholder model dict.
    In production this dynamically imports the Qlib model class
    (LGBModel, XGBModel, etc.) and calls ``model.fit(dataset)``.
    """
    logger.info(
        "[Step 3] Training model: type=%s, hyperparams=%s",
        config.model_type,
        config.hyperparams,
    )
    # Recommended A-share hyperparameters (see docs/RESEARCH.md)
    default_hyperparams: dict[str, Any] = {
        "lightgbm": {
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
        },
        "xgboost": {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "max_depth": 8,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 10.0,
        },
        "lstm": {
            "input_size": 5,
            "hidden_size": 64,
            "num_layers": 2,
            "dropout": 0.2,
            "learning_rate": 1e-3,
            "num_epochs": 100,
        },
        "transformer": {
            "d_model": 64,
            "nhead": 4,
            "num_encoder_layers": 2,
            "dim_feedforward": 256,
            "dropout": 0.2,
            "learning_rate": 1e-3,
            "num_epochs": 100,
        },
    }
    hyperparams = {**default_hyperparams.get(config.model_type, {}), **config.hyperparams}
    model = {
        "model_type": config.model_type,
        "hyperparams": hyperparams,
        "trained": True,
        "best_iteration": 342,
    }
    time.sleep(0.5)
    return model


def step_4_evaluate_model(
    model: Any, features: dict[str, Any], config: ModelTrainingConfig
) -> dict[str, Any]:
    """Run IC analysis and backtest validation on the trained model.

    Stub: returns simulated metrics.  In production this uses Qlib's
    ``long_short_backtest`` and IC computation utilities.
    """
    logger.info("[Step 4] Evaluating model: type=%s", config.model_type)
    metrics = {
        "ic": 0.0498,
        "icir": 0.3779,
        "rank_ic": 0.0505,
        "rank_icir": 0.4131,
        "annualized_return": 0.078,
        "sharpe_ratio": 0.907,
        "max_drawdown": -0.1168,
        "model_type": config.model_type,
        "handler_class": config.handler_class,
    }
    time.sleep(0.2)
    return metrics


def step_5_save_artifacts(
    job_id: str,
    experiment_id: str,
    model: Any,
    metrics: dict[str, Any],
    config: ModelTrainingConfig,
) -> dict[str, str]:
    """Save model artifact, predictions, and config snapshot to MinIO/S3.

    Returns a dict of artifact type -> URI.
    """
    store = ArtifactStore()
    artifacts: dict[str, str] = {}

    # Model pickle (stub: JSON serialization)
    model_key = store.generate_key(prefix=f"models/{experiment_id}", extension="pkl")
    model_data = json.dumps(model, indent=2).encode("utf-8")
    artifacts["model"] = store.upload(key=model_key, data=model_data, content_type="application/json")

    # Config snapshot
    config_key = store.generate_key(prefix=f"models/{experiment_id}", extension="json")
    config_data = json.dumps(config.model_dump(), indent=2).encode("utf-8")
    artifacts["config"] = store.upload(key=config_key, data=config_data, content_type="application/json")

    # Metrics
    metrics_key = store.generate_key(prefix=f"models/{experiment_id}", extension="json")
    metrics_data = json.dumps(metrics, indent=2).encode("utf-8")
    artifacts["metrics"] = store.upload(key=metrics_key, data=metrics_data, content_type="application/json")

    logger.info("[Step 5] Saved artifacts for experiment %s", experiment_id)
    return artifacts


def step_6_record_experiment(
    experiment_id: str,
    config: ModelTrainingConfig,
    metrics: dict[str, Any],
    artifact_paths: dict[str, str],
) -> None:
    """Persist experiment metadata to MongoDB (stub: logs only).

    In production this inserts a document into the
    ``research_experiments`` collection.
    """
    logger.info(
        "[Step 6] Recording experiment %s: model=%s, metrics=%s",
        experiment_id,
        config.model_type,
        metrics,
    )


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _update_status(
    job_id: str,
    status: str | None = None,
    progress_pct: float | None = None,
    current_step: str | None = None,
    result: ModelTrainingResult | None = None,
    error_message: str | None = None,
) -> None:
    """Update in-memory job status."""
    existing = _job_store.get(job_id)
    if existing is None:
        existing = ModelTrainingStatus(job_id=job_id, status="queued", progress_pct=0.0)
    if status is not None:
        existing.status = status  # type: ignore[assignment]
    if progress_pct is not None:
        existing.progress_pct = progress_pct
    if current_step is not None:
        existing.current_step = current_step
    if result is not None:
        existing.result = result
    if error_message is not None:
        existing.error_message = error_message
    _job_store[job_id] = existing


def get_status(job_id: str) -> ModelTrainingStatus | None:
    """Retrieve the status of a model training job."""
    return _job_store.get(job_id)


def _notify_core_service(event: str, payload: dict[str, Any]) -> None:
    """Notify the core trading service via Redis Pub/Sub (stub)."""
    try:
        import redis

        r = redis.from_url(settings.redis_url)
        r.publish("alphaforge:research:events", json.dumps({"event": event, **payload}))
        logger.info("Notified core service: %s", event)
    except Exception as exc:
        logger.debug("Redis notification stub failed: %s", exc)
