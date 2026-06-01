"""Unit tests for QlibModelTrainer."""

from __future__ import annotations

import os
import pickle
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from app.research.experiment_tracker import ExperimentTracker
from app.research.qlib_model_trainer import QlibModelTrainer


# ── Fixtures ──────────────────────────────────────────────────────────────────


def _make_tracker() -> ExperimentTracker:
    """Return an in-memory ExperimentTracker (no DB)."""
    return ExperimentTracker(db=None)


def _make_not_ready_factor_store() -> MagicMock:
    """Return a mock QlibFactorStore where is_ready == False."""
    fs = MagicMock()
    fs.is_ready = False
    return fs


def _make_ready_factor_store(n_rows: int = 100, n_cols: int = 10) -> MagicMock:
    """Return a mock QlibFactorStore where is_ready == True and compute_alpha158 works."""
    fs = MagicMock()
    fs.is_ready = True

    col_names = [f"feat_{i}" for i in range(n_cols)]
    # MultiIndex (datetime, instrument) — keep it simple with a RangeIndex for tests
    df = pd.DataFrame(
        np.random.default_rng(42).standard_normal((n_rows, n_cols)),
        columns=col_names,
    )
    fs.compute_alpha158.return_value = df
    fs.compute_alpha360.return_value = df
    return fs


# ── Test: instantiation ───────────────────────────────────────────────────────


def test_qlib_model_trainer_instantiates_without_error() -> None:
    """QlibModelTrainer should initialise cleanly with minimal arguments."""
    tracker = _make_tracker()
    factor_store = _make_not_ready_factor_store()

    trainer = QlibModelTrainer(
        experiment_tracker=tracker,
        qlib_factor_store=factor_store,
        models_dir="/tmp/test_qlib_models",
    )

    assert trainer is not None
    assert trainer._tracker is tracker
    assert trainer._qlib_factor_store is factor_store
    assert trainer._models_dir == "/tmp/test_qlib_models"


# ── Test: DEFAULT_HYPERPARAMS ─────────────────────────────────────────────────


def test_default_hyperparams_has_required_keys() -> None:
    """DEFAULT_HYPERPARAMS must contain all keys expected by LGBModel."""
    required_keys = {
        "loss",
        "colsmodels_by_tree" if False else "colsample_bytree",
        "learning_rate",
        "subsample",
        "lambda_l1",
        "lambda_l2",
        "max_depth",
        "num_leaves",
        "num_threads",
        "n_estimators",
        "early_stopping_rounds",
    }
    # Re-specify correctly
    required_keys = {
        "loss",
        "colsample_bytree",
        "learning_rate",
        "subsample",
        "lambda_l1",
        "lambda_l2",
        "max_depth",
        "num_leaves",
        "num_threads",
        "n_estimators",
        "early_stopping_rounds",
    }

    for key in required_keys:
        assert key in QlibModelTrainer.DEFAULT_HYPERPARAMS, (
            f"DEFAULT_HYPERPARAMS missing required key: {key!r}"
        )


def test_default_hyperparams_values_are_reasonable() -> None:
    """Sanity-check that numeric hyperparams are positive and within plausible ranges."""
    hp = QlibModelTrainer.DEFAULT_HYPERPARAMS
    assert 0 < hp["learning_rate"] < 1, "learning_rate should be in (0, 1)"
    assert 0 < hp["colsample_bytree"] <= 1, "colsample_bytree should be in (0, 1]"
    assert 0 < hp["subsample"] <= 1, "subsample should be in (0, 1]"
    assert hp["n_estimators"] > 0, "n_estimators must be positive"
    assert hp["max_depth"] > 0, "max_depth must be positive"
    assert hp["num_leaves"] > 0, "num_leaves must be positive"


# ── Test: train() fallback when Qlib not ready ────────────────────────────────


@pytest.mark.asyncio
async def test_train_falls_back_gracefully_when_qlib_not_ready(tmp_path: Any) -> None:
    """train() should return a dict with metric keys even when Qlib is not available."""
    tracker = _make_tracker()
    factor_store = _make_not_ready_factor_store()

    trainer = QlibModelTrainer(
        experiment_tracker=tracker,
        qlib_factor_store=factor_store,
        models_dir=str(tmp_path),
    )

    result = await trainer.train(
        experiment_id="exp-fallback-001",
        instruments=["000001.SZ", "000002.SZ"],
        train_start="2023-01-01",
        train_end="2023-06-30",
        valid_start="2023-07-01",
        valid_end="2023-09-30",
        test_start="2023-07-01",
        test_end="2023-12-31",
    )

    # Must return a dict (not raise)
    assert isinstance(result, dict), "train() must return a dict"
    # qlib_model flag must be False when falling back
    assert result.get("qlib_model") is False


@pytest.mark.asyncio
async def test_train_fallback_returns_dict_with_ic_keys(tmp_path: Any) -> None:
    """Fallback result must contain at minimum 'ic' and 'rank_ic' keys."""
    tracker = _make_tracker()
    factor_store = _make_not_ready_factor_store()

    trainer = QlibModelTrainer(
        experiment_tracker=tracker,
        qlib_factor_store=factor_store,
        models_dir=str(tmp_path),
    )

    result = await trainer.train(
        experiment_id="exp-fallback-002",
        instruments=["600519.SH"],
        train_start="2023-01-01",
        train_end="2023-06-30",
        valid_start="2023-07-01",
        valid_end="2023-09-30",
        test_start="2023-07-01",
        test_end="2023-12-31",
    )

    # These keys must be present regardless of code path
    for key in ("ic", "rank_ic"):
        assert key in result, f"Result missing key: {key!r}"


# ── Test: predict() when model not found ─────────────────────────────────────


@pytest.mark.asyncio
async def test_predict_returns_empty_dataframe_when_model_not_found(tmp_path: Any) -> None:
    """predict() must return an empty DataFrame rather than raise when model is absent."""
    tracker = _make_tracker()
    factor_store = _make_not_ready_factor_store()

    trainer = QlibModelTrainer(
        experiment_tracker=tracker,
        qlib_factor_store=factor_store,
        models_dir=str(tmp_path),
    )

    result = await trainer.predict(
        experiment_id="nonexistent-experiment",
        instruments=["000001.SZ"],
        start_time="2024-01-01",
        end_time="2024-03-31",
    )

    assert isinstance(result, pd.DataFrame), "predict() must return a DataFrame"
    assert result.empty, "DataFrame should be empty when model file does not exist"
    # Columns should still be defined
    assert set(result.columns) >= {"instrument", "date", "score"}


@pytest.mark.asyncio
async def test_predict_returns_correct_columns_on_empty_result(tmp_path: Any) -> None:
    """Even an empty result DataFrame must have the expected columns."""
    tracker = _make_tracker()
    factor_store = _make_not_ready_factor_store()

    trainer = QlibModelTrainer(
        experiment_tracker=tracker,
        qlib_factor_store=factor_store,
        models_dir=str(tmp_path),
    )

    df = await trainer.predict(
        experiment_id="missing-exp",
        instruments=[],
        start_time="2024-01-01",
        end_time="2024-01-31",
    )

    assert list(df.columns) == ["instrument", "date", "score"]


# ── Test: _compute_metrics ────────────────────────────────────────────────────


def test_compute_metrics_returns_correct_keys() -> None:
    """_compute_metrics must return all expected metric keys."""
    rng = np.random.default_rng(0)
    y_true = rng.standard_normal(100)
    y_pred = y_true + rng.standard_normal(100) * 0.5

    metrics = QlibModelTrainer._compute_metrics(y_true, y_pred)

    for key in ("ic", "rank_ic", "icir", "rank_icir", "annualized_return", "test_samples"):
        assert key in metrics, f"Missing metric key: {key!r}"


def test_compute_metrics_ic_within_valid_range() -> None:
    """IC values should be in [-1, 1]."""
    rng = np.random.default_rng(1)
    y_true = rng.standard_normal(200)
    y_pred = y_true * 0.8 + rng.standard_normal(200) * 0.3

    metrics = QlibModelTrainer._compute_metrics(y_true, y_pred)

    assert -1.0 <= metrics["ic"] <= 1.0, "IC must be in [-1, 1]"
    assert -1.0 <= metrics["rank_ic"] <= 1.0, "RankIC must be in [-1, 1]"


def test_compute_metrics_handles_small_array() -> None:
    """_compute_metrics should not raise for arrays with fewer than 2 elements."""
    metrics = QlibModelTrainer._compute_metrics(np.array([]), np.array([]))
    assert isinstance(metrics, dict)

    metrics_one = QlibModelTrainer._compute_metrics(np.array([1.0]), np.array([1.0]))
    assert isinstance(metrics_one, dict)


# ── Test: train() with Qlib LGBModel import error ────────────────────────────


@pytest.mark.asyncio
async def test_train_falls_back_when_lgbmodel_import_fails(tmp_path: Any) -> None:
    """If qlib.contrib.model.gbdt.LGBModel raises ImportError, train() falls back."""
    tracker = _make_tracker()

    # Simulate ready factor store (is_ready=True) but broken compute
    factor_store = MagicMock()
    factor_store.is_ready = True
    factor_store.compute_alpha158.side_effect = RuntimeError("Qlib data not initialised")

    trainer = QlibModelTrainer(
        experiment_tracker=tracker,
        qlib_factor_store=factor_store,
        models_dir=str(tmp_path),
    )

    # Should not raise
    result = await trainer.train(
        experiment_id="exp-import-err",
        instruments=["000001.SZ"],
        train_start="2023-01-01",
        train_end="2023-06-30",
        valid_start="2023-07-01",
        valid_end="2023-09-30",
        test_start="2023-07-01",
        test_end="2023-12-31",
    )

    assert isinstance(result, dict)
