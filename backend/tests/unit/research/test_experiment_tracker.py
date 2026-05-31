"""Tests for ExperimentTracker (in-memory mode, no MongoDB)."""

import pytest
from app.research.experiment_tracker import ExperimentTracker, ExperimentNotFoundError


@pytest.fixture
def tracker():
    return ExperimentTracker(db=None)  # in-memory mode


@pytest.mark.asyncio
async def test_create_experiment(tracker):
    exp_id = await tracker.create_experiment(
        name="test_exp",
        model_type="lightgbm",
        hyperparams={"lr": 0.01},
        dataset_config={"instruments": "csi300"},
    )
    assert isinstance(exp_id, str)
    assert len(exp_id) == 36  # UUID format


@pytest.mark.asyncio
async def test_log_metrics(tracker):
    exp_id = await tracker.create_experiment("exp", "lightgbm", {}, {})
    await tracker.log_metrics(exp_id, {"ic": 0.05, "sharpe": 1.2})
    doc = await tracker.get_experiment(exp_id)
    assert doc["metrics"]["ic"] == 0.05


@pytest.mark.asyncio
async def test_log_artifact(tracker):
    exp_id = await tracker.create_experiment("exp", "lightgbm", {}, {})
    await tracker.log_artifact(exp_id, "model", "/tmp/model.pkl")
    doc = await tracker.get_experiment(exp_id)
    assert doc["artifacts"]["model"] == "/tmp/model.pkl"


@pytest.mark.asyncio
async def test_update_status_completed(tracker):
    exp_id = await tracker.create_experiment("exp", "lightgbm", {}, {})
    await tracker.update_status(exp_id, "completed")
    doc = await tracker.get_experiment(exp_id)
    assert doc["status"] == "completed"
    assert doc["completed_at"] is not None


@pytest.mark.asyncio
async def test_list_experiments_filter(tracker):
    await tracker.create_experiment("exp1", "lightgbm", {}, {})
    await tracker.create_experiment("exp2", "xgboost", {}, {})
    results = await tracker.list_experiments(model_type="lightgbm")
    assert len(results) == 1
    assert results[0]["model_type"] == "lightgbm"


@pytest.mark.asyncio
async def test_get_nonexistent_raises(tracker):
    with pytest.raises(Exception):
        await tracker.get_experiment("nonexistent-id")
