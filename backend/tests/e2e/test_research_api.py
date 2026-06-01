"""E2E tests for research API endpoints."""

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_list_factors():
    r = client.get("/api/v1/research/factors")
    assert r.status_code == 200
    factors = r.json()
    assert isinstance(factors, list)
    # Factor list may be empty (no Qlib data) or have Qlib factors
    # Don't assert on count - depends on whether Qlib is initialized


def test_list_factors_filter_by_category():
    r = client.get("/api/v1/research/factors?category=price_volume")
    assert r.status_code == 200
    factors = r.json()
    assert isinstance(factors, list)
    assert all(f["category"] == "price_volume" for f in factors)


def test_submit_auto_research_returns_202():
    r = client.post("/api/v1/research/auto-research", json={
        "experiment_name": "test_auto",
        "universe": ["600519"],
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "model_types": ["lightgbm"],
        "auto_factor_selection": False,
    })
    assert r.status_code == 202
    data = r.json()
    assert "task_id" in data


def test_submit_train_task_returns_202():
    r = client.post("/api/v1/research/train", json={
        "model_type": "lightgbm",
        "factor_names": ["momentum_20d", "rsi_14"],
        "universe": ["600519"],
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "experiment_name": "test_exp",
    })
    assert r.status_code == 202
    data = r.json()
    assert "task_id" in data


def test_list_experiments():
    r = client.get("/api/v1/research/experiments")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_get_nonexistent_experiment_returns_404():
    r = client.get("/api/v1/research/experiments/nonexistent-id")
    assert r.status_code == 404


def test_compare_experiments_empty_returns_422():
    r = client.post("/api/v1/research/experiments/compare", json={"experiment_ids": []})
    assert r.status_code == 422
