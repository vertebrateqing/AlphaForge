"""E2E tests for backtest API endpoints."""

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_submit_backtest_returns_202():
    r = client.post("/api/v1/backtests/run", json={
        "strategy_name": "dual_ma",
        "strategy_params": {"fast_period": 5, "slow_period": 20},
        "universe": ["600519"],
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "initial_capital": 1000000,
    })
    assert r.status_code == 202
    data = r.json()
    assert "run_id" in data
    assert data["status"] == "pending"
    assert data["strategy_name"] == "dual_ma"


def test_list_backtest_runs():
    r = client.get("/api/v1/backtests/runs")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_get_nonexistent_run_returns_404():
    r = client.get("/api/v1/backtests/runs/nonexistent-run-id")
    assert r.status_code == 404


def test_get_nonexistent_result_returns_404():
    r = client.get("/api/v1/backtests/results/nonexistent-result-id")
    assert r.status_code == 404
