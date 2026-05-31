"""E2E tests for the selection API — TDD Red phase."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_selection_run_returns_result() -> None:
    r = client.post(
        "/api/v1/selection/run",
        json={
            "universe": ["600519", "000001"],
            "config": {"top_n": 2, "score_config": {"mode": "factor"}},
            "as_of_date": "2024-01-15",
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert "selected" in data
    assert "universe_size" in data


def test_selection_configs_list() -> None:
    r = client.get("/api/v1/selection/configs")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_selection_run_empty_universe() -> None:
    r = client.post(
        "/api/v1/selection/run",
        json={
            "universe": [],
            "config": {"top_n": 5},
            "as_of_date": "2024-01-15",
        },
    )
    # Should succeed with empty selection
    assert r.status_code == 200
    data = r.json()
    assert data["universe_size"] == 0
    assert data["selected"] == []


def test_selection_create_and_delete_config() -> None:
    # Create a config
    r = client.post(
        "/api/v1/selection/configs",
        json={
            "name": "Test Config",
            "universe": "csi300",
            "filter_config": {},
            "score_config": {"mode": "factor"},
            "top_n": 10,
            "weight_scheme": "equal",
        },
    )
    assert r.status_code == 201
    config_id = r.json()["config_id"]

    # Delete the config
    r = client.delete(f"/api/v1/selection/configs/{config_id}")
    assert r.status_code == 204
