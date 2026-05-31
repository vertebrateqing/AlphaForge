"""E2E tests for the validation API — TDD Red phase."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_validation_run_returns_task_id() -> None:
    r = client.post(
        "/api/v1/validation/run",
        json={
            "factor_name": "momentum_20d",
            "universe": ["600519", "000001"],
            "start_date": "2023-01-01",
            "end_date": "2023-12-31",
            "forward_days": 5,
        },
    )
    assert r.status_code == 202
    assert "task_id" in r.json()


def test_validation_list() -> None:
    r = client.get("/api/v1/validation/")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_validation_nonexistent_report() -> None:
    r = client.get("/api/v1/validation/nonexistent-id")
    assert r.status_code == 404
