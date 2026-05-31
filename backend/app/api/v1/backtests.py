"""Backtest run/results endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.schemas.backtest import BacktestResultOut, BacktestRunCreate, BacktestRunOut
from app.services.backtest_service import BacktestService

router = APIRouter()
_svc = BacktestService()


@router.post("/run", response_model=BacktestRunOut, status_code=202)
async def run_backtest(run_in: BacktestRunCreate) -> BacktestRunOut:
    """Submit a backtest task. Returns immediately with run_id to poll."""
    return await _svc.submit(run_in)


@router.get("/runs", response_model=list[BacktestRunOut])
async def list_runs(limit: int = 50, offset: int = 0) -> list[BacktestRunOut]:
    """List all backtest runs sorted by creation time descending."""
    return await _svc.list_runs(limit=limit, offset=offset)


@router.get("/runs/{run_id}", response_model=BacktestRunOut)
async def get_run(run_id: str) -> BacktestRunOut:
    """Get backtest run status by ID."""
    run = await _svc.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Backtest run {run_id!r} not found")
    return run


@router.get("/results/{run_id}", response_model=BacktestResultOut)
async def get_backtest_result(run_id: str) -> BacktestResultOut:
    """Get full backtest result by run ID."""
    result = await _svc.get_result(run_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Backtest result {run_id!r} not found")
    return result
