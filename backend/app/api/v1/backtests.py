"""Backtest run/results endpoints."""

from typing import Any

from fastapi import APIRouter

from app.schemas.backtest import BacktestResult, BacktestRunCreate, BacktestRunOut

router = APIRouter()


@router.post("/run", response_model=BacktestRunOut)
def run_backtest(run_in: BacktestRunCreate) -> BacktestRunOut:
    """Submit a backtest task."""
    # TODO: enqueue via Celery
    return BacktestRunOut(
        id=1,
        status="pending",
        portfolio_id=run_in.portfolio_id,
        strategy_id=run_in.strategy_id,
        params=run_in.params,
        start_date=run_in.start_date,
        end_date=run_in.end_date,
        created_at=None,  # type: ignore[arg-type]
    )


@router.get("/results/{run_id}", response_model=BacktestResult)
def get_backtest_result(run_id: int) -> BacktestResult:
    """Get backtest result by run ID."""
    return BacktestResult(
        run_id=run_id,
        daily_returns=[],
        positions_history=[],
        trades_history=[],
        metrics={},
    )
