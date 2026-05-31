"""Backtest schemas."""

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel


class BacktestRunBase(BaseModel):
    """Base backtest run schema."""

    portfolio_id: int | None = None
    strategy_id: int | None = None
    params: dict[str, Any] | None = None
    start_date: date
    end_date: date


class BacktestRunCreate(BacktestRunBase):
    """Create backtest run request."""

    pass


class BacktestRunOut(BacktestRunBase):
    """Backtest run response."""

    id: int
    status: str
    metrics_json: dict[str, Any] | None = None
    result_path: str | None = None
    created_at: datetime
    completed_at: datetime | None = None

    model_config = {"from_attributes": True}


class BacktestResult(BaseModel):
    """Backtest result payload."""

    run_id: int
    daily_returns: list[dict[str, Any]]
    positions_history: list[dict[str, Any]]
    trades_history: list[dict[str, Any]]
    metrics: dict[str, Any]
