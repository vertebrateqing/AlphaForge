"""Backtest schemas."""

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Input schemas
# ---------------------------------------------------------------------------


class BacktestRunCreate(BaseModel):
    """Create backtest run request."""

    strategy_name: str = "dual_ma"
    strategy_params: dict[str, Any] = {}
    universe: list[str] = []
    start_date: date
    end_date: date
    initial_capital: float = 1_000_000.0
    commission_rate: float = 0.0003   # 双边手续费
    stamp_duty_rate: float = 0.001    # 印花税（仅卖出）
    slippage: float = 0.001
    benchmark: str = "sh000300"       # 基准指数（用于IR/alpha/beta）

    # Legacy fields for backward compatibility
    portfolio_id: int | None = None
    strategy_id: int | None = None
    params: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Output schemas
# ---------------------------------------------------------------------------


class DailyReturn(BaseModel):
    """Single day portfolio value snapshot."""

    date: str
    value: float
    return_pct: float


class TradeRecord(BaseModel):
    """A single executed trade."""

    date: str
    symbol: str
    side: str
    price: float
    quantity: float
    commission: float
    pnl: float | None = None


class PositionSnapshot(BaseModel):
    """Daily positions snapshot."""

    date: str
    positions: dict[str, float]  # symbol -> quantity
    cash: float
    portfolio_value: float


class BacktestRunOut(BaseModel):
    """Backtest run status response."""

    run_id: str
    status: str  # pending | running | completed | failed
    strategy_name: str
    start_date: str
    end_date: str
    created_at: datetime
    completed_at: datetime | None = None
    error: str | None = None

    # Legacy fields
    id: int | None = None
    metrics_json: dict[str, Any] | None = None
    result_path: str | None = None

    model_config = {"from_attributes": True}


class BacktestResultOut(BaseModel):
    """Full backtest results."""

    run_id: str
    status: str
    metrics: dict[str, Any]
    daily_returns: list[DailyReturn]
    trades: list[TradeRecord]
    positions_history: list[PositionSnapshot]


# ---------------------------------------------------------------------------
# Legacy schema kept for API compatibility
# ---------------------------------------------------------------------------


class BacktestRunBase(BaseModel):
    """Base backtest run schema (legacy)."""

    portfolio_id: int | None = None
    strategy_id: int | None = None
    params: dict[str, Any] | None = None
    start_date: date
    end_date: date


class BacktestResult(BaseModel):
    """Backtest result payload (legacy)."""

    run_id: int
    daily_returns: list[dict[str, Any]]
    positions_history: list[dict[str, Any]]
    trades_history: list[dict[str, Any]]
    metrics: dict[str, Any]
