"""Trading schemas."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel


class OrderCreate(BaseModel):
    """Create order request."""

    portfolio_id: int
    symbol: str
    side: str
    quantity: int
    price: float | None = None
    order_type: str = "market"


class OrderOut(OrderCreate):
    """Order response."""

    id: int
    status: str
    filled_qty: int = 0
    avg_price: float | None = None
    external_id: str | None = None
    created_at: datetime
    updated_at: datetime | None = None

    model_config = {"from_attributes": True}


class PositionOut(BaseModel):
    """Position response."""

    id: int
    portfolio_id: int
    symbol: str
    quantity: int
    avg_cost: float
    market_price: float | None = None
    unrealized_pnl: float | None = None
    updated_at: datetime | None = None

    model_config = {"from_attributes": True}
