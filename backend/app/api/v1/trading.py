"""Trading endpoints."""

from typing import Any

from fastapi import APIRouter

from app.schemas.trading import OrderCreate, OrderOut, PositionOut

router = APIRouter()


@router.post("/orders", response_model=OrderOut)
def create_order(order_in: OrderCreate) -> OrderOut:
    """Place a new order."""
    return OrderOut(
        id=1,
        status="created",
        filled_qty=0,
        created_at=None,  # type: ignore[arg-type]
        **order_in.model_dump(),
    )


@router.get("/orders", response_model=list[OrderOut])
def list_orders() -> list[OrderOut]:
    """List orders."""
    return []


@router.get("/positions", response_model=list[PositionOut])
def list_positions() -> list[PositionOut]:
    """List current positions."""
    return []
