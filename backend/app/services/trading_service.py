"""Trading service stub."""

from typing import Any

from app.schemas.trading import OrderCreate


class TradingService:
    """Order execution and position tracking service."""

    async def create_order(self, order_in: OrderCreate) -> dict[str, Any]:
        """Create a new order."""
        return {"id": 1, "status": "created", **order_in.model_dump()}

    async def list_orders(self) -> list[dict[str, Any]]:
        """List orders."""
        return []

    async def list_positions(self) -> list[dict[str, Any]]:
        """List current positions."""
        return []
