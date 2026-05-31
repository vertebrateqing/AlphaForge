"""Strategy service stub."""

from typing import Any

from app.schemas.strategy import StrategyCreate, StrategyUpdate


class StrategyService:
    """Strategy lifecycle management service."""

    async def list_strategies(self) -> list[dict[str, Any]]:
        """List all strategies."""
        return []

    async def create(self, strategy_in: StrategyCreate) -> dict[str, Any]:
        """Create a new strategy."""
        return {"id": 1, **strategy_in.model_dump()}

    async def get(self, strategy_id: int) -> dict[str, Any] | None:
        """Get a strategy by ID."""
        return None

    async def update(self, strategy_id: int, strategy_in: StrategyUpdate) -> dict[str, Any] | None:
        """Update a strategy."""
        return None

    async def delete(self, strategy_id: int) -> bool:
        """Delete a strategy."""
        return True
