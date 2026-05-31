"""Portfolio service stub."""

from typing import Any

from app.schemas.portfolio import PortfolioCreate, PortfolioUpdate


class PortfolioService:
    """Portfolio management service."""

    async def list_portfolios(self) -> list[dict[str, Any]]:
        """List all portfolios."""
        return []

    async def create(self, portfolio_in: PortfolioCreate) -> dict[str, Any]:
        """Create a new portfolio."""
        return {"id": 1, **portfolio_in.model_dump()}

    async def get(self, portfolio_id: int) -> dict[str, Any] | None:
        """Get a portfolio by ID."""
        return None

    async def update(self, portfolio_id: int, portfolio_in: PortfolioUpdate) -> dict[str, Any] | None:
        """Update a portfolio."""
        return None

    async def delete(self, portfolio_id: int) -> bool:
        """Delete a portfolio."""
        return True
