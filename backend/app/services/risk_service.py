"""Risk check service stub."""

from typing import Any


class RiskService:
    """Risk management service."""

    async def check_order(self, order: dict[str, Any]) -> dict[str, Any]:
        """Check if an order passes risk rules."""
        return {"allowed": True, "reasons": []}

    async def check_portfolio(self, portfolio_id: int) -> dict[str, Any]:
        """Run portfolio-level risk checks."""
        return {"allowed": True, "reasons": []}
