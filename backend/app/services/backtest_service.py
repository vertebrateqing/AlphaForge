"""Backtest service stub."""

from typing import Any

from app.schemas.backtest import BacktestRunCreate


class BacktestService:
    """Backtest execution service."""

    async def submit(self, run_in: BacktestRunCreate) -> dict[str, Any]:
        """Submit a backtest task."""
        return {"task_id": "placeholder"}

    async def get_result(self, run_id: int) -> dict[str, Any] | None:
        """Get backtest result."""
        return None
