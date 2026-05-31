"""Research service stub."""

from typing import Any

from app.schemas.research import TrainTaskCreate


class ResearchService:
    """Factor research and model training service."""

    async def list_factors(self) -> list[dict[str, Any]]:
        """List available factors."""
        return []

    async def submit_train_task(self, task_in: TrainTaskCreate) -> dict[str, Any]:
        """Submit a model training task."""
        return {"task_id": "placeholder", **task_in.model_dump()}
