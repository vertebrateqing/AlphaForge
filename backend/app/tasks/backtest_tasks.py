"""Celery tasks for backtest execution."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.core.celery_app import celery_app

logger = logging.getLogger(__name__)


def _run_async(coro: object) -> object:
    """Execute an async coroutine in a new event loop."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)  # type: ignore[arg-type]
    finally:
        loop.close()


@celery_app.task(name="backtest_tasks.run_backtest_task", bind=True)
def run_backtest_task(self: object, run_id: str, config: dict[str, Any]) -> dict[str, Any]:
    """Celery task: execute a backtest and persist results to MongoDB.

    Args:
        run_id: UUID of the pre-created backtest run document.
        config: Serialised ``BacktestRunCreate`` dict.

    Returns:
        Dict with ``run_id``, ``status``, and summary ``metrics``.
    """
    from app.schemas.backtest import BacktestRunCreate
    from app.services.backtest_service import BacktestService

    service = BacktestService()

    try:
        run_in = BacktestRunCreate(**config)
    except Exception as exc:
        logger.error("run_backtest_task: invalid config: %s", exc)
        return {"run_id": run_id, "status": "failed", "error": str(exc)}

    async def _execute() -> dict[str, Any]:
        await service._run_async(run_id, run_in)
        result = await service.get_result(run_id)
        if result:
            return {
                "run_id": run_id,
                "status": result.status,
                "metrics": result.metrics,
            }
        return {"run_id": run_id, "status": "completed"}

    try:
        return _run_async(_execute())  # type: ignore[return-value]
    except Exception as exc:
        logger.error("run_backtest_task failed for run %s: %s", run_id, exc)
        return {"run_id": run_id, "status": "failed", "error": str(exc)}
