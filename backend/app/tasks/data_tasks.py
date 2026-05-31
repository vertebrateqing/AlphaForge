"""Celery tasks for market data synchronisation."""

from __future__ import annotations

import asyncio
import logging

from app.core.celery_app import celery_app

logger = logging.getLogger(__name__)


def _run_async(coro: object) -> object:
    """Run an async coroutine in a new event loop (Celery worker context)."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)  # type: ignore[arg-type]
    finally:
        loop.close()


@celery_app.task(name="data_tasks.sync_daily_bars", bind=True)
def sync_daily_bars(self: object, symbol: str) -> dict[str, object]:
    """Celery task: fetch and persist daily bars for a single symbol.

    Args:
        symbol: Stock code (e.g. ``"600519"``).

    Returns:
        Dict with ``symbol``, ``count`` (rows saved), and ``status``.
    """
    from app.services.data_service import DataService

    service = DataService()
    try:
        count = _run_async(service.sync_symbol(symbol))
        logger.info("sync_daily_bars: %s -> %d bars saved", symbol, count)
        return {"symbol": symbol, "count": count, "status": "success"}
    except Exception as exc:
        logger.error("sync_daily_bars failed for %s: %s", symbol, exc)
        return {"symbol": symbol, "count": 0, "status": "error", "error": str(exc)}


@celery_app.task(name="data_tasks.sync_all_instruments", bind=True)
def sync_all_instruments(self: object) -> dict[str, object]:
    """Celery task: fetch and persist all A-share instrument metadata.

    Returns:
        Dict with ``count`` (instruments saved) and ``status``.
    """
    from app.services.data_service import DataService

    service = DataService()
    try:
        count = _run_async(service.sync_all_instruments())
        logger.info("sync_all_instruments: %d instruments saved", count)
        return {"count": count, "status": "success"}
    except Exception as exc:
        logger.error("sync_all_instruments failed: %s", exc)
        return {"count": 0, "status": "error", "error": str(exc)}
