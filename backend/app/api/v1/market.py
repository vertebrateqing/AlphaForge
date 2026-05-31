"""Market data endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from app.schemas.market import Bar, Instrument
from app.services.data_service import DataService

router = APIRouter()

_data_service = DataService()


@router.get("/bars/{symbol}", response_model=list[Bar])
async def get_bars(
    symbol: str,
    start: str | None = Query(default=None, description="Start date YYYY-MM-DD"),
    end: str | None = Query(default=None, description="End date YYYY-MM-DD"),
) -> list[Bar]:
    """Get historical OHLCV bars for a symbol.

    Falls back to AkShare if the symbol is not cached in MongoDB.
    """
    bars = await _data_service.get_bars(symbol, start, end)
    return bars


@router.get("/instruments", response_model=list[Instrument])
async def get_instruments(
    page: int = Query(default=1, ge=1, description="1-based page number"),
    page_size: int = Query(default=100, ge=1, le=1000, description="Results per page"),
    search: str | None = Query(default=None, description="Search by symbol or name"),
) -> list[Instrument]:
    """List all available A-share instruments with optional search and pagination."""
    instruments = await _data_service.get_instruments(
        page=page, page_size=page_size, search=search
    )
    return instruments


@router.post("/sync/{symbol}")
async def sync_symbol(symbol: str) -> dict[str, Any]:
    """Trigger data synchronisation for a single symbol from AkShare.

    This is a synchronous endpoint; for large back-fills prefer the
    Celery task via the task queue.
    """
    count = await _data_service.sync_symbol(symbol)
    return {
        "symbol": symbol,
        "bars_saved": count,
        "status": "ok" if count > 0 else "no_data",
    }
