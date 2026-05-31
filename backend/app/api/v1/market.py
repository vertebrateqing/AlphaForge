"""Market data endpoints."""

from typing import Any

from fastapi import APIRouter

from app.schemas.market import Bar, Instrument

router = APIRouter()


@router.get("/bars/{symbol}", response_model=list[Bar])
def get_bars(symbol: str, start: str | None = None, end: str | None = None) -> list[Bar]:
    """Get historical bars for a symbol."""
    # TODO: implement data fetch
    return []


@router.get("/instruments", response_model=list[Instrument])
def get_instruments() -> list[Instrument]:
    """Get all available instruments."""
    # TODO: implement instrument list
    return []
