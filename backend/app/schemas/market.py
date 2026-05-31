"""Market data schemas."""

from datetime import date

from pydantic import BaseModel


class Bar(BaseModel):
    """OHLCV bar."""

    symbol: str
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: float
    amount: float | None = None


class Instrument(BaseModel):
    """Stock instrument info."""

    symbol: str
    name: str
    list_date: date | None = None
    delist_date: date | None = None
    exchange: str | None = None
    industry: str | None = None
