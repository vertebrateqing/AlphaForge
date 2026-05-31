"""Market data service stub."""

from typing import Any

from app.schemas.market import Bar, Instrument


class DataService:
    """Market data service."""

    async def get_bars(
        self, symbol: str, start: str | None = None, end: str | None = None
    ) -> list[Bar]:
        """Fetch historical bars for a symbol."""
        return []

    async def get_instruments(self) -> list[Instrument]:
        """Fetch all available instruments."""
        return []
