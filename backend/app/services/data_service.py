"""Market data service.

Orchestrates data retrieval: MongoDB cache → AkShare fallback → save to cache.
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Any

from app.core.database import get_mongo_db
from app.data.akshare_adapter import AkShareAdapter
from app.data.repository import MarketDataRepository
from app.schemas.market import Bar, Instrument

logger = logging.getLogger(__name__)


class DataService:
    """Market data service with MongoDB caching and AkShare fallback."""

    def __init__(self) -> None:
        self._adapter = AkShareAdapter()
        self._repo: MarketDataRepository | None = None

    def _get_repo(self) -> MarketDataRepository:
        if self._repo is None:
            try:
                db = get_mongo_db()
                self._repo = MarketDataRepository(db)
            except Exception as exc:
                logger.warning("MongoDB unavailable, repo not initialised: %s", exc)
                raise
        return self._repo

    async def get_bars(
        self,
        symbol: str,
        start: str | None = None,
        end: str | None = None,
    ) -> list[Bar]:
        """Fetch bars: try MongoDB first, fall back to AkShare.

        Args:
            symbol: Stock code (e.g. ``"600519"``).
            start: Start date ``YYYY-MM-DD``.
            end: End date ``YYYY-MM-DD``.

        Returns:
            List of :class:`Bar` objects sorted by date ascending.
        """
        # Resolve defaults
        today = date.today().isoformat()
        effective_end = end or today
        effective_start = start or "2000-01-01"

        # Try cache first
        cached: list[dict[str, Any]] = []
        try:
            repo = self._get_repo()
            cached = await repo.get_bars(symbol, effective_start, effective_end)
        except Exception as exc:
            logger.warning("MongoDB read failed, falling back to AkShare: %s", exc)

        if cached:
            return [_dict_to_bar(d) for d in cached]

        # Fall back to AkShare
        df = await self._adapter.fetch_daily_bars(symbol, effective_start, effective_end)
        if df.empty:
            return []

        # Persist to MongoDB (best-effort)
        try:
            repo = self._get_repo()
            await repo.upsert_bars(symbol, df)
        except Exception as exc:
            logger.warning("Failed to save bars to MongoDB: %s", exc)

        bars: list[Bar] = []
        for _, row in df.iterrows():
            try:
                bars.append(
                    Bar(
                        symbol=symbol,
                        date=row["date"],
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=float(row["volume"]),
                        amount=float(row["amount"])
                        if row.get("amount") is not None
                        else None,
                    )
                )
            except Exception as exc:
                logger.debug("Skipping malformed bar row: %s", exc)
        return bars

    async def get_instruments(
        self,
        page: int = 1,
        page_size: int = 100,
        search: str | None = None,
    ) -> list[Instrument]:
        """Fetch instruments: try MongoDB first, fall back to AkShare.

        Args:
            page: 1-based page index.
            page_size: Results per page.
            search: Optional substring filter on symbol or name.

        Returns:
            List of :class:`Instrument` objects.
        """
        try:
            repo = self._get_repo()
            docs = await repo.get_instruments(page=page, page_size=page_size, search=search)
            if docs:
                return [_dict_to_instrument(d) for d in docs]
        except Exception as exc:
            logger.warning("MongoDB read failed for instruments: %s", exc)

        # Fall back to AkShare (fetch all, no pagination from AkShare)
        df = await self._adapter.fetch_instruments()
        if df.empty:
            return []

        # Persist (best-effort)
        try:
            repo = self._get_repo()
            records = df.to_dict("records")
            await repo.save_instruments(records)
        except Exception as exc:
            logger.warning("Failed to save instruments to MongoDB: %s", exc)

        instruments: list[Instrument] = []
        for _, row in df.iterrows():
            sym = str(row.get("symbol", ""))
            name = str(row.get("name", ""))
            if not sym:
                continue
            # Apply search filter locally
            if search and search.lower() not in sym.lower() and search.lower() not in name.lower():
                continue
            instruments.append(Instrument(symbol=sym, name=name))

        # Manual pagination
        start_idx = (page - 1) * page_size
        return instruments[start_idx: start_idx + page_size]

    async def sync_symbol(self, symbol: str) -> int:
        """Force-fetch data from AkShare and persist to MongoDB.

        Args:
            symbol: Stock code.

        Returns:
            Number of bars saved.
        """
        today = date.today().isoformat()
        df = await self._adapter.fetch_daily_bars(symbol, "2000-01-01", today)
        if df.empty:
            return 0
        try:
            repo = self._get_repo()
            await repo.upsert_bars(symbol, df)
        except Exception as exc:
            logger.error("sync_symbol MongoDB write failed: %s", exc)
            return 0
        return len(df)

    async def sync_all_instruments(self) -> int:
        """Fetch and persist all instrument metadata.

        Returns:
            Number of instruments saved.
        """
        df = await self._adapter.fetch_instruments()
        if df.empty:
            return 0
        records = df.to_dict("records")
        try:
            repo = self._get_repo()
            await repo.save_instruments(records)
        except Exception as exc:
            logger.error("sync_all_instruments MongoDB write failed: %s", exc)
            return 0
        return len(records)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dict_to_bar(d: dict[str, Any]) -> Bar:
    return Bar(
        symbol=d["symbol"],
        date=d["date"],
        open=float(d.get("open") or 0),
        high=float(d.get("high") or 0),
        low=float(d.get("low") or 0),
        close=float(d.get("close") or 0),
        volume=float(d.get("volume") or 0),
        amount=float(d["amount"]) if d.get("amount") is not None else None,
    )


def _dict_to_instrument(d: dict[str, Any]) -> Instrument:
    return Instrument(
        symbol=d.get("symbol", ""),
        name=d.get("name", ""),
        list_date=d.get("list_date"),
        delist_date=d.get("delist_date"),
        exchange=d.get("exchange"),
        industry=d.get("industry"),
    )
