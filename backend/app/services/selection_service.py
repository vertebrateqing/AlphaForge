"""Selection service: facade between API and core selection modules."""

from __future__ import annotations

import logging
import uuid
from datetime import date, datetime
from typing import Any

import pandas as pd

from app.core.database import get_mongo_db
from app.research.factor_store import FactorStore
from app.schemas.selection import (
    FilterConfig,
    ScoreConfig,
    SelectionConfig,
    SelectionConfigDoc,
    SelectionResult,
    SelectionRunRequest,
)
from app.selection.filter import StockFilter
from app.selection.scorer import StockScorer
from app.selection.selector import StockSelector

logger = logging.getLogger(__name__)

SELECTION_CONFIGS_COLLECTION = "selection_configs"


def _get_db() -> Any:
    try:
        return get_mongo_db()
    except Exception:
        return None


def _build_selector() -> StockSelector:
    db = _get_db()
    factor_store = FactorStore(db)
    return StockSelector(
        filter_=StockFilter(),
        scorer=StockScorer(factor_store=factor_store),
    )


class SelectionService:
    """High-level facade for the stock selection subsystem."""

    def __init__(self) -> None:
        self._selector = _build_selector()
        # In-memory config store (fallback if MongoDB is unavailable)
        self._configs: dict[str, SelectionConfigDoc] = {}

    async def run_selection(self, req: SelectionRunRequest) -> SelectionResult:
        """Execute the full selection pipeline synchronously.

        Args:
            req: SelectionRunRequest with universe, config, and date.

        Returns:
            SelectionResult with ranked stocks.
        """
        as_of_date = req.as_of_date or date.today().isoformat()

        # Build minimal bars from universe — in production DataService provides
        # real OHLCV; here we produce empty DataFrames so the pipeline works
        # without live market data connectivity.
        bars: dict[str, pd.DataFrame] = {}
        for sym in req.universe:
            try:
                from app.services.data_service import DataService  # lazy import
                data_svc = DataService()
                bar_list = await data_svc.get_bars(sym)
                if bar_list:
                    bars[sym] = pd.DataFrame([b.model_dump() for b in bar_list])
                else:
                    bars[sym] = pd.DataFrame()
            except Exception as exc:
                logger.debug("No bars for %s: %s", sym, exc)
                bars[sym] = pd.DataFrame()

        result = await self._selector.select(
            universe=req.universe,
            bars=bars,
            config=req.config,
            as_of_date=as_of_date,
        )
        return result

    async def list_configs(self) -> list[SelectionConfigDoc]:
        """List all persisted selection configs."""
        db = _get_db()
        if db is not None:
            try:
                cursor = db[SELECTION_CONFIGS_COLLECTION].find({}, {"_id": 0})
                docs = await cursor.to_list(length=200)
                return [SelectionConfigDoc(**d) for d in docs]
            except Exception as exc:
                logger.warning("Failed to list configs from MongoDB: %s", exc)
        return list(self._configs.values())

    async def create_config(self, config_doc: SelectionConfigDoc) -> SelectionConfigDoc:
        """Persist a new selection config."""
        if not config_doc.config_id:
            config_doc = config_doc.model_copy(update={"config_id": str(uuid.uuid4())})

        self._configs[config_doc.config_id] = config_doc

        db = _get_db()
        if db is not None:
            try:
                await db[SELECTION_CONFIGS_COLLECTION].insert_one(config_doc.model_dump())
            except Exception as exc:
                logger.warning("Failed to persist config to MongoDB: %s", exc)

        return config_doc

    async def delete_config(self, config_id: str) -> bool:
        """Delete a selection config by ID. Returns True if found."""
        found = config_id in self._configs
        self._configs.pop(config_id, None)

        db = _get_db()
        if db is not None:
            try:
                result = await db[SELECTION_CONFIGS_COLLECTION].delete_one(
                    {"config_id": config_id}
                )
                if result.deleted_count > 0:
                    found = True
            except Exception as exc:
                logger.warning("Failed to delete config from MongoDB: %s", exc)

        return found
