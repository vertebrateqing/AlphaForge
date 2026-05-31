"""Strategy service backed by the Strategy Abstraction Layer.

All concrete strategy interactions go through :class:`StrategyAdapter`
and :class:`StrategyRegistry` so the core system remains decoupled from
strategy internals.
"""

from __future__ import annotations

import itertools
import logging
import time
import uuid
from datetime import datetime
from typing import Any, Optional

from app.strategy.adapter import StrategyAdapter
from app.strategy.base import BaseStrategy, Signal
from app.strategy.config_schema import StrategyConfig, StrategyParamSchema
from app.strategy.registry import StrategyNotFoundError, StrategyRegistry
from app.strategy.signal_generator import SignalBatch, SignalGenerator

logger = logging.getLogger(__name__)


class StrategyServiceError(Exception):
    """Base exception for strategy service operations."""

    def __init__(self, message: str, detail: Optional[dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.detail = detail or {}


class InvalidParamsError(StrategyServiceError):
    """Raised when strategy parameters fail schema validation."""


class StrategyService:
    """High-level strategy lifecycle management.

    Uses the abstraction layer so that the core system never directly
    invokes a concrete strategy method.
    """

    def __init__(self, registry: Optional[StrategyRegistry] = None) -> None:
        self._registry = registry or StrategyRegistry()
        self._adapters: dict[str, StrategyAdapter] = {}
        self._signal_generator = SignalGenerator()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def list_strategies(self) -> list[dict[str, Any]]:
        """List all registered strategies with metadata."""
        return [meta.model_dump() for meta in self._registry.list_all()]

    def get_strategy(self, name: str) -> dict[str, Any]:
        """Retrieve metadata for a single strategy.

        Raises:
            StrategyNotFoundError: if the strategy is not registered.
        """
        # get() raises StrategyNotFoundError if missing
        cls = self._registry.get(name)
        params_schema: list[StrategyParamSchema] = []
        try:
            params_schema = cls.get_param_schema()
        except Exception:
            pass
        return {
            "strategy_id": name,
            "name": name,
            "params_schema": [p.model_dump() for p in params_schema],
        }

    def create_strategy(self, config: StrategyConfig) -> StrategyAdapter:
        """Validate config, instantiate strategy, and wrap it in an adapter.

        Raises:
            StrategyNotFoundError: if the strategy_id is unknown.
            InvalidParamsError: if parameters fail schema validation.
        """
        strategy_class = self._registry.get(config.strategy_id)

        # Validate params against schema
        params_schema: list[StrategyParamSchema] = []
        try:
            params_schema = strategy_class.get_param_schema()
        except Exception:
            pass

        try:
            validated_params = config.validate_against_schema(params_schema)
        except ValueError as exc:
            raise InvalidParamsError(str(exc), detail={"params": config.params}) from exc

        instance = strategy_class()
        if validated_params:
            instance.set_params(validated_params)

        adapter = StrategyAdapter(strategy=instance, config=config)
        self._adapters[config.strategy_id] = adapter
        self._signal_generator.add_adapter(adapter)
        logger.info("Created strategy adapter for '%s'", config.strategy_id)
        return adapter

    def execute_strategy(
        self, name: str, context: Any, bar: Any
    ) -> Optional[Signal]:
        """Execute a single strategy through its adapter.

        Returns ``None`` on error or when the strategy does not trigger.
        """
        adapter = self._adapters.get(name)
        if adapter is None:
            # Auto-create with default config if not yet instantiated
            config = StrategyConfig(strategy_id=name, name=name)
            adapter = self.create_strategy(config)
        return adapter.execute(context, bar)

    def generate_signals(self, context: Any, bar: Any) -> SignalBatch:
        """Run all registered adapters and return a processed batch."""
        return self._signal_generator.generate(context, bar)

    # ------------------------------------------------------------------
    # Parameter optimisation
    # ------------------------------------------------------------------

    def optimize_params(
        self,
        name: str,
        data: list[Any],
        method: str = "grid",
        metric_fn: Optional[Any] = None,
        param_grid: Optional[dict[str, list[Any]]] = None,
    ) -> dict[str, Any]:
        """Run parameter optimisation for a strategy.

        Args:
            name: Registered strategy ID.
            data: List of (context, bar) tuples or bar objects to evaluate.
            method: ``"grid"`` for grid search (default).
            metric_fn: Callable taking a list of signals and returning a float.
            param_grid: Mapping of param name to list of values to try.

        Returns:
            Dictionary with ``best_params``, ``best_score``, and ``results``.
        """
        strategy_class = self._registry.get(name)
        params_schema = []
        try:
            params_schema = strategy_class.get_param_schema()
        except Exception:
            pass

        if param_grid is None:
            param_grid = self._build_default_grid(params_schema)

        if not param_grid:
            raise StrategyServiceError(
                f"No parameter grid available for strategy '{name}'"
            )

        keys = list(param_grid.keys())
        values = [param_grid[k] for k in keys]
        results: list[dict[str, Any]] = []
        best_score: float = float("-inf")
        best_params: dict[str, Any] = {}

        start_time = time.perf_counter()
        for combo in itertools.product(*values):
            params = dict(zip(keys, combo))
            try:
                score = self._evaluate_params(strategy_class, params, data, metric_fn)
                results.append({"params": params, "score": score})
                if score > best_score:
                    best_score = score
                    best_params = params
            except Exception as exc:
                logger.warning("Param combo %s failed: %s", params, exc)
                results.append({"params": params, "score": None, "error": str(exc)})

        elapsed = time.perf_counter() - start_time
        return {
            "strategy_id": name,
            "method": method,
            "best_params": best_params,
            "best_score": best_score,
            "results": results,
            "elapsed_seconds": elapsed,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_default_grid(
        params_schema: list[StrategyParamSchema],
    ) -> dict[str, list[Any]]:
        """Build a minimal grid from schema defaults (single point each)."""
        grid: dict[str, list[Any]] = {}
        for p in params_schema:
            if p.param_type in ("int", "float") and p.min is not None and p.max is not None:
                # Three-point grid: min, default, max
                grid[p.name] = [p.min, p.default, p.max]
            elif p.param_type == "choice" and p.choices:
                grid[p.name] = p.choices
            else:
                grid[p.name] = [p.default]
        return grid

    @staticmethod
    def _evaluate_params(
        strategy_class: type[BaseStrategy],
        params: dict[str, Any],
        data: list[Any],
        metric_fn: Optional[Any],
    ) -> float:
        """Instantiate strategy with *params*, run over *data*, return score."""
        instance = strategy_class()
        instance.set_params(params)
        # Use a generous timeout for optimisation runs
        from app.strategy.config_schema import StrategyConfig

        config = StrategyConfig(strategy_id=instance.name, name=instance.name, timeout_seconds=30.0)
        adapter = StrategyAdapter(strategy=instance, config=config)
        adapter._safe_init(None)  # type: ignore[arg-type]

        signals: list[Signal] = []
        for item in data:
            if isinstance(item, tuple) and len(item) == 2:
                ctx, bar = item
            else:
                ctx, bar = None, item
            sig = adapter.execute(ctx, bar)
            if sig is not None:
                signals.append(sig)

        if metric_fn is not None:
            return float(metric_fn(signals))
        # Default metric: raw signal count
        return float(len(signals))

    # ------------------------------------------------------------------
    # MongoDB-backed config persistence
    # ------------------------------------------------------------------

    def _get_db(self) -> Any:
        from app.core.database import get_mongo_db
        return get_mongo_db()

    async def create_strategy_config(
        self, data: Any
    ) -> Any:
        """Persist a strategy configuration to MongoDB.

        Args:
            data: :class:`StrategyConfigCreate` pydantic model.

        Returns:
            :class:`StrategyConfigOut`.
        """
        from app.schemas.strategy import StrategyConfigOut

        config_id = str(uuid.uuid4())
        now = datetime.utcnow()
        doc: dict[str, Any] = {
            "config_id": config_id,
            "strategy_name": data.strategy_name,
            "config_name": data.config_name,
            "params": data.params,
            "description": data.description,
            "tags": data.tags,
            "created_at": now.isoformat(),
            "updated_at": None,
        }
        try:
            db = self._get_db()
            await db["strategy_configs"].insert_one(doc)
        except Exception as exc:
            logger.warning("Failed to save strategy config to MongoDB: %s", exc)

        return StrategyConfigOut(
            config_id=config_id,
            strategy_name=data.strategy_name,
            config_name=data.config_name,
            params=data.params,
            description=data.description,
            tags=data.tags,
            created_at=now,
        )

    async def list_strategy_configs(self) -> list[Any]:
        """List all saved strategy configurations."""
        from app.schemas.strategy import StrategyConfigOut

        try:
            db = self._get_db()
            cursor = db["strategy_configs"].find({}, {"_id": 0}).sort("created_at", -1)
            docs = await cursor.to_list(length=None)
            result = []
            for d in docs:
                result.append(
                    StrategyConfigOut(
                        config_id=d["config_id"],
                        strategy_name=d["strategy_name"],
                        config_name=d["config_name"],
                        params=d.get("params", {}),
                        description=d.get("description"),
                        tags=d.get("tags", []),
                        created_at=d.get("created_at", datetime.utcnow()),
                        updated_at=d.get("updated_at"),
                    )
                )
            return result
        except Exception as exc:
            logger.error("list_strategy_configs failed: %s", exc)
            return []

    async def update_strategy_config(
        self, config_id: str, data: dict[str, Any]
    ) -> Any:
        """Update a saved strategy configuration."""
        from app.schemas.strategy import StrategyConfigOut

        now = datetime.utcnow()
        data["updated_at"] = now.isoformat()
        try:
            db = self._get_db()
            await db["strategy_configs"].update_one(
                {"config_id": config_id}, {"$set": data}
            )
            doc = await db["strategy_configs"].find_one(
                {"config_id": config_id}, {"_id": 0}
            )
            if doc:
                return StrategyConfigOut(
                    config_id=doc["config_id"],
                    strategy_name=doc["strategy_name"],
                    config_name=doc["config_name"],
                    params=doc.get("params", {}),
                    description=doc.get("description"),
                    tags=doc.get("tags", []),
                    created_at=doc.get("created_at", now),
                    updated_at=doc.get("updated_at"),
                )
        except Exception as exc:
            logger.error("update_strategy_config failed: %s", exc)
        return None

    async def delete_strategy_config(self, config_id: str) -> bool:
        """Delete a saved strategy configuration."""
        try:
            db = self._get_db()
            result = await db["strategy_configs"].delete_one({"config_id": config_id})
            return result.deleted_count > 0
        except Exception as exc:
            logger.error("delete_strategy_config failed: %s", exc)
            return False

    async def run_grid_search(
        self,
        strategy_name: str,
        param_grid: dict[str, list[Any]],
        backtest_config: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Run grid search over parameter combinations, return ranked results.

        Args:
            strategy_name: Registered strategy ID.
            param_grid: Mapping of param name -> list of values.
            backtest_config: Backtest configuration dict (start_date, end_date, etc.).

        Returns:
            List of results sorted by Sharpe ratio descending.
        """
        from app.schemas.backtest import BacktestRunCreate
        from app.services.backtest_service import BacktestService

        backtest_svc = BacktestService()
        keys = list(param_grid.keys())
        results: list[dict[str, Any]] = []

        for combo in itertools.product(*[param_grid[k] for k in keys]):
            params = dict(zip(keys, combo))
            try:
                run_config = BacktestRunCreate(
                    strategy_name=strategy_name,
                    strategy_params=params,
                    **{k: v for k, v in backtest_config.items() if k not in ("strategy_name", "strategy_params")},
                )
                run_result = await self._execute_sync(run_config)
                results.append(
                    {
                        "params": params,
                        "metrics": run_result,
                        "sharpe": run_result.get("sharpe_ratio", 0.0) if isinstance(run_result, dict) else 0.0,
                    }
                )
            except Exception as exc:
                logger.warning("Grid search combo %s failed: %s", params, exc)
                results.append({"params": params, "metrics": {}, "error": str(exc), "sharpe": -999.0})

        results.sort(key=lambda x: x.get("sharpe", -999.0), reverse=True)
        return results

    async def _execute_sync(self, run_config: Any) -> dict[str, Any]:
        """Run a backtest synchronously and return metrics."""
        import pandas as pd
        from app.backtest.engine import BacktestConfig, BacktestEngine
        from app.services.data_service import DataService

        data_svc = DataService()
        universe = run_config.universe or ["600519", "000001"]
        bars_data: dict[str, pd.DataFrame] = {}
        for sym in universe:
            bars = await data_svc.get_bars(sym, str(run_config.start_date), str(run_config.end_date))
            if bars:
                bars_data[sym] = pd.DataFrame([b.model_dump() for b in bars])

        if not bars_data:
            return {}

        config = BacktestConfig(
            strategy_name=run_config.strategy_name,
            strategy_params=run_config.strategy_params or {},
            universe=universe,
            start_date=str(run_config.start_date),
            end_date=str(run_config.end_date),
            initial_capital=run_config.initial_capital,
            commission_rate=run_config.commission_rate,
            slippage=run_config.slippage,
        )
        engine = BacktestEngine(bars_data)
        result = engine.run(config)
        return result.metrics
