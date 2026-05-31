"""Strategy service backed by the Strategy Abstraction Layer.

All concrete strategy interactions go through :class:`StrategyAdapter`
and :class:`StrategyRegistry` so the core system remains decoupled from
strategy internals.
"""

from __future__ import annotations

import itertools
import logging
import time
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
