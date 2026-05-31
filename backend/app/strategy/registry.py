"""Dynamic strategy registry with thread-safe operations.

The :class:`StrategyRegistry` is a singleton that holds all
:class:`BaseStrategy` subclasses known to the system.  It supports
built-in auto-discovery, dynamic module loading, and (stub) hot-reload.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import pkgutil
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

from app.strategy.base import BaseStrategy
from app.strategy.config_schema import StrategyMetadata, StrategyParamSchema

logger = logging.getLogger(__name__)


@dataclass
class RegistryEntry:
    """Internal registry record."""

    strategy_class: type[BaseStrategy]
    meta: StrategyMetadata


class StrategyNotFoundError(KeyError):
    """Raised when a requested strategy is not registered."""

    def __init__(self, strategy_id: str) -> None:
        super().__init__(f"Strategy '{strategy_id}' not found in registry.")


class StrategyRegistry:
    """Thread-safe singleton registry for :class:`BaseStrategy` subclasses."""

    _instance: Optional["StrategyRegistry"] = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls) -> "StrategyRegistry":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._registry: dict[str, RegistryEntry] = {}
                    cls._instance._registry_lock = threading.RLock()
        return cls._instance

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register(
        self,
        strategy_class: type[BaseStrategy],
        strategy_id: str | None = None,
        source: str = "built_in",
    ) -> str:
        """Register a strategy class.

        Returns the assigned *strategy_id*.
        """
        if not issubclass(strategy_class, BaseStrategy):
            raise TypeError(
                f"Class {strategy_class.__name__} does not inherit from BaseStrategy"
            )

        # Validate that name property is implemented (not abstract)
        try:
            # Instantiate with no args to read the name property.
            # Some strategies may require init args; catch and skip.
            instance = strategy_class()
            name = instance.name
        except Exception:
            name = strategy_id or strategy_class.__name__

        if not name:
            raise ValueError(
                f"Strategy {strategy_class.__name__} has an empty name"
            )

        sid = strategy_id or name

        # Build metadata
        params_schema: list[StrategyParamSchema] = []
        try:
            params_schema = strategy_class.get_param_schema()
        except Exception as exc:
            logger.debug(
                "[%s] get_param_schema() not available: %s", sid, exc
            )

        meta = StrategyMetadata(
            strategy_id=sid,
            name=name,
            description=strategy_class.__doc__ or "",
            source=source,  # type: ignore[arg-type]
            params_schema=params_schema,
        )

        with self._registry_lock:
            self._registry[sid] = RegistryEntry(
                strategy_class=strategy_class, meta=meta
            )

        logger.info("Registered strategy '%s' (%s)", sid, strategy_class.__name__)
        return sid

    def unregister(self, strategy_id: str) -> None:
        """Remove a strategy from the registry."""
        with self._registry_lock:
            if strategy_id not in self._registry:
                raise StrategyNotFoundError(strategy_id)
            del self._registry[strategy_id]
        logger.info("Unregistered strategy '%s'", strategy_id)

    def get(self, strategy_id: str) -> type[BaseStrategy]:
        """Retrieve a strategy class by ID."""
        with self._registry_lock:
            entry = self._registry.get(strategy_id)
        if entry is None:
            raise StrategyNotFoundError(strategy_id)
        return entry.strategy_class

    def instantiate(
        self,
        strategy_id: str,
        params: Optional[dict[str, Any]] = None,
    ) -> BaseStrategy:
        """Instantiate a strategy with optional parameters."""
        cls = self.get(strategy_id)
        instance = cls()
        if params:
            instance.set_params(params)
        return instance

    def list_all(self, source: str | None = None) -> list[StrategyMetadata]:
        """List metadata for all registered strategies."""
        with self._registry_lock:
            entries = list(self._registry.values())
        result = [e.meta for e in entries]
        if source is not None:
            result = [m for m in result if m.source == source]
        return result

    def load_from_module(self, module_path: str) -> list[str]:
        """Dynamically import a module or package and register all BaseStrategy subclasses.

        If *module_path* is a package, all direct submodules are scanned as well.
        Returns the list of strategy IDs that were registered.
        """
        try:
            mod = importlib.import_module(module_path)
        except ImportError as exc:
            logger.error("Failed to import module '%s': %s", module_path, exc)
            return []

        registered: list[str] = []
        modules_to_scan: list[Any] = [mod]

        # If the imported target is a package, also scan its submodules.
        if hasattr(mod, "__path__"):
            prefix = mod.__name__ + "."
            for _finder, name, _ispkg in pkgutil.iter_modules(mod.__path__, prefix):
                try:
                    submod = importlib.import_module(name)
                    modules_to_scan.append(submod)
                except ImportError as exc:
                    logger.error("Failed to import submodule '%s': %s", name, exc)

        for m in modules_to_scan:
            for _name, obj in inspect.getmembers(m, inspect.isclass):
                if issubclass(obj, BaseStrategy) and obj is not BaseStrategy:
                    try:
                        sid = self.register(obj, source="user_uploaded")
                        registered.append(sid)
                    except Exception as exc:
                        logger.warning(
                            "Failed to register %s from %s: %s",
                            obj.__name__,
                            getattr(m, "__name__", module_path),
                            exc,
                        )
        return registered

    def load_builtin(self) -> list[str]:
        """Auto-register all strategies in ``app.strategy.examples``."""
        import app.strategy.examples as examples_pkg

        registered: list[str] = []
        prefix = examples_pkg.__name__ + "."
        for _finder, name, _ispkg in pkgutil.iter_modules(
            examples_pkg.__path__, prefix
        ):
            try:
                mod = importlib.import_module(name)
            except ImportError as exc:
                logger.error("Failed to import built-in module '%s': %s", name, exc)
                continue

            for _n, obj in inspect.getmembers(mod, inspect.isclass):
                if issubclass(obj, BaseStrategy) and obj is not BaseStrategy:
                    try:
                        sid = self.register(obj, source="built_in")
                        registered.append(sid)
                    except Exception as exc:
                        logger.warning(
                            "Failed to register built-in %s: %s", obj.__name__, exc
                        )
        return registered

    def reload(self, strategy_id: str) -> None:
        """Stub for hot-reload support.

        In a production implementation this would watch the source file
        via ``watchdog``, re-import the module, and re-register the class.
        """
        logger.info("Hot-reload stub called for '%s'", strategy_id)
