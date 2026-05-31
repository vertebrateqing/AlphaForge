"""StrategyAdapter — isolates the core system from concrete strategy implementations.

The adapter wraps any :class:`BaseStrategy` and is the **only** object the
core system (backtest engine, portfolio service, trading service) is allowed
to call directly.  It normalises outputs, catches exceptions, enforces a
configurable execution timeout, and records latency / success metrics.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from app.strategy.base import BaseStrategy, Signal
from app.strategy.config_schema import StrategyConfig, StrategyMetadata

logger = logging.getLogger(__name__)


@dataclass
class ExecutionMetrics:
    """Runtime execution metrics for a wrapped strategy."""

    total_calls: int = 0
    success_count: int = 0
    failure_count: int = 0
    timeout_count: int = 0
    total_latency_ms: float = 0.0
    last_latency_ms: float = 0.0
    last_error: Optional[str] = None


class StrategyAdapter:
    """Wrapper that isolates the core system from a :class:`BaseStrategy`."""

    def __init__(self, strategy: BaseStrategy, config: StrategyConfig) -> None:
        self._strategy = strategy
        self._config = config
        self._metrics = ExecutionMetrics()
        self._lock = threading.Lock()
        self._init_called = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute(self, context: Any, bar: Any) -> Optional[Signal]:
        """Run the wrapped strategy with error isolation and timeout.

        Returns a normalised :class:`Signal` or ``None`` if the strategy
        does not trigger, raises an exception, or exceeds the timeout.
        """
        start = time.perf_counter()
        signal: Optional[Signal] = None

        try:
            if not self._init_called:
                self._safe_init(context)

            signal = self._run_with_timeout(context, bar)
            signal = self._normalise(signal)

            with self._lock:
                self._metrics.success_count += 1

        except Exception as exc:  # noqa: BLE001
            err_msg = f"[{self.name}] execution error: {type(exc).__name__}: {exc}"
            logger.exception(err_msg)
            with self._lock:
                self._metrics.failure_count += 1
                self._metrics.last_error = err_msg
            signal = None

        finally:
            latency_ms = (time.perf_counter() - start) * 1000
            with self._lock:
                self._metrics.total_calls += 1
                self._metrics.total_latency_ms += latency_ms
                self._metrics.last_latency_ms = latency_ms

        return signal

    @property
    def metadata(self) -> StrategyMetadata:
        """Return static metadata for the wrapped strategy."""
        params_schema: list[Any] = []
        try:
            params_schema = self._strategy.__class__.get_param_schema()
        except Exception:
            pass

        return StrategyMetadata(
            strategy_id=self._strategy.name,
            name=self._strategy.name,
            description=getattr(self._strategy, "__doc__", "") or "",
            source="built_in",
            params_schema=params_schema,
        )

    @property
    def name(self) -> str:
        return self._strategy.name

    @property
    def metrics(self) -> ExecutionMetrics:
        with self._lock:
            # Return a shallow copy so callers cannot mutate internals.
            return ExecutionMetrics(
                total_calls=self._metrics.total_calls,
                success_count=self._metrics.success_count,
                failure_count=self._metrics.failure_count,
                timeout_count=self._metrics.timeout_count,
                total_latency_ms=self._metrics.total_latency_ms,
                last_latency_ms=self._metrics.last_latency_ms,
                last_error=self._metrics.last_error,
            )

    def reset_metrics(self) -> None:
        with self._lock:
            self._metrics = ExecutionMetrics()

    def clear_last_error(self) -> None:
        with self._lock:
            self._metrics.last_error = None

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _safe_init(self, context: Any) -> None:
        try:
            self._strategy.on_init(context)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[%s] on_init raised %s: %s", self.name, type(exc).__name__, exc
            )
        finally:
            self._init_called = True

    def _run_with_timeout(self, context: Any, bar: Any) -> Optional[Signal]:
        timeout = self._config.timeout_seconds
        result: list[Optional[Signal]] = [None]
        exception_raised: list[Optional[Exception]] = [None]

        def _target() -> None:
            try:
                result[0] = self._strategy.on_bar(context, bar)
            except Exception as exc:  # noqa: BLE001
                exception_raised[0] = exc

        thread = threading.Thread(target=_target, daemon=True)
        thread.start()
        thread.join(timeout)

        if thread.is_alive():
            with self._lock:
                self._metrics.timeout_count += 1
            raise TimeoutError(
                f"Strategy '{self.name}' exceeded timeout of {timeout}s"
            )

        if exception_raised[0] is not None:
            raise exception_raised[0]

        return result[0]

    @staticmethod
    def _normalise(signal: Optional[Signal]) -> Optional[Signal]:
        if signal is None:
            return None
        # Ensure frozen dataclass semantics and valid ranges are already
        # enforced by Signal.__post_init__, but we double-check here in
        # case a buggy strategy bypassed the constructor.
        if not isinstance(signal, Signal):
            logger.warning(
                "Strategy returned non-Signal object: %s", type(signal).__name__
            )
            return None
        return signal
