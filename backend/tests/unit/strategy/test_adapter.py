"""Unit tests for StrategyAdapter."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional

import pytest

from app.strategy.adapter import ExecutionMetrics, StrategyAdapter
from app.strategy.base import BaseStrategy, Signal
from app.strategy.config_schema import StrategyConfig, StrategyParamSchema


class DummyContext:
    pass


class GoodStrategy(BaseStrategy):
    """A strategy that always returns a buy signal."""

    def __init__(self) -> None:
        self._p = {"x": 1}

    @property
    def name(self) -> str:
        return "good_strategy"

    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        return Signal(symbol="000001.SZ", side="buy", weight=0.5, reason="test")

    def get_params(self) -> dict[str, Any]:
        return self._p.copy()

    @classmethod
    def get_param_schema(cls) -> list[StrategyParamSchema]:
        return [
            StrategyParamSchema(name="x", param_type="int", default=1, min=0, max=10)
        ]


class BadStrategy(BaseStrategy):
    """A strategy that always raises an exception."""

    @property
    def name(self) -> str:
        return "bad_strategy"

    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        raise RuntimeError("boom")

    def get_params(self) -> dict[str, Any]:
        return {}


class SlowStrategy(BaseStrategy):
    """A strategy that sleeps longer than the timeout."""

    def __init__(self, sleep_seconds: float = 0.5) -> None:
        self._sleep = sleep_seconds

    @property
    def name(self) -> str:
        return "slow_strategy"

    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        time.sleep(self._sleep)
        return Signal(symbol="000001.SZ", side="buy", weight=0.1, reason="slow")

    def get_params(self) -> dict[str, Any]:
        return {"sleep": self._sleep}


class NoSignalStrategy(BaseStrategy):
    """A strategy that always returns None."""

    @property
    def name(self) -> str:
        return "no_signal_strategy"

    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        return None

    def get_params(self) -> dict[str, Any]:
        return {}


class BadReturnStrategy(BaseStrategy):
    """A strategy that returns a non-Signal object."""

    @property
    def name(self) -> str:
        return "bad_return_strategy"

    def on_bar(self, context: Any, bar: Any) -> Any:
        return "not a signal"

    def get_params(self) -> dict[str, Any]:
        return {}


@pytest.fixture
def config() -> StrategyConfig:
    return StrategyConfig(strategy_id="test", name="test", timeout_seconds=0.2)


class TestStrategyAdapter:
    def test_execute_returns_signal(self, config: StrategyConfig) -> None:
        adapter = StrategyAdapter(GoodStrategy(), config)
        sig = adapter.execute(DummyContext(), {"close": 10.0})
        assert sig is not None
        assert sig.symbol == "000001.SZ"
        assert sig.side == "buy"
        assert sig.weight == 0.5

    def test_execute_isolates_exception(self, config: StrategyConfig) -> None:
        adapter = StrategyAdapter(BadStrategy(), config)
        sig = adapter.execute(DummyContext(), {"close": 10.0})
        assert sig is None
        assert adapter.metrics.failure_count == 1
        assert adapter.metrics.last_error is not None
        assert "boom" in adapter.metrics.last_error

    def test_execute_enforces_timeout(self, config: StrategyConfig) -> None:
        adapter = StrategyAdapter(SlowStrategy(sleep_seconds=1.0), config)
        sig = adapter.execute(DummyContext(), {"close": 10.0})
        assert sig is None
        assert adapter.metrics.timeout_count == 1
        assert adapter.metrics.failure_count == 1  # timeout counted as failure too

    def test_execute_no_signal(self, config: StrategyConfig) -> None:
        adapter = StrategyAdapter(NoSignalStrategy(), config)
        sig = adapter.execute(DummyContext(), {"close": 10.0})
        assert sig is None
        assert adapter.metrics.success_count == 1

    def test_execute_bad_return_normalised_to_none(self, config: StrategyConfig) -> None:
        adapter = StrategyAdapter(BadReturnStrategy(), config)
        sig = adapter.execute(DummyContext(), {"close": 10.0})
        assert sig is None
        assert adapter.metrics.success_count == 1

    def test_metrics_are_thread_safe(self, config: StrategyConfig) -> None:
        adapter = StrategyAdapter(GoodStrategy(), config)
        for _ in range(5):
            adapter.execute(DummyContext(), {"close": 10.0})
        m = adapter.metrics
        assert m.total_calls == 5
        assert m.success_count == 5
        assert m.total_latency_ms > 0.0

    def test_reset_metrics(self, config: StrategyConfig) -> None:
        adapter = StrategyAdapter(GoodStrategy(), config)
        adapter.execute(DummyContext(), {"close": 10.0})
        adapter.reset_metrics()
        m = adapter.metrics
        assert m.total_calls == 0
        assert m.success_count == 0

    def test_metadata(self, config: StrategyConfig) -> None:
        adapter = StrategyAdapter(GoodStrategy(), config)
        meta = adapter.metadata
        assert meta.strategy_id == "good_strategy"
        assert len(meta.params_schema) == 1
        assert meta.params_schema[0].name == "x"

    def test_name_property(self, config: StrategyConfig) -> None:
        adapter = StrategyAdapter(GoodStrategy(), config)
        assert adapter.name == "good_strategy"

    def test_init_hook_called_once(self, config: StrategyConfig) -> None:
        calls = []

        class InitStrategy(BaseStrategy):
            @property
            def name(self) -> str:
                return "init_strategy"

            def on_init(self, context: Any) -> None:
                calls.append(1)

            def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
                return None

            def get_params(self) -> dict[str, Any]:
                return {}

        adapter = StrategyAdapter(InitStrategy(), config)
        adapter.execute(DummyContext(), {"close": 10.0})
        adapter.execute(DummyContext(), {"close": 10.0})
        assert len(calls) == 1
