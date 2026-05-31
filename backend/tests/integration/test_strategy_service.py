"""Integration tests for StrategyService using the abstraction layer."""

from __future__ import annotations

from typing import Any, Optional

import pytest

from app.services.strategy_service import (
    InvalidParamsError,
    StrategyService,
    StrategyServiceError,
)
from app.strategy.base import BaseStrategy, Signal
from app.strategy.config_schema import StrategyConfig, StrategyParamSchema
from app.strategy.registry import StrategyNotFoundError, StrategyRegistry


class DummyStrategy(BaseStrategy):
    """A simple strategy for integration testing."""

    def __init__(self) -> None:
        self.threshold: float = 0.5

    @property
    def name(self) -> str:
        return "dummy"

    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        close = float(bar["close"])
        if close > self.threshold:
            return Signal(
                symbol="000001.SZ",
                side="buy",
                weight=0.5,
                reason=f"close {close} > threshold {self.threshold}",
            )
        return None

    def get_params(self) -> dict[str, Any]:
        return {"threshold": self.threshold}

    @classmethod
    def get_param_schema(cls) -> list[StrategyParamSchema]:
        return [
            StrategyParamSchema(
                name="threshold",
                param_type="float",
                default=0.5,
                min=0.0,
                max=1.0,
                description="Trigger threshold",
            )
        ]


class BadParamStrategy(BaseStrategy):
    """Strategy that validates params strictly."""

    def __init__(self) -> None:
        self.factor: int = 2

    @property
    def name(self) -> str:
        return "bad_param"

    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        return None

    def get_params(self) -> dict[str, Any]:
        return {"factor": self.factor}

    def set_params(self, params: dict[str, Any]) -> None:
        if "factor" in params and params["factor"] <= 0:
            raise ValueError("factor must be positive")
        super().set_params(params)

    @classmethod
    def get_param_schema(cls) -> list[StrategyParamSchema]:
        return [
            StrategyParamSchema(
                name="factor",
                param_type="int",
                default=2,
                min=1,
                max=10,
                description="Multiplicative factor",
            )
        ]


@pytest.fixture(autouse=True)
def fresh_registry() -> None:
    reg = StrategyRegistry()
    reg._registry.clear()


@pytest.fixture
def service() -> StrategyService:
    reg = StrategyRegistry()
    reg.register(DummyStrategy)
    reg.register(BadParamStrategy)
    return StrategyService(registry=reg)


class TestStrategyServiceLifecycle:
    def test_list_strategies(self, service: StrategyService) -> None:
        strategies = service.list_strategies()
        ids = {s["strategy_id"] for s in strategies}
        assert ids >= {"dummy", "bad_param"}

    def test_get_strategy(self, service: StrategyService) -> None:
        info = service.get_strategy("dummy")
        assert info["strategy_id"] == "dummy"
        assert len(info["params_schema"]) == 1
        assert info["params_schema"][0]["name"] == "threshold"

    def test_get_strategy_not_found(self, service: StrategyService) -> None:
        with pytest.raises(StrategyNotFoundError):
            service.get_strategy("nonexistent")

    def test_create_strategy(self, service: StrategyService) -> None:
        config = StrategyConfig(strategy_id="dummy", name="My Dummy", params={"threshold": 0.8})
        adapter = service.create_strategy(config)
        assert adapter.name == "dummy"
        assert adapter._strategy.get_params()["threshold"] == 0.8

    def test_create_strategy_invalid_params(self, service: StrategyService) -> None:
        config = StrategyConfig(
            strategy_id="dummy", name="My Dummy", params={"threshold": 1.5}
        )
        with pytest.raises(InvalidParamsError):
            service.create_strategy(config)

    def test_execute_strategy(self, service: StrategyService) -> None:
        sig = service.execute_strategy("dummy", context=None, bar={"close": 0.9})
        assert sig is not None
        assert sig.symbol == "000001.SZ"
        assert sig.side == "buy"

    def test_execute_strategy_no_signal(self, service: StrategyService) -> None:
        sig = service.execute_strategy("dummy", context=None, bar={"close": 0.1})
        assert sig is None

    def test_generate_signals(self, service: StrategyService) -> None:
        service.create_strategy(
            StrategyConfig(strategy_id="dummy", name="d1", params={"threshold": 0.3})
        )
        batch = service.generate_signals(context=None, bar={"close": 0.9})
        assert len(batch.signals) == 1
        assert batch.strategies_enabled == 1

    def test_generate_signals_with_errors(self, service: StrategyService) -> None:
        # Create and register a strategy that always raises, then add it to the generator
        class CrashStrategy(BaseStrategy):
            @property
            def name(self) -> str:
                return "crash"

            def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
                raise KeyError("missing close")

            def get_params(self) -> dict[str, Any]:
                return {}

        reg = StrategyRegistry()
        reg.register(CrashStrategy)
        svc = StrategyService(registry=reg)
        svc.create_strategy(StrategyConfig(strategy_id="crash", name="crash"))
        batch = svc.generate_signals(context=None, bar={})
        # CrashStrategy raises KeyError, but SignalGenerator isolates it
        assert batch.signals == []
        assert len(batch.errors) == 1
        assert "KeyError" in batch.errors[0]


class TestStrategyServiceOptimization:
    def test_optimize_params_grid(self, service: StrategyService) -> None:
        data = [
            (None, {"close": 0.1}),
            (None, {"close": 0.6}),
            (None, {"close": 0.9}),
        ]
        result = service.optimize_params(
            "dummy",
            data=data,
            method="grid",
            param_grid={"threshold": [0.0, 0.5, 1.0]},
        )
        assert result["strategy_id"] == "dummy"
        assert result["method"] == "grid"
        assert "best_params" in result
        assert "best_score" in result
        assert len(result["results"]) == 3
        assert result["elapsed_seconds"] >= 0.0

    def test_optimize_params_default_grid(self, service: StrategyService) -> None:
        data = [
            (None, {"close": 0.1}),
            (None, {"close": 0.6}),
        ]
        result = service.optimize_params("dummy", data=data)
        assert result["best_params"] is not None

    def test_optimize_params_no_grid_raises(self, service: StrategyService) -> None:
        # Register a strategy with no schema so default grid is empty
        class NoSchemaStrategy(BaseStrategy):
            @property
            def name(self) -> str:
                return "no_schema"

            def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
                return None

            def get_params(self) -> dict[str, Any]:
                return {}

        reg = StrategyRegistry()
        reg.register(NoSchemaStrategy)
        svc = StrategyService(registry=reg)
        with pytest.raises(StrategyServiceError, match="No parameter grid"):
            svc.optimize_params("no_schema", data=[])

    def test_optimize_params_with_custom_metric(self, service: StrategyService) -> None:
        data = [
            (None, {"close": 0.9}),
            (None, {"close": 0.95}),
        ]

        def metric_fn(signals: list[Signal]) -> float:
            return sum(s.weight for s in signals)

        result = service.optimize_params(
            "dummy",
            data=data,
            param_grid={"threshold": [0.0, 0.5, 1.0]},
            metric_fn=metric_fn,
        )
        # With threshold=0.0 both bars trigger; with 0.5 both trigger;
        # with 1.0 none trigger. Best score should come from 0.0 or 0.5.
        assert result["best_score"] > 0.0
