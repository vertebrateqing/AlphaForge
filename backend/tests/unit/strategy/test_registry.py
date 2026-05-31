"""Unit tests for StrategyRegistry."""

from __future__ import annotations

from typing import Any, Optional

import pytest

from app.strategy.base import BaseStrategy, Signal
from app.strategy.config_schema import StrategyParamSchema
from app.strategy.registry import StrategyNotFoundError, StrategyRegistry


class AlphaStrategy(BaseStrategy):
    def __init__(self) -> None:
        self.p: int = 1

    @property
    def name(self) -> str:
        return "alpha"

    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        return None

    def get_params(self) -> dict[str, Any]:
        return {"p": self.p}

    @classmethod
    def get_param_schema(cls) -> list[StrategyParamSchema]:
        return [
            StrategyParamSchema(name="p", param_type="int", default=1, min=0, max=10)
        ]


class BetaStrategy(BaseStrategy):
    @property
    def name(self) -> str:
        return "beta"

    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        return None

    def get_params(self) -> dict[str, Any]:
        return {}


@pytest.fixture(autouse=True)
def fresh_registry() -> None:
    """Ensure each test gets a clean singleton."""
    # Reset the singleton internals
    reg = StrategyRegistry()
    reg._registry.clear()


class TestStrategyRegistry:
    def test_register_and_get(self) -> None:
        reg = StrategyRegistry()
        sid = reg.register(AlphaStrategy)
        assert sid == "alpha"
        assert reg.get("alpha") is AlphaStrategy

    def test_register_with_explicit_id(self) -> None:
        reg = StrategyRegistry()
        sid = reg.register(AlphaStrategy, strategy_id="custom_id")
        assert sid == "custom_id"
        assert reg.get("custom_id") is AlphaStrategy

    def test_register_non_strategy_raises(self) -> None:
        reg = StrategyRegistry()
        with pytest.raises(TypeError):
            reg.register(object)  # type: ignore[arg-type]

    def test_unregister(self) -> None:
        reg = StrategyRegistry()
        reg.register(AlphaStrategy)
        reg.unregister("alpha")
        with pytest.raises(StrategyNotFoundError):
            reg.get("alpha")

    def test_unregister_missing_raises(self) -> None:
        reg = StrategyRegistry()
        with pytest.raises(StrategyNotFoundError):
            reg.unregister("missing")

    def test_list_all(self) -> None:
        reg = StrategyRegistry()
        reg.register(AlphaStrategy)
        reg.register(BetaStrategy)
        metas = reg.list_all()
        assert len(metas) == 2
        ids = {m.strategy_id for m in metas}
        assert ids == {"alpha", "beta"}

    def test_list_all_filter_source(self) -> None:
        reg = StrategyRegistry()
        reg.register(AlphaStrategy, source="built_in")
        reg.register(BetaStrategy, source="user_uploaded")
        built_ins = reg.list_all(source="built_in")
        assert len(built_ins) == 1
        assert built_ins[0].strategy_id == "alpha"

    def test_instantiate(self) -> None:
        reg = StrategyRegistry()
        reg.register(AlphaStrategy)
        instance = reg.instantiate("alpha", params={"p": 5})
        assert isinstance(instance, AlphaStrategy)
        assert instance.get_params()["p"] == 5

    def test_load_from_module(self) -> None:
        reg = StrategyRegistry()
        # Load from the examples package
        sids = reg.load_from_module("app.strategy.examples")
        assert "dual_ma" in sids
        assert "xgboost_alpha" in sids
        assert "multi_factor_rank" in sids

    def test_load_builtin(self) -> None:
        reg = StrategyRegistry()
        sids = reg.load_builtin()
        assert "dual_ma" in sids
        assert "xgboost_alpha" in sids
        assert "multi_factor_rank" in sids

    def test_thread_safety_register_unregister(self) -> None:
        import threading

        reg = StrategyRegistry()
        reg._registry.clear()
        errors = []

        def worker(n: int) -> None:
            try:
                if n % 2 == 0:
                    reg.register(AlphaStrategy, strategy_id=f"alpha_{n}")
                else:
                    reg.register(BetaStrategy, strategy_id=f"beta_{n}")
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert len(reg.list_all()) == 20

    def test_reload_stub(self) -> None:
        reg = StrategyRegistry()
        reg.register(AlphaStrategy)
        # Should not raise
        reg.reload("alpha")
