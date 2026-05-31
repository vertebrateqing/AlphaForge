"""Unit tests for SignalGenerator."""

from __future__ import annotations

from typing import Any, Optional

import pytest

from app.strategy.adapter import StrategyAdapter
from app.strategy.base import BaseStrategy, Signal
from app.strategy.config_schema import StrategyConfig
from app.strategy.signal_generator import SignalBatch, SignalGenerator


class BuyStrategy(BaseStrategy):
    """Always buys a specific symbol."""

    def __init__(self, symbol: str = "000001.SZ", weight: float = 0.5) -> None:
        self._symbol = symbol
        self._weight = weight

    @property
    def name(self) -> str:
        return f"buy_{self._symbol}"

    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        return Signal(
            symbol=self._symbol,
            side="buy",
            weight=self._weight,
            reason="always buy",
        )

    def get_params(self) -> dict[str, Any]:
        return {"symbol": self._symbol, "weight": self._weight}


class SellStrategy(BaseStrategy):
    """Always sells a specific symbol."""

    def __init__(self, symbol: str = "000001.SZ", weight: float = 0.5) -> None:
        self._symbol = symbol
        self._weight = weight

    @property
    def name(self) -> str:
        return f"sell_{self._symbol}"

    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        return Signal(
            symbol=self._symbol,
            side="sell",
            weight=self._weight,
            reason="always sell",
        )

    def get_params(self) -> dict[str, Any]:
        return {"symbol": self._symbol, "weight": self._weight}


class ErrorStrategy(BaseStrategy):
    """Always raises an exception."""

    @property
    def name(self) -> str:
        return "error_strategy"

    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        raise RuntimeError("intentional failure")

    def get_params(self) -> dict[str, Any]:
        return {}


class NoSignalStrategy(BaseStrategy):
    """Never emits a signal."""

    @property
    def name(self) -> str:
        return "no_signal"

    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        return None

    def get_params(self) -> dict[str, Any]:
        return {}


@pytest.fixture
def context() -> Any:
    return {}


@pytest.fixture
def bar() -> Any:
    return {"close": 10.0}


class TestSignalGenerator:
    def test_empty_generator(self, context: Any, bar: Any) -> None:
        gen = SignalGenerator()
        batch = gen.generate(context, bar)
        assert isinstance(batch, SignalBatch)
        assert batch.signals == []
        assert batch.strategy_count == 0

    def test_single_strategy_signal(self, context: Any, bar: Any) -> None:
        adapter = StrategyAdapter(BuyStrategy(), StrategyConfig(strategy_id="buy", name="buy"))
        gen = SignalGenerator([adapter])
        batch = gen.generate(context, bar)
        assert len(batch.signals) == 1
        assert batch.signals[0].symbol == "000001.SZ"
        assert batch.signals[0].side == "buy"

    def test_multiple_strategies(self, context: Any, bar: Any) -> None:
        a1 = StrategyAdapter(BuyStrategy("000001.SZ", 0.3), StrategyConfig(strategy_id="b1", name="b1"))
        a2 = StrategyAdapter(BuyStrategy("000002.SZ", 0.6), StrategyConfig(strategy_id="b2", name="b2"))
        gen = SignalGenerator([a1, a2])
        batch = gen.generate(context, bar)
        assert len(batch.signals) == 2
        symbols = {s.symbol for s in batch.signals}
        assert symbols == {"000001.SZ", "000002.SZ"}

    def test_deduplication_same_symbol_side(self, context: Any, bar: Any) -> None:
        # Two buy signals for same symbol — higher weight wins
        a1 = StrategyAdapter(BuyStrategy("000001.SZ", 0.3), StrategyConfig(strategy_id="b1", name="b1"))
        a2 = StrategyAdapter(BuyStrategy("000001.SZ", 0.6), StrategyConfig(strategy_id="b2", name="b2"))
        gen = SignalGenerator([a1, a2])
        batch = gen.generate(context, bar)
        assert len(batch.signals) == 1
        assert batch.signals[0].weight == 0.6

    def test_different_side_not_deduplicated(self, context: Any, bar: Any) -> None:
        a1 = StrategyAdapter(BuyStrategy("000001.SZ", 0.5), StrategyConfig(strategy_id="b1", name="b1"))
        a2 = StrategyAdapter(SellStrategy("000001.SZ", 0.5), StrategyConfig(strategy_id="s1", name="s1"))
        gen = SignalGenerator([a1, a2])
        batch = gen.generate(context, bar)
        assert len(batch.signals) == 2
        sides = {s.side for s in batch.signals}
        assert sides == {"buy", "sell"}

    def test_ranking_by_weight(self, context: Any, bar: Any) -> None:
        a1 = StrategyAdapter(BuyStrategy("A", 0.1), StrategyConfig(strategy_id="b1", name="b1"))
        a2 = StrategyAdapter(BuyStrategy("B", 0.9), StrategyConfig(strategy_id="b2", name="b2"))
        a3 = StrategyAdapter(BuyStrategy("C", 0.5), StrategyConfig(strategy_id="b3", name="b3"))
        gen = SignalGenerator([a1, a2, a3])
        batch = gen.generate(context, bar)
        weights = [s.weight for s in batch.signals]
        assert weights == sorted(weights, reverse=True)

    def test_error_strategy_isolated(self, context: Any, bar: Any) -> None:
        a1 = StrategyAdapter(BuyStrategy(), StrategyConfig(strategy_id="b1", name="b1"))
        a2 = StrategyAdapter(ErrorStrategy(), StrategyConfig(strategy_id="err", name="err"))
        gen = SignalGenerator([a1, a2])
        batch = gen.generate(context, bar)
        assert len(batch.signals) == 1
        assert len(batch.errors) == 1
        assert "intentional failure" in batch.errors[0]

    def test_no_signal_strategy(self, context: Any, bar: Any) -> None:
        a1 = StrategyAdapter(NoSignalStrategy(), StrategyConfig(strategy_id="ns", name="ns"))
        gen = SignalGenerator([a1])
        batch = gen.generate(context, bar)
        assert batch.signals == []
        assert batch.strategies_enabled == 1

    def test_add_and_remove_adapter(self, context: Any, bar: Any) -> None:
        gen = SignalGenerator()
        a1 = StrategyAdapter(BuyStrategy(), StrategyConfig(strategy_id="b1", name="b1"))
        gen.add_adapter(a1)
        batch = gen.generate(context, bar)
        assert len(batch.signals) == 1

        gen.remove_adapter("buy_000001.SZ")
        batch = gen.generate(context, bar)
        assert len(batch.signals) == 0

    def test_batch_buy_sell_filters(self, context: Any, bar: Any) -> None:
        a1 = StrategyAdapter(BuyStrategy("A", 0.5), StrategyConfig(strategy_id="b1", name="b1"))
        a2 = StrategyAdapter(SellStrategy("B", 0.5), StrategyConfig(strategy_id="s1", name="s1"))
        gen = SignalGenerator([a1, a2])
        batch = gen.generate(context, bar)
        assert len(batch.buy_signals()) == 1
        assert len(batch.sell_signals()) == 1

    def test_batch_by_symbol(self, context: Any, bar: Any) -> None:
        a1 = StrategyAdapter(BuyStrategy("A", 0.5), StrategyConfig(strategy_id="b1", name="b1"))
        a2 = StrategyAdapter(SellStrategy("A", 0.3), StrategyConfig(strategy_id="s1", name="s1"))
        gen = SignalGenerator([a1, a2])
        batch = gen.generate(context, bar)
        grouped = batch.by_symbol()
        assert "A" in grouped
        assert len(grouped["A"]) == 2
