"""Unit tests for the backtest engine."""

from __future__ import annotations

import pytest
import pandas as pd

from app.backtest.engine import BacktestConfig, BacktestEngine
from app.backtest.metrics import compute_metrics, _empty_metrics
from app.strategy.registry import StrategyRegistry


def _make_bars(symbol: str, n: int = 100, start_price: float = 100.0) -> pd.DataFrame:
    """Create synthetic OHLCV bars for testing."""
    import datetime
    dates = pd.date_range("2022-01-01", periods=n, freq="B")
    close = start_price
    rows = []
    for d in dates:
        # Small random walk
        close = close * (1 + (hash(str(d)) % 100 - 50) / 10_000)
        rows.append(
            {
                "date": str(d.date()),
                "open": close * 0.99,
                "high": close * 1.02,
                "low": close * 0.98,
                "close": close,
                "volume": 1_000_000.0,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture(autouse=True)
def load_registry() -> None:
    reg = StrategyRegistry()
    reg.load_builtin()


class TestBacktestEngine:
    def test_run_dual_ma_produces_result(self) -> None:
        bars = _make_bars("600519", 100)
        config = BacktestConfig(
            strategy_name="dual_ma",
            strategy_params={"fast_period": 5, "slow_period": 20},
            universe=["600519"],
            start_date="2022-01-01",
            end_date="2023-12-31",
            initial_capital=1_000_000.0,
        )
        engine = BacktestEngine({"600519": bars})
        result = engine.run(config)

        assert result is not None
        assert len(result.daily_values) > 0
        assert result.metrics is not None
        assert "total_return" in result.metrics

    def test_empty_universe_raises(self) -> None:
        engine = BacktestEngine({})
        config = BacktestConfig(
            strategy_name="dual_ma",
            universe=[],
            start_date="2022-01-01",
            end_date="2022-12-31",
        )
        with pytest.raises(ValueError):
            engine.run(config)

    def test_no_bars_in_range_returns_empty(self) -> None:
        bars = _make_bars("600519", 50)
        engine = BacktestEngine({"600519": bars})
        config = BacktestConfig(
            strategy_name="dual_ma",
            universe=["600519"],
            start_date="2030-01-01",
            end_date="2030-12-31",
        )
        result = engine.run(config)
        assert result.daily_values == []

    def test_metrics_include_all_keys(self) -> None:
        bars = _make_bars("000001", 150)
        config = BacktestConfig(
            strategy_name="dual_ma",
            strategy_params={"fast_period": 5, "slow_period": 20},
            universe=["000001"],
            start_date="2022-01-01",
            end_date="2023-12-31",
        )
        engine = BacktestEngine({"000001": bars})
        result = engine.run(config)
        expected_keys = {
            "total_return",
            "annualized_return",
            "sharpe_ratio",
            "max_drawdown",
            "win_rate",
        }
        assert expected_keys.issubset(set(result.metrics.keys()))


class TestComputeMetrics:
    def test_empty_returns_zero_metrics(self) -> None:
        result = compute_metrics([], [])
        assert result["total_return"] == 0.0
        assert result["sharpe_ratio"] == 0.0

    def test_positive_returns(self) -> None:
        daily_values = [
            {"date": "2022-01-01", "value": 1_000_000},
            {"date": "2022-01-02", "value": 1_010_000},
            {"date": "2022-01-03", "value": 1_020_000},
        ]
        result = compute_metrics(daily_values, [])
        assert result["total_return"] > 0
        assert result["max_drawdown"] <= 0

    def test_empty_metrics_function(self) -> None:
        metrics = _empty_metrics()
        assert metrics["total_return"] == 0.0
        assert metrics["total_trades"] == 0
