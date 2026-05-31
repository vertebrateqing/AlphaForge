"""Tests for backtest performance metrics."""

import pytest
from app.backtest.metrics import compute_metrics


def test_empty_metrics():
    result = compute_metrics([], [])
    assert result["total_return"] == 0.0
    assert result["sharpe_ratio"] == 0.0
    assert result["max_drawdown"] == 0.0


def test_basic_metrics():
    # Portfolio growing from 100k to 110k
    daily_values = [{"date": f"2023-01-{i+1:02d}", "value": 100_000 + i * 400} for i in range(25)]
    result = compute_metrics(daily_values, [])
    assert result["total_return"] > 0
    assert result["annualized_return"] > 0


def test_max_drawdown():
    # Goes up then crashes
    values = [{"date": f"2023-01-{i+1:02d}", "value": v} for i, v in enumerate(
        [100, 110, 120, 130, 100, 90, 95, 100, 105]
    )]
    result = compute_metrics(values, [])
    assert result["max_drawdown"] < 0  # negative


def test_win_rate_with_trades():
    daily_values = [{"date": f"2023-01-{i+1:02d}", "value": 100_000 + i * 100} for i in range(10)]
    trades = [
        {"date": "2023-01-02", "symbol": "600519", "side": "sell", "pnl": 500},
        {"date": "2023-01-05", "symbol": "600519", "side": "sell", "pnl": -200},
        {"date": "2023-01-08", "symbol": "600519", "side": "sell", "pnl": 300},
    ]
    result = compute_metrics(daily_values, trades)
    assert abs(result["win_rate"] - 2/3) < 0.01
    assert result["total_trades"] == 3


def test_metrics_keys():
    daily_values = [{"date": f"2023-01-{i+1:02d}", "value": 100_000 + i * 50} for i in range(20)]
    result = compute_metrics(daily_values, [])
    expected_keys = [
        "total_return", "annualized_return", "sharpe_ratio", "max_drawdown",
        "max_drawdown_duration", "win_rate", "profit_factor", "volatility",
        "calmar_ratio", "sortino_ratio", "total_trades",
    ]
    for key in expected_keys:
        assert key in result, f"Missing key: {key}"
