"""Performance metrics calculation for backtest results."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def compute_metrics(daily_values: list[dict[str, Any]], trades: list[dict[str, Any]]) -> dict[str, float]:
    """Compute portfolio performance metrics.

    Args:
        daily_values: List of {date, value} portfolio value records.
        trades: List of trade records with pnl.

    Returns:
        Dict of metric name -> value.
    """
    if not daily_values:
        return _empty_metrics()

    dates = [d["date"] for d in daily_values]
    values = [float(d["value"]) for d in daily_values]

    series = pd.Series(values, index=pd.to_datetime(dates))
    daily_returns = series.pct_change().dropna()

    if len(daily_returns) < 2:
        return _empty_metrics()

    total_return = (values[-1] / values[0]) - 1.0
    trading_days = len(daily_returns)
    annualized_return = (1 + total_return) ** (252 / trading_days) - 1 if trading_days > 0 else 0.0

    mean_ret = daily_returns.mean()
    std_ret = daily_returns.std()
    sharpe_ratio = (mean_ret / std_ret * math.sqrt(252)) if std_ret > 1e-10 else 0.0

    # Max drawdown
    running_max = series.cummax()
    drawdown = (series - running_max) / running_max
    max_drawdown = float(drawdown.min())

    # Max drawdown duration in days
    is_drawdown = (drawdown < 0).astype(int)
    max_dd_dur = 0
    cur_dur = 0
    for v in is_drawdown:
        if v:
            cur_dur += 1
            max_dd_dur = max(max_dd_dur, cur_dur)
        else:
            cur_dur = 0

    volatility = float(std_ret * math.sqrt(252))
    calmar_ratio = annualized_return / abs(max_drawdown) if abs(max_drawdown) > 1e-10 else 0.0

    # Sortino ratio (downside deviation)
    downside = daily_returns[daily_returns < 0]
    downside_std = downside.std() if len(downside) > 1 else 0.0
    sortino_ratio = (mean_ret / downside_std * math.sqrt(252)) if downside_std > 1e-10 else 0.0

    # Win rate from trades
    if trades:
        wins = [t for t in trades if float(t.get("pnl", 0)) > 0]
        losses = [t for t in trades if float(t.get("pnl", 0)) < 0]
        win_rate = len(wins) / len(trades) if trades else 0.0
        gross_profit = sum(float(t.get("pnl", 0)) for t in wins)
        gross_loss = abs(sum(float(t.get("pnl", 0)) for t in losses))
        profit_factor = gross_profit / gross_loss if gross_loss > 1e-10 else (1.0 if gross_profit > 0 else 0.0)
    else:
        win_rate = 0.0
        profit_factor = 0.0

    return {
        "total_return": round(total_return, 6),
        "annualized_return": round(annualized_return, 6),
        "sharpe_ratio": round(sharpe_ratio, 4),
        "max_drawdown": round(max_drawdown, 6),
        "max_drawdown_duration": max_dd_dur,
        "win_rate": round(win_rate, 4),
        "profit_factor": round(profit_factor, 4),
        "volatility": round(volatility, 6),
        "calmar_ratio": round(calmar_ratio, 4),
        "sortino_ratio": round(sortino_ratio, 4),
        "total_trades": len(trades),
    }


def _empty_metrics() -> dict[str, float]:
    return {
        "total_return": 0.0,
        "annualized_return": 0.0,
        "sharpe_ratio": 0.0,
        "max_drawdown": 0.0,
        "max_drawdown_duration": 0,
        "win_rate": 0.0,
        "profit_factor": 0.0,
        "volatility": 0.0,
        "calmar_ratio": 0.0,
        "sortino_ratio": 0.0,
        "total_trades": 0,
    }
