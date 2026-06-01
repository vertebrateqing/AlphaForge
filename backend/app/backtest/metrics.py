"""Performance metrics calculation for backtest results."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def compute_metrics(
    daily_values: list[dict[str, Any]],
    trades: list[dict[str, Any]],
    benchmark_returns: pd.Series | None = None,
) -> dict[str, float]:
    """Compute portfolio performance metrics.

    Args:
        daily_values: List of {date, value} portfolio value records.
        trades: List of trade records with pnl, proceeds, side.
        benchmark_returns: Optional daily benchmark return series (e.g. CSI300),
            indexed by date string. Used to compute IR, alpha, beta.

    Returns:
        Dict of metric name -> value.
    """
    if not daily_values:
        return _empty_metrics()

    dates  = [d["date"] for d in daily_values]
    values = [float(d["value"]) for d in daily_values]

    series        = pd.Series(values, index=pd.to_datetime(dates))
    daily_returns = series.pct_change().dropna()

    if len(daily_returns) < 2:
        return _empty_metrics()

    initial_value = values[0]
    total_return  = (values[-1] / initial_value) - 1.0
    trading_days  = len(daily_returns)
    annualized_return = (1 + total_return) ** (252 / trading_days) - 1 if trading_days > 0 else 0.0

    mean_ret = daily_returns.mean()
    std_ret  = daily_returns.std()
    sharpe_ratio = (mean_ret / std_ret * math.sqrt(252)) if std_ret > 1e-10 else 0.0

    # Max drawdown
    running_max  = series.cummax()
    drawdown     = (series - running_max) / running_max
    max_drawdown = float(drawdown.min())

    # Max drawdown duration
    is_drawdown = (drawdown < 0).astype(int)
    max_dd_dur, cur_dur = 0, 0
    for v in is_drawdown:
        cur_dur = cur_dur + 1 if v else 0
        max_dd_dur = max(max_dd_dur, cur_dur)

    volatility   = float(std_ret * math.sqrt(252))
    calmar_ratio = annualized_return / abs(max_drawdown) if abs(max_drawdown) > 1e-10 else 0.0

    # Sortino
    downside     = daily_returns[daily_returns < 0]
    downside_std = downside.std() if len(downside) > 1 else 0.0
    sortino_ratio = (mean_ret / downside_std * math.sqrt(252)) if downside_std > 1e-10 else 0.0

    # Trade stats
    if trades:
        wins   = [t for t in trades if float(t.get("pnl", 0)) > 0]
        losses = [t for t in trades if float(t.get("pnl", 0)) < 0]
        win_rate     = len(wins) / len(trades)
        gross_profit = sum(float(t.get("pnl", 0)) for t in wins)
        gross_loss   = abs(sum(float(t.get("pnl", 0)) for t in losses))
        profit_factor = gross_profit / gross_loss if gross_loss > 1e-10 else (1.0 if gross_profit > 0 else 0.0)
    else:
        win_rate, profit_factor = 0.0, 0.0

    # ── Turnover rate ────────────────────────────────────────────────────
    # 换手率 = 卖出总金额 / 日均组合市值（单边）
    sell_proceeds = sum(
        abs(float(t.get("proceeds", 0)))
        for t in trades if t.get("side") == "sell"
    )
    avg_portfolio_value = float(np.mean(values)) if values else 1.0
    turnover_rate = sell_proceeds / avg_portfolio_value if avg_portfolio_value > 0 else 0.0
    # 年化换手率（假设 trading_days 个交易日）
    annualized_turnover = turnover_rate * (252 / trading_days) if trading_days > 0 else 0.0

    # ── Benchmark comparison (IR, Alpha, Beta) ───────────────────────────
    ir = alpha = beta = excess_return = tracking_error = 0.0
    if benchmark_returns is not None and len(benchmark_returns) > 5:
        # Align on common dates
        port_idx  = pd.Series(daily_returns.values, index=daily_returns.index.strftime("%Y-%m-%d"))
        bench_idx = benchmark_returns.reindex(port_idx.index).dropna()
        port_aligned = port_idx.reindex(bench_idx.index).dropna()

        if len(port_aligned) > 5:
            excess      = port_aligned.values - bench_idx.reindex(port_aligned.index).values
            excess_ann  = float(np.mean(excess) * 252)
            te          = float(np.std(excess) * math.sqrt(252))
            ir          = excess_ann / te if te > 1e-10 else 0.0
            excess_return = excess_ann
            tracking_error = te

            # Beta & alpha (OLS regression)
            b_vals = bench_idx.reindex(port_aligned.index).values
            cov    = float(np.cov(port_aligned.values, b_vals)[0, 1])
            var_b  = float(np.var(b_vals))
            beta   = cov / var_b if var_b > 1e-10 else 0.0
            alpha  = float(np.mean(port_aligned.values) - beta * np.mean(b_vals)) * 252

    return {
        "total_return":        round(total_return, 6),
        "annualized_return":   round(annualized_return, 6),
        "sharpe_ratio":        round(sharpe_ratio, 4),
        "max_drawdown":        round(max_drawdown, 6),
        "max_drawdown_duration": max_dd_dur,
        "win_rate":            round(win_rate, 4),
        "profit_factor":       round(profit_factor, 4),
        "volatility":          round(volatility, 6),
        "calmar_ratio":        round(calmar_ratio, 4),
        "sortino_ratio":       round(sortino_ratio, 4),
        "total_trades":        len(trades),
        # New metrics
        "turnover_rate":       round(turnover_rate, 4),
        "annualized_turnover": round(annualized_turnover, 4),
        "information_ratio":   round(ir, 4),
        "excess_return":       round(excess_return, 6),
        "tracking_error":      round(tracking_error, 6),
        "alpha":               round(alpha, 6),
        "beta":                round(beta, 4),
    }


def _empty_metrics() -> dict[str, float]:
    return {
        "total_return": 0.0, "annualized_return": 0.0, "sharpe_ratio": 0.0,
        "max_drawdown": 0.0, "max_drawdown_duration": 0, "win_rate": 0.0,
        "profit_factor": 0.0, "volatility": 0.0, "calmar_ratio": 0.0,
        "sortino_ratio": 0.0, "total_trades": 0,
        "turnover_rate": 0.0, "annualized_turnover": 0.0,
        "information_ratio": 0.0, "excess_return": 0.0,
        "tracking_error": 0.0, "alpha": 0.0, "beta": 0.0,
    }


def fetch_benchmark_returns(
    symbol: str = "sh000300",
    start: str = "2020-01-01",
    end: str = "2026-12-31",
) -> pd.Series:
    """Fetch CSI300 (or other index) daily returns via AkShare.

    Returns a pd.Series indexed by date string YYYY-MM-DD.
    Falls back to empty Series on any error.
    """
    try:
        import akshare as ak  # type: ignore[import]
        df = ak.stock_zh_index_daily(symbol=symbol)
        df = df.reset_index()
        df["date"] = df["date"].astype(str)
        df = df[(df["date"] >= start) & (df["date"] <= end)].sort_values("date")
        closes = df.set_index("date")["close"].astype(float)
        return closes.pct_change().dropna()
    except Exception:
        return pd.Series(dtype=float)
