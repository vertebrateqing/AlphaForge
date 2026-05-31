"""Pandas-based event-driven backtest engine.

Runs a strategy against historical OHLCV data without requiring RQAlpha.
Simulates T+1 settlement (A-share rule: buy today, sell tomorrow earliest).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from app.backtest.metrics import compute_metrics
from app.strategy.base import BaseStrategy, Signal
from app.strategy.registry import StrategyRegistry

logger = logging.getLogger(__name__)


@dataclass
class BacktestConfig:
    strategy_name: str
    strategy_params: dict[str, Any] = field(default_factory=dict)
    universe: list[str] = field(default_factory=list)
    start_date: str = "2020-01-01"
    end_date: str = "2024-12-31"
    initial_capital: float = 1_000_000.0
    commission_rate: float = 0.0003
    slippage: float = 0.001


@dataclass
class BacktestResult:
    config: BacktestConfig
    daily_values: list[dict[str, Any]]
    trades: list[dict[str, Any]]
    final_positions: dict[str, float]
    metrics: dict[str, Any]


def _get_registry() -> StrategyRegistry:
    """Return a StrategyRegistry singleton with built-in strategies loaded."""
    registry = StrategyRegistry()
    try:
        registry.load_builtin()
    except Exception as exc:
        logger.debug("load_builtin minor error: %s", exc)
    return registry


class BacktestEngine:
    """Simple event-driven backtest engine."""

    def __init__(self, bars_data: dict[str, pd.DataFrame]) -> None:
        """
        Args:
            bars_data: symbol -> DataFrame(date, open, high, low, close, volume)
        """
        self._bars_data = bars_data

    def run(self, config: BacktestConfig) -> BacktestResult:
        """Run a backtest for the given config.

        Returns:
            BacktestResult with daily_values, trades, and metrics.
        """
        registry = _get_registry()
        try:
            strategy_cls = registry.get(config.strategy_name)
        except Exception:
            raise ValueError(f"Strategy '{config.strategy_name}' not found in registry")

        # Instantiate strategy - dataclass strategies need kwargs
        try:
            strategy: BaseStrategy = strategy_cls(**config.strategy_params)
        except TypeError:
            strategy = strategy_cls()
            if config.strategy_params:
                strategy.set_params(config.strategy_params)

        # Determine universe
        universe = config.universe if config.universe else list(self._bars_data.keys())
        if not universe:
            raise ValueError("No symbols in universe")

        # Build unified date index
        all_dates: set[str] = set()
        for sym in universe:
            if sym in self._bars_data:
                df = self._bars_data[sym]
                all_dates.update(df["date"].astype(str).tolist())

        trading_dates = sorted(
            d for d in all_dates
            if config.start_date <= d <= config.end_date
        )

        if not trading_dates:
            logger.warning("No trading dates found in range %s - %s", config.start_date, config.end_date)
            return BacktestResult(
                config=config,
                daily_values=[],
                trades=[],
                final_positions={},
                metrics={},
            )

        # Portfolio state
        cash = config.initial_capital
        positions: dict[str, float] = {}  # symbol -> shares
        position_cost: dict[str, float] = {}  # symbol -> avg cost per share
        daily_values: list[dict[str, Any]] = []
        trades: list[dict[str, Any]] = []

        # Pre-index bars by symbol and date
        bars_indexed: dict[str, dict[str, dict[str, float]]] = {}
        for sym in universe:
            if sym not in self._bars_data:
                continue
            df = self._bars_data[sym]
            bars_indexed[sym] = {}
            for _, row in df.iterrows():
                date_str = str(row["date"])
                bars_indexed[sym][date_str] = {
                    "open": float(row.get("open") or 0),
                    "high": float(row.get("high") or 0),
                    "low": float(row.get("low") or 0),
                    "close": float(row.get("close") or 0),
                    "volume": float(row.get("volume") or 0),
                }

        # Build close history per symbol
        close_history: dict[str, list[float]] = {sym: [] for sym in universe}

        # Strategy context (simple object)
        class Context:
            def __init__(self) -> None:
                self.symbol = ""
                self.close_history: list[float] = []
                self.volume_history: list[float] = []
                self.positions: dict[str, float] = {}
                self.cash: float = 0.0
                self.portfolio_value: float = 0.0

        ctx = Context()
        strategy.on_init(ctx)

        for date_str in trading_dates:
            # Calculate portfolio value at open
            portfolio_value = cash
            for sym, shares in positions.items():
                sym_bars = bars_indexed.get(sym, {})
                bar_data = sym_bars.get(date_str)
                if bar_data:
                    portfolio_value += shares * bar_data["open"]

            # Process signals for each symbol
            pending_buys: list[tuple[str, float, float]] = []  # (symbol, weight, price)
            pending_sells: list[tuple[str, float, float]] = []  # (symbol, shares, price)

            for sym in universe:
                sym_bars = bars_indexed.get(sym, {})
                bar_data = sym_bars.get(date_str)
                if not bar_data:
                    continue

                close = bar_data["close"]
                volume = bar_data["volume"]
                close_history[sym].append(close)

                # Build bar dict for strategy
                bar_dict = {
                    "symbol": sym,
                    "date": date_str,
                    "open": bar_data["open"],
                    "high": bar_data["high"],
                    "low": bar_data["low"],
                    "close": close,
                    "volume": volume,
                }

                # Build context
                ctx.symbol = sym
                ctx.close_history = close_history[sym][:]
                ctx.positions = dict(positions)
                ctx.cash = cash
                ctx.portfolio_value = portfolio_value

                try:
                    signal: Signal | None = strategy.on_bar(ctx, bar_dict)
                except Exception as exc:
                    logger.debug("Strategy on_bar error for %s on %s: %s", sym, date_str, exc)
                    signal = None

                if signal is None:
                    continue

                # T+1: process signals at next open (simplified: use same day close)
                exec_price = close * (1 + config.slippage if signal.side == "buy" else 1 - config.slippage)

                if signal.side == "buy" and sym not in positions:
                    pending_buys.append((sym, signal.weight, exec_price))
                elif signal.side == "sell" and sym in positions:
                    pending_sells.append((sym, positions[sym], exec_price))

            # Execute sells first (free up cash)
            for sym, shares, price in pending_sells:
                proceeds = shares * price * (1 - config.commission_rate)
                cost_basis = position_cost.get(sym, price) * shares
                pnl = proceeds - cost_basis
                cash += proceeds
                trades.append({
                    "date": date_str,
                    "symbol": sym,
                    "side": "sell",
                    "shares": shares,
                    "price": price,
                    "proceeds": proceeds,
                    "commission": shares * price * config.commission_rate,
                    "pnl": pnl,
                })
                del positions[sym]
                if sym in position_cost:
                    del position_cost[sym]

            # Execute buys
            for sym, weight, price in pending_buys:
                alloc_cash = portfolio_value * weight
                alloc_cash = min(alloc_cash, cash * 0.95)  # don't exceed 95% of available cash
                if alloc_cash < price * 100:  # minimum 1 lot (100 shares)
                    continue
                shares = (alloc_cash // (price * 100)) * 100  # round to 100 shares
                if shares <= 0:
                    continue
                cost = shares * price * (1 + config.commission_rate)
                if cost > cash:
                    continue
                cash -= cost
                positions[sym] = shares
                position_cost[sym] = price
                trades.append({
                    "date": date_str,
                    "symbol": sym,
                    "side": "buy",
                    "shares": shares,
                    "price": price,
                    "proceeds": -cost,
                    "commission": shares * price * config.commission_rate,
                    "pnl": 0.0,
                })

            # End of day portfolio value
            eod_value = cash
            for sym, shares in positions.items():
                sym_bars = bars_indexed.get(sym, {})
                bar_data = sym_bars.get(date_str)
                if bar_data:
                    eod_value += shares * bar_data["close"]

            daily_values.append({"date": date_str, "value": round(eod_value, 2)})

        # Compute metrics
        metrics = compute_metrics(daily_values, trades)

        # Add return_pct to daily values
        if daily_values:
            initial = daily_values[0]["value"]
            for dv in daily_values:
                dv["return_pct"] = round((dv["value"] / initial - 1.0) * 100, 4)

        strategy.on_deinit(ctx)

        return BacktestResult(
            config=config,
            daily_values=daily_values,
            trades=trades,
            final_positions={sym: float(shares) for sym, shares in positions.items()},
            metrics=metrics,
        )
