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
    commission_rate: float = 0.0003   # 双边手续费（买卖各收一次）
    # M1 fix: stamp duty reduced from 0.10% (0.001) to 0.05% (0.0005) effective 2023-08-28.
    stamp_duty_rate: float = 0.0005   # 印花税 0.05%，仅卖出时收取（A股规定，2023年8月降税后）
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

        # T+1 deferred order queues: (symbol, shares_or_weight, prev_close)
        deferred_sells: list[tuple[str, float, float]] = []
        deferred_buys: list[tuple[str, float, float]] = []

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

                # Build bar dict for strategy — only T-day data visible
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

                # A股 T+1：信号在 T 日收盘产生，下一交易日才能成交
                # 将信号加入 pending 队列，使用 T 日收盘价作为基准（次日执行时换成 T+1 开盘）
                if signal.side == "buy" and sym not in positions:
                    pending_buys.append((sym, signal.weight, close))
                elif signal.side == "sell" and sym in positions:
                    # 卖出同样放入 pending，当日买入的股票不能当日卖（已在上方通过 positions 检查隐含）
                    pending_sells.append((sym, positions[sym], close))

            # ── T+1 成交：用 T+1 日开盘价执行昨日信号 ──────────────────────────
            # 注意：pending_sells/pending_buys 在本轮结束时放入 deferred，
            # 下一个 date_str 迭代时才真正执行。
            # 为此需要在循环外维护一个 deferred 队列。
            # （本轮先处理上一日 deferred，再把本日信号加入 deferred）

            # ── 执行上一日 deferred 订单（T+1日开盘成交）─────────────────────

            # 卖出先执行：释放资金
            for sym, shares, prev_close in deferred_sells:
                if positions.get(sym, 0) <= 0:
                    continue
                sym_bars = bars_indexed.get(sym, {})
                next_bar = sym_bars.get(date_str)

                if next_bar:
                    open_px  = next_bar["open"]
                    close_px = next_bar["close"]
                    # 涨跌停判断：前收盘价作为基准
                    # 跌停：开盘即封死跌停板，卖单无法成交
                    limit_dn = prev_close * 0.901   # 主板±10%（略留余量）
                    # M5 note: open==close is an unreliable proxy for limit-locked (封板).
                    # A stock can open at the limit without being locked all day, and
                    # can have open==close for other reasons. Ideally, use an actual
                    # limit-flag field from market data.
                    if open_px <= limit_dn and abs(open_px - close_px) < 0.001:
                        logger.debug("Sell blocked by limit-down: %s on %s", sym, date_str)
                        continue   # 跌停封板，卖单失败，继续持仓
                    exec_px = open_px
                else:
                    # 停牌或数据缺失：无法成交，保留仓位
                    logger.debug("Sell skipped (no data/suspended): %s on %s", sym, date_str)
                    continue

                exec_px *= (1 - config.slippage)
                # A股卖出：手续费 + 印花税（0.1%仅卖出收取）
                sell_cost_rate = config.commission_rate + config.stamp_duty_rate
                proceeds = shares * exec_px * (1 - sell_cost_rate)
                cost_basis = position_cost.get(sym, exec_px) * shares
                pnl = proceeds - cost_basis
                cash += proceeds
                trades.append({
                    "date": date_str,
                    "symbol": sym,
                    "side": "sell",
                    "shares": shares,
                    "price": exec_px,
                    "proceeds": proceeds,
                    "commission": shares * exec_px * config.commission_rate,
                    "stamp_duty": shares * exec_px * config.stamp_duty_rate,
                    "pnl": pnl,
                })
                del positions[sym]
                position_cost.pop(sym, None)

            # 买入后执行
            for sym, weight, prev_close in deferred_buys:
                if sym in positions:
                    continue
                sym_bars = bars_indexed.get(sym, {})
                next_bar = sym_bars.get(date_str)

                if next_bar:
                    open_px  = next_bar["open"]
                    close_px = next_bar["close"]
                    # 涨停判断：涨停板封死，买单无法成交
                    limit_up = prev_close * 1.099   # 主板±10%
                    if open_px >= limit_up and abs(open_px - close_px) < 0.001:
                        logger.debug("Buy blocked by limit-up: %s on %s", sym, date_str)
                        continue   # 涨停封板，买单失败
                    # 停牌（成交量为0）：无法成交
                    if next_bar.get("volume", 1) == 0:
                        logger.debug("Buy skipped (suspended): %s on %s", sym, date_str)
                        continue
                    exec_px = open_px
                else:
                    logger.debug("Buy skipped (no data): %s on %s", sym, date_str)
                    continue

                exec_px *= (1 + config.slippage)
                alloc_cash = portfolio_value * weight
                alloc_cash = min(alloc_cash, cash * 0.95)
                if alloc_cash < exec_px * 100:
                    continue
                shares_n = (alloc_cash // (exec_px * 100)) * 100
                if shares_n <= 0:
                    continue
                cost = shares_n * exec_px * (1 + config.commission_rate)
                if cost > cash:
                    continue
                cash -= cost
                positions[sym] = shares_n
                position_cost[sym] = exec_px
                trades.append({
                    "date": date_str,
                    "symbol": sym,
                    "side": "buy",
                    "shares": shares_n,
                    "price": exec_px,
                    "proceeds": -cost,
                    "commission": shares_n * exec_px * config.commission_rate,
                    "stamp_duty": 0.0,
                    "pnl": 0.0,
                })

            # 本日信号放入 deferred，下一交易日执行
            deferred_sells = list(pending_sells)
            deferred_buys = list(pending_buys)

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
