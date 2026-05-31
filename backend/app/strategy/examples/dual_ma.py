"""Dual Moving Average crossover strategy.

A classic rule-based baseline that generates buy signals when a fast
moving average crosses above a slow moving average, and sell signals
when the fast crosses below.

A-Share Considerations:
    - T+1 settlement: signals are generated on bar close and executed
      on the next bar open (handled by the backtest engine).
    - Limit up/down may prevent execution at the desired price.
    - Trade unit is 100 shares (handled by the execution layer).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from app.strategy.base import BaseStrategy, Signal
from app.strategy.config_schema import StrategyParamSchema


@dataclass
class DualMovingAverageStrategy(BaseStrategy):
    """Dual Moving Average crossover strategy.

    Parameters:
        fast_period: Lookback window for the fast moving average.
        slow_period: Lookback window for the slow moving average.
        position_pct: Maximum portfolio weight for a single position.

    Example:
        >>> strategy = DualMovingAverageStrategy(fast_period=5, slow_period=20)
        >>> signal = strategy.on_bar(context, bar)
    """

    fast_period: int = 5
    slow_period: int = 20
    position_pct: float = 0.3

    @classmethod
    def get_param_schema(cls) -> list[StrategyParamSchema]:
        return [
            StrategyParamSchema(
                name="fast_period",
                param_type="int",
                default=5,
                min=1,
                max=500,
                description="Lookback window for the fast moving average.",
            ),
            StrategyParamSchema(
                name="slow_period",
                param_type="int",
                default=20,
                min=1,
                max=500,
                description="Lookback window for the slow moving average.",
            ),
            StrategyParamSchema(
                name="position_pct",
                param_type="float",
                default=0.3,
                min=0.0,
                max=1.0,
                description="Maximum portfolio weight for a single position.",
            ),
        ]

    def __post_init__(self) -> None:
        if self.fast_period >= self.slow_period:
            raise ValueError(
                f"fast_period ({self.fast_period}) must be less than "
                f"slow_period ({self.slow_period})"
            )
        if not (0.0 < self.position_pct <= 1.0):
            raise ValueError(
                f"position_pct must be in (0, 1], got {self.position_pct}"
            )

        self._history: pd.DataFrame = pd.DataFrame()
        self._prev_fast: Optional[float] = None
        self._prev_slow: Optional[float] = None

    @property
    def name(self) -> str:
        return "dual_ma"

    def get_params(self) -> dict[str, Any]:
        return {
            "fast_period": self.fast_period,
            "slow_period": self.slow_period,
            "position_pct": self.position_pct,
        }

    def on_init(self, context: Any) -> None:
        """Initialize strategy state."""
        self._history = pd.DataFrame()
        self._prev_fast = None
        self._prev_slow = None

    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        """Process a single bar and emit a signal on MA crossover.

        Args:
            context: Strategy context (portfolio state, current positions, etc.).
            bar: Current market bar with at least ``symbol``, ``date``,
                ``close`` attributes.

        Returns:
            A :class:`Signal` if a crossover occurs, otherwise ``None``.
        """
        # Extract bar data into a consistent format
        row = self._extract_bar(bar)
        if row is None:
            return None

        self._history = pd.concat(
            [self._history, pd.DataFrame([row])],
            ignore_index=True,
        )

        # Need at least slow_period bars to compute MAs
        if len(self._history) < self.slow_period:
            return None

        closes = self._history["close"].values
        fast_ma = float(np.mean(closes[-self.fast_period :]))
        slow_ma = float(np.mean(closes[-self.slow_period :]))

        signal = self._detect_crossover(
            symbol=row["symbol"],
            fast_ma=fast_ma,
            slow_ma=slow_ma,
        )

        self._prev_fast = fast_ma
        self._prev_slow = slow_ma
        return signal

    def _extract_bar(self, bar: Any) -> Optional[dict[str, Any]]:
        """Normalize bar input to a plain dictionary.

        Supports dict-like objects, pandas Series, and objects with
        attributes (e.g. RQAlpha bar objects).
        """
        if isinstance(bar, dict):
            return {
                "symbol": bar.get("symbol", bar.get("order_book_id")),
                "date": bar.get("date", bar.get("datetime")),
                "close": float(bar["close"]),
            }
        if isinstance(bar, pd.Series):
            return {
                "symbol": bar.get("symbol", bar.get("order_book_id")),
                "date": bar.get("date", bar.name),
                "close": float(bar["close"]),
            }
        # Object with attributes (e.g. RQAlpha)
        symbol = getattr(bar, "symbol", getattr(bar, "order_book_id", None))
        date = getattr(bar, "date", getattr(bar, "datetime", None))
        close = getattr(bar, "close", None)
        if symbol is None or close is None:
            return None
        return {
            "symbol": str(symbol),
            "date": str(date) if date is not None else None,
            "close": float(close),
        }

    def _detect_crossover(
        self,
        symbol: str,
        fast_ma: float,
        slow_ma: float,
    ) -> Optional[Signal]:
        """Detect golden cross / death cross.

        Golden cross: fast MA crosses above slow MA → buy.
        Death cross: fast MA crosses below slow MA → sell.
        """
        if self._prev_fast is None or self._prev_slow is None:
            return None

        prev_fast = self._prev_fast
        prev_slow = self._prev_slow

        # Golden cross: prev_fast <= prev_slow and fast_ma > slow_ma
        if prev_fast <= prev_slow and fast_ma > slow_ma:
            return Signal(
                symbol=symbol,
                side="buy",
                weight=self.position_pct,
                reason=(
                    f"Golden cross: fast MA ({fast_ma:.4f}) crossed above "
                    f"slow MA ({slow_ma:.4f})"
                ),
            )

        # Death cross: prev_fast >= prev_slow and fast_ma < slow_ma
        if prev_fast >= prev_slow and fast_ma < slow_ma:
            return Signal(
                symbol=symbol,
                side="sell",
                weight=self.position_pct,
                reason=(
                    f"Death cross: fast MA ({fast_ma:.4f}) crossed below "
                    f"slow MA ({slow_ma:.4f})"
                ),
            )

        return None
