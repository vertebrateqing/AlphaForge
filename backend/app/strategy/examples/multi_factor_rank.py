"""Multi-Factor Rank strategy.

Combines price/volume technical factors with financial fundamental factors
into a composite rank score. Stocks are ranked and the top-N are selected
for the long portfolio.

A-Share Considerations:
    - Sector/industry neutralization is recommended to avoid concentration.
    - Value factors (P/E, P/B) have been less effective in recent years;
      momentum and liquidity factors dominate.
    - Rebalancing every 1-2 weeks with a 63-day lookback is empirically
      optimal for A-shares.
    - ST/*ST stocks and delisted stocks must be filtered out.

References:
    - MSCI China A-Share Factor Investing research
    - Empirical Research on Multi-Factor Alpha Strategy in A-Share Market
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from app.strategy.base import BaseStrategy, Signal
from app.strategy.config_schema import StrategyParamSchema


@dataclass
class MultiFactorRankStrategy(BaseStrategy):
    """Multi-factor composite ranking strategy.

    Computes a weighted composite score from multiple factor categories
    and selects the top-ranked stocks.

    Parameters:
        momentum_weight: Weight for momentum factors.
        value_weight: Weight for valuation factors.
        quality_weight: Weight for quality/profitability factors.
        liquidity_weight: Weight for liquidity/volume factors.
        top_n: Number of top-ranked stocks to hold.
        lookback_days: Historical window for factor computation.
        rebalance_freq: Minimum bars between rebalances.
        position_pct: Equal weight per position (1/top_n).

    Example:
        >>> strategy = MultiFactorRankStrategy(
        ...     momentum_weight=0.25,
        ...     value_weight=0.25,
        ...     quality_weight=0.25,
        ...     liquidity_weight=0.25,
        ...     top_n=20,
        ... )
    """

    momentum_weight: float = 0.25
    value_weight: float = 0.25
    quality_weight: float = 0.25
    liquidity_weight: float = 0.25
    top_n: int = 20
    lookback_days: int = 63
    rebalance_freq: int = 5  # bars (daily bars → ~weekly)
    position_pct: float = field(init=False)

    def __post_init__(self) -> None:
        total = (
            self.momentum_weight
            + self.value_weight
            + self.quality_weight
            + self.liquidity_weight
        )
        if not np.isclose(total, 1.0):
            raise ValueError(f"Factor weights must sum to 1.0, got {total}")
        if self.top_n <= 0:
            raise ValueError(f"top_n must be positive, got {self.top_n}")
        if self.lookback_days < self.rebalance_freq:
            raise ValueError(
                f"lookback_days ({self.lookback_days}) must be >= "
                f"rebalance_freq ({self.rebalance_freq})"
            )

        self.position_pct = 1.0 / self.top_n
        self._history: pd.DataFrame = pd.DataFrame()
        self._bars_since_rebalance: int = 0
        self._current_holdings: set[str] = set()

    @classmethod
    def get_param_schema(cls) -> list[StrategyParamSchema]:
        return [
            StrategyParamSchema(
                name="momentum_weight",
                param_type="float",
                default=0.25,
                min=0.0,
                max=1.0,
                description="Weight for momentum factors.",
            ),
            StrategyParamSchema(
                name="value_weight",
                param_type="float",
                default=0.25,
                min=0.0,
                max=1.0,
                description="Weight for valuation factors.",
            ),
            StrategyParamSchema(
                name="quality_weight",
                param_type="float",
                default=0.25,
                min=0.0,
                max=1.0,
                description="Weight for quality/profitability factors.",
            ),
            StrategyParamSchema(
                name="liquidity_weight",
                param_type="float",
                default=0.25,
                min=0.0,
                max=1.0,
                description="Weight for liquidity/volume factors.",
            ),
            StrategyParamSchema(
                name="top_n",
                param_type="int",
                default=20,
                min=1,
                max=500,
                description="Number of top-ranked stocks to hold.",
            ),
            StrategyParamSchema(
                name="lookback_days",
                param_type="int",
                default=63,
                min=5,
                max=252,
                description="Historical window for factor computation.",
            ),
            StrategyParamSchema(
                name="rebalance_freq",
                param_type="int",
                default=5,
                min=1,
                max=252,
                description="Minimum bars between rebalances.",
            ),
        ]

    @property
    def name(self) -> str:
        return "multi_factor_rank"

    def get_params(self) -> dict[str, Any]:
        return {
            "momentum_weight": self.momentum_weight,
            "value_weight": self.value_weight,
            "quality_weight": self.quality_weight,
            "liquidity_weight": self.liquidity_weight,
            "top_n": self.top_n,
            "lookback_days": self.lookback_days,
            "rebalance_freq": self.rebalance_freq,
        }

    def on_init(self, context: Any) -> None:
        """Initialize strategy state."""
        self._history = pd.DataFrame()
        self._bars_since_rebalance = 0
        self._current_holdings = set()

    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        """Process a single bar.

        This strategy operates on a **multi-symbol universe** and is
        designed to be called once per rebalance period with the full
        universe snapshot. For single-bar streaming, it accumulates
        history and triggers rebalancing when enough bars have passed.

        Args:
            context: Strategy context with ``universe`` (list of symbols)
                and ``get_history(symbol, days)`` method.
            bar: Current market bar. In multi-symbol mode, ``bar`` may
                be a DataFrame of all symbols for the current date.

        Returns:
            Signal for the current symbol if it should be bought/sold,
            or ``None`` if no action.
        """
        # In a real backtest engine, bar would be a single symbol's bar.
        # For multi-factor ranking, we need the full universe snapshot.
        # This implementation assumes ``bar`` is a dict/Series for one symbol
        # and the strategy accumulates history, then rebalances periodically.
        row = self._extract_bar(bar)
        if row is None:
            return None

        self._history = pd.concat(
            [self._history, pd.DataFrame([row])],
            ignore_index=True,
        )
        self._bars_since_rebalance += 1

        # Need enough history
        if len(self._history) < self.lookback_days:
            return None

        # Only rebalance at specified frequency
        if self._bars_since_rebalance < self.rebalance_freq:
            return None

        # For a full implementation, the backtest engine would pass
        # the entire universe DataFrame. Here we demonstrate the
        # ranking logic on a single-symbol basis.
        # In practice, this strategy should be used with a portfolio-level
        # rebalancer that calls ``rank_universe()``.
        symbol = row["symbol"]
        score = self._compute_score(self._history)

        # Simplified: if score is in top percentile, buy; else sell
        # In a full implementation, the engine would rank all symbols
        # and generate signals for each.
        threshold = 0.8  # top 20th percentile
        is_top = score >= threshold

        signal: Optional[Signal] = None
        if is_top and symbol not in self._current_holdings:
            signal = Signal(
                symbol=symbol,
                side="buy",
                weight=self.position_pct,
                reason=(
                    f"Multi-factor rank score {score:.4f} >= threshold "
                    f"({threshold:.4f}). Weights: "
                    f"momentum={self.momentum_weight}, "
                    f"value={self.value_weight}, "
                    f"quality={self.quality_weight}, "
                    f"liquidity={self.liquidity_weight}"
                ),
            )
            self._current_holdings.add(symbol)
        elif not is_top and symbol in self._current_holdings:
            signal = Signal(
                symbol=symbol,
                side="sell",
                weight=self.position_pct,
                reason=(
                    f"Multi-factor rank score {score:.4f} < threshold "
                    f"({threshold:.4f}). Dropping from portfolio."
                ),
            )
            self._current_holdings.discard(symbol)

        self._bars_since_rebalance = 0
        return signal

    def rank_universe(self, universe_df: pd.DataFrame) -> pd.DataFrame:
        """Rank a full universe of stocks by composite factor score.

        This is the primary interface for portfolio-level rebalancing.

        Args:
            universe_df: DataFrame with columns ``symbol``, ``date``,
                ``close``, ``volume``, ``pe``, ``pb``, ``roe``,
                ``revenue_growth``, etc. One row per symbol per date.

        Returns:
            DataFrame with added columns ``momentum_score``, ``value_score``,
            ``quality_score``, ``liquidity_score``, ``composite_score``, ``rank``.
        """
        df = universe_df.copy()

        # Compute cross-sectional z-scores for each factor
        df["momentum_score"] = self._zscore(
            df.groupby("date")["close"].transform(
                lambda x: x.iloc[-1] / x.iloc[0] - 1
                if len(x) >= 2 else 0.0
            )
        )
        df["value_score"] = self._zscore(
            -df["pe"].replace([np.inf, -np.inf], np.nan)
        )
        df["quality_score"] = self._zscore(df["roe"])
        df["liquidity_score"] = self._zscore(df["volume"])

        # Composite score
        df["composite_score"] = (
            self.momentum_weight * df["momentum_score"].fillna(0)
            + self.value_weight * df["value_score"].fillna(0)
            + self.quality_weight * df["quality_score"].fillna(0)
            + self.liquidity_weight * df["liquidity_score"].fillna(0)
        )

        # Rank within each date
        df["rank"] = df.groupby("date")["composite_score"].rank(
            method="first", ascending=False
        )
        return df

    def _compute_score(self, history: pd.DataFrame) -> float:
        """Compute composite score for a single symbol from its history."""
        if len(history) < 2:
            return 0.0

        closes = history["close"].values
        volumes = history["volume"].values

        momentum = (closes[-1] / closes[0]) - 1.0
        liquidity = float(np.mean(volumes[-20:])) if len(volumes) >= 20 else 0.0

        # Normalize to [0, 1] using sigmoid-like scaling
        momentum_norm = np.tanh(momentum * 10)
        liquidity_norm = np.tanh(liquidity / 1e6)

        # Simplified: equal weight if no fundamental data available
        score = (
            self.momentum_weight * momentum_norm
            + self.liquidity_weight * liquidity_norm
        )
        return float(score)

    @staticmethod
    def _zscore(series: pd.Series) -> pd.Series:
        """Compute cross-sectional z-score, handling NaN and zero std."""
        mean = series.mean()
        std = series.std()
        if std == 0 or pd.isna(std):
            return pd.Series(0.0, index=series.index)
        return (series - mean) / std

    def _extract_bar(self, bar: Any) -> Optional[dict[str, Any]]:
        """Normalize bar input to a plain dictionary."""
        if isinstance(bar, dict):
            return {
                "symbol": bar.get("symbol", bar.get("order_book_id")),
                "date": bar.get("date", bar.get("datetime")),
                "close": float(bar["close"]),
                "volume": float(bar.get("volume", 0)),
                "pe": float(bar.get("pe", np.nan)),
                "pb": float(bar.get("pb", np.nan)),
                "roe": float(bar.get("roe", np.nan)),
            }
        if isinstance(bar, pd.Series):
            return {
                "symbol": bar.get("symbol", bar.get("order_book_id")),
                "date": bar.get("date", bar.name),
                "close": float(bar["close"]),
                "volume": float(bar.get("volume", 0)),
                "pe": float(bar.get("pe", np.nan)),
                "pb": float(bar.get("pb", np.nan)),
                "roe": float(bar.get("roe", np.nan)),
            }
        symbol = getattr(bar, "symbol", getattr(bar, "order_book_id", None))
        date = getattr(bar, "date", getattr(bar, "datetime", None))
        close = getattr(bar, "close", None)
        if symbol is None or close is None:
            return None
        return {
            "symbol": str(symbol),
            "date": str(date) if date is not None else None,
            "close": float(close),
            "volume": float(getattr(bar, "volume", 0)),
            "pe": float(getattr(bar, "pe", np.nan)),
            "pb": float(getattr(bar, "pb", np.nan)),
            "roe": float(getattr(bar, "roe", np.nan)),
        }
