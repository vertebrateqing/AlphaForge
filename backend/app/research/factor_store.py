"""Factor registry and computation engine."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FACTORS_COLLECTION = "factors"


class FactorNotFoundError(Exception):
    pass


class FactorStore:
    """Registry and computation engine for quantitative factors."""

    def __init__(self, db: Any = None) -> None:
        self._db = db
        self._registry: dict[str, dict[str, Any]] = {}
        self._fns: dict[str, Callable[..., pd.Series]] = {}
        self._register_builtins()

    def _register_builtins(self) -> None:
        """Register all built-in factors."""
        builtins = [
            ("momentum_20d", "price_volume", "20-day price momentum", _momentum(20)),
            ("momentum_5d", "price_volume", "5-day price momentum", _momentum(5)),
            ("volatility_20d", "price_volume", "20-day rolling volatility of returns", _volatility(20)),
            ("volume_ratio_5d", "price_volume", "5-day avg volume / 20-day avg volume", _volume_ratio()),
            ("rsi_14", "price_volume", "14-period RSI", _rsi(14)),
            ("macd_signal", "price_volume", "MACD signal line (12,26,9)", _macd_signal()),
            ("bollinger_pct", "price_volume", "Price position within Bollinger Bands [0,1]", _bollinger_pct()),
            ("price_to_ma20", "price_volume", "Close / 20-day simple moving average", _price_to_ma(20)),
            ("high_low_range_5d", "price_volume", "(High-Low)/Low rolling over 5 days", _hl_range(5)),
            ("turnover_proxy", "price_volume", "Proxy turnover: volume / 20d avg volume", _turnover_proxy()),
        ]
        for name, category, desc, fn in builtins:
            self._registry[name] = {
                "name": name,
                "category": category,
                "description": desc,
                "params_schema": None,
                "created_at": datetime.utcnow().isoformat(),
            }
            self._fns[name] = fn

    def register(
        self,
        name: str,
        category: str,
        compute_fn: Callable[..., pd.Series],
        description: str = "",
        params_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Register a custom factor. Idempotent by name."""
        meta = {
            "name": name,
            "category": category,
            "description": description,
            "params_schema": params_schema,
            "created_at": datetime.utcnow().isoformat(),
        }
        self._registry[name] = meta
        self._fns[name] = compute_fn
        return meta

    def get_factor(self, name: str) -> dict[str, Any]:
        if name not in self._registry:
            raise FactorNotFoundError(f"Factor '{name}' not found")
        return self._registry[name]

    def list_factors(self, category: str | None = None) -> list[dict[str, Any]]:
        factors = list(self._registry.values())
        if category:
            factors = [f for f in factors if f["category"] == category]
        return factors

    def compute(
        self,
        name: str,
        bars: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.Series:
        """Compute a single factor for given OHLCV bars."""
        if name not in self._fns:
            raise FactorNotFoundError(f"Factor '{name}' not found")
        try:
            fn = self._fns[name]
            if params:
                return fn(bars, **params)
            return fn(bars)
        except Exception as exc:
            logger.error("Factor computation error for '%s': %s", name, exc)
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        names: list[str],
        bars: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Compute multiple factors, return DataFrame with factor columns."""
        result: dict[str, pd.Series] = {}
        for name in names:
            try:
                series = self.compute(name, bars, params)
                result[name] = series
            except Exception as exc:
                logger.warning("Skipping factor '%s': %s", name, exc)
        return pd.DataFrame(result)

    def compute_ic(
        self,
        name: str,
        bars: pd.DataFrame,
        forward_days: int = 5,
    ) -> dict[str, float]:
        """Compute IC and ICIR for a factor against forward returns."""
        factor = self.compute(name, bars)
        if factor.empty or len(bars) < forward_days + 5:
            return {"ic": 0.0, "icir": 0.0, "rank_ic": 0.0, "rank_icir": 0.0}

        # Forward N-day returns
        closes = bars["close"].reset_index(drop=True)
        fwd_returns = closes.shift(-forward_days) / closes - 1.0

        factor_aligned = factor.reset_index(drop=True)
        common_idx = factor_aligned.dropna().index.intersection(fwd_returns.dropna().index)

        if len(common_idx) < 10:
            return {"ic": 0.0, "icir": 0.0, "rank_ic": 0.0, "rank_icir": 0.0}

        f = factor_aligned[common_idx]
        r = fwd_returns[common_idx]

        # Rolling IC (daily cross-sectional not possible with single stock)
        # Use pearson correlation as IC
        ic = float(f.corr(r))
        rank_ic = float(f.rank().corr(r.rank()))
        if np.isnan(ic):
            ic = 0.0
        if np.isnan(rank_ic):
            rank_ic = 0.0

        return {
            "ic": round(ic, 6),
            "icir": round(ic / max(abs(ic), 0.001), 4),  # simplified ICIR
            "rank_ic": round(rank_ic, 6),
            "rank_icir": round(rank_ic / max(abs(rank_ic), 0.001), 4),
        }


# ---------------------------------------------------------------------------
# Built-in factor compute functions
# ---------------------------------------------------------------------------

def _momentum(period: int) -> Callable[..., pd.Series]:
    def compute(bars: pd.DataFrame, **_: Any) -> pd.Series:
        closes = bars["close"].reset_index(drop=True)
        return closes / closes.shift(period) - 1.0
    return compute


def _volatility(period: int) -> Callable[..., pd.Series]:
    def compute(bars: pd.DataFrame, **_: Any) -> pd.Series:
        closes = bars["close"].reset_index(drop=True)
        returns = closes.pct_change()
        return returns.rolling(period).std()
    return compute


def _volume_ratio() -> Callable[..., pd.Series]:
    def compute(bars: pd.DataFrame, **_: Any) -> pd.Series:
        vol = bars["volume"].reset_index(drop=True)
        return vol.rolling(5).mean() / vol.rolling(20).mean().replace(0, np.nan)
    return compute


def _rsi(period: int) -> Callable[..., pd.Series]:
    def compute(bars: pd.DataFrame, **_: Any) -> pd.Series:
        closes = bars["close"].reset_index(drop=True)
        delta = closes.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        rs = gain / loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))
    return compute


def _macd_signal() -> Callable[..., pd.Series]:
    def compute(bars: pd.DataFrame, **_: Any) -> pd.Series:
        closes = bars["close"].reset_index(drop=True).astype(float)
        ema12 = closes.ewm(span=12, adjust=False).mean()
        ema26 = closes.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()
        return signal
    return compute


def _bollinger_pct() -> Callable[..., pd.Series]:
    def compute(bars: pd.DataFrame, period: int = 20, **_: Any) -> pd.Series:
        closes = bars["close"].reset_index(drop=True).astype(float)
        ma = closes.rolling(period).mean()
        std = closes.rolling(period).std()
        upper = ma + 2 * std
        lower = ma - 2 * std
        pct = (closes - lower) / (upper - lower).replace(0, np.nan)
        return pct.clip(0, 1)
    return compute


def _price_to_ma(period: int) -> Callable[..., pd.Series]:
    def compute(bars: pd.DataFrame, **_: Any) -> pd.Series:
        closes = bars["close"].reset_index(drop=True).astype(float)
        ma = closes.rolling(period).mean()
        return closes / ma.replace(0, np.nan)
    return compute


def _hl_range(period: int) -> Callable[..., pd.Series]:
    def compute(bars: pd.DataFrame, **_: Any) -> pd.Series:
        highs = bars["high"].reset_index(drop=True).astype(float)
        lows = bars["low"].reset_index(drop=True).astype(float)
        range_series = (highs - lows) / lows.replace(0, np.nan)
        return range_series.rolling(period).mean()
    return compute


def _turnover_proxy() -> Callable[..., pd.Series]:
    def compute(bars: pd.DataFrame, **_: Any) -> pd.Series:
        vol = bars["volume"].reset_index(drop=True).astype(float)
        ma20 = vol.rolling(20).mean()
        return vol / ma20.replace(0, np.nan)
    return compute
