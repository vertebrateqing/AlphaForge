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
        """Built-in factors removed. Use QlibFactorStore for Alpha158/360.
        LLM-generated factors are registered dynamically via register().
        """
        pass

    @classmethod
    def with_builtins(cls, db: Any = None) -> "FactorStore":
        """Create FactorStore with the old 16 built-in factors registered.
        Used for backward compatibility and testing only.
        """
        store = cls(db=db)
        builtins = [
            # ── 动量因子 ──
            ("momentum_5d",    "price_volume", "5-day price momentum",  _momentum(5)),
            ("momentum_20d",   "price_volume", "20-day price momentum", _momentum(20)),
            ("momentum_60d",   "price_volume", "60-day price momentum", _momentum(60)),
            ("momentum_12_1m", "price_volume",
             "12-1 month momentum (skips last month to avoid reversal)",
             _momentum_12_1()),
            # ── 波动率因子 ──
            ("volatility_20d",     "price_volume", "20-day rolling volatility", _volatility(20)),
            ("volatility_60d",     "price_volume", "60-day rolling volatility", _volatility(60)),
            ("downside_vol_20d",   "price_volume", "20-day downside volatility", _downside_volatility(20)),
            ("max_drawdown_20d",   "price_volume", "Rolling 20-day max drawdown", _max_drawdown_factor(20)),
            # ── 技术指标 ──
            ("rsi_14",         "price_volume", "14-period RSI",           _rsi(14)),
            ("macd_signal",    "price_volume", "MACD signal line (12,26,9)", _macd_signal()),
            ("bollinger_pct",  "price_volume", "Price position within Bollinger Bands [0,1]", _bollinger_pct()),
            ("price_to_ma20",  "price_volume", "Close / 20-day MA",       _price_to_ma(20)),
            ("price_to_ma60",  "price_volume", "Close / 60-day MA",       _price_to_ma(60)),
            # ── 成交量因子 ──
            ("volume_ratio_5d",  "price_volume", "5d avg volume / 20d avg volume",  _volume_ratio()),
            ("high_low_range_5d","price_volume", "(High-Low)/Low rolling 5 days",   _hl_range(5)),
            ("turnover_proxy",   "price_volume", "Proxy turnover: volume / 20d avg",_turnover_proxy()),
        ]
        for name, category, desc, fn in builtins:
            store.register(name, category, fn, description=desc)
        return store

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
        normalize: bool = False,
    ) -> pd.DataFrame:
        """Compute multiple factors, return DataFrame with factor columns.

        Args:
            normalize: If True, apply MAD winsorization + z-score to each factor series.
        """
        result: dict[str, pd.Series] = {}
        for name in names:
            try:
                series = self.compute(name, bars, params)
                if normalize:
                    series = _mad_winsorize(series)
                result[name] = series
            except Exception as exc:
                logger.warning("Skipping factor '%s': %s", name, exc)
        return pd.DataFrame(result)

    def compute_tsic(
        self,
        name: str,
        bars: pd.DataFrame,
        forward_days: int = 5,
    ) -> dict[str, float]:
        """Compute time-series IC (TSIC) for a single stock.

        M3 fix: renamed from compute_ic to compute_tsic to clarify what is being
        computed. TSIC measures the correlation between a factor's time series and
        forward returns for ONE stock over time. It is NOT cross-sectional IC (CSIC),
        which measures how well a factor ranks stocks on a SINGLE date.
        Use mine_factors_by_ic() in loop_runner.py for proper CSIC computation.
        """
        factor = self.compute(name, bars)
        if factor.empty or len(bars) < forward_days + 5:
            return {"ic": 0.0, "icir": 0.0, "rank_ic": 0.0, "rank_icir": 0.0}

        closes = bars["close"].reset_index(drop=True)
        fwd_returns = closes.shift(-forward_days) / closes - 1.0

        factor_aligned = factor.reset_index(drop=True)
        common_idx = factor_aligned.dropna().index.intersection(fwd_returns.dropna().index)

        if len(common_idx) < 10:
            return {"ic": 0.0, "icir": 0.0, "rank_ic": 0.0, "rank_icir": 0.0}

        f = factor_aligned[common_idx]
        r = fwd_returns[common_idx]

        ic = float(f.corr(r))
        rank_ic = float(f.rank().corr(r.rank()))
        if np.isnan(ic):
            ic = 0.0
        if np.isnan(rank_ic):
            rank_ic = 0.0

        return {
            "ic": round(ic, 6),
            "icir": round(ic / max(abs(ic), 0.001), 4),
            "rank_ic": round(rank_ic, 6),
            "rank_icir": round(rank_ic / max(abs(rank_ic), 0.001), 4),
        }

    def compute_ic(self, name: str, bars: pd.DataFrame, forward_days: int = 5) -> dict[str, float]:
        """Backward-compat alias for compute_tsic(). Prefer compute_tsic() explicitly."""
        return self.compute_tsic(name, bars, forward_days)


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


def _momentum_12_1() -> Callable[..., pd.Series]:
    """Standard 12-1 momentum: 12-month return excluding most recent month.

    Avoids short-term reversal by skipping the last 21 trading days.
    close[t-252] to close[t-21] / close[t-252] - 1
    """
    def compute(bars: pd.DataFrame, **_: Any) -> pd.Series:
        closes = bars["close"].reset_index(drop=True).astype(float)
        # Need at least 252 + 21 bars; result starts from bar 252
        lagged_end   = closes.shift(21)     # close 21 days ago
        lagged_start = closes.shift(252)    # close 252 days ago
        return lagged_end / lagged_start.replace(0, np.nan) - 1.0
    return compute


def _downside_volatility(period: int) -> Callable[..., pd.Series]:
    """Downside volatility: std of negative returns only."""
    def compute(bars: pd.DataFrame, **_: Any) -> pd.Series:
        closes  = bars["close"].reset_index(drop=True).astype(float)
        returns = closes.pct_change()
        def _dv(window: Any) -> float:
            neg = window[window < 0]
            return float(neg.std()) if len(neg) > 1 else 0.0
        return returns.rolling(period).apply(_dv, raw=False)
    return compute


def _max_drawdown_factor(period: int) -> Callable[..., pd.Series]:
    """Rolling max drawdown over `period` bars."""
    def compute(bars: pd.DataFrame, **_: Any) -> pd.Series:
        closes = bars["close"].reset_index(drop=True).astype(float)
        def _mdd(window: Any) -> float:
            peak = window.cummax()
            dd   = (window - peak) / peak.replace(0, np.nan)
            return float(dd.min())
        return closes.rolling(period).apply(_mdd, raw=False)
    return compute


# ---------------------------------------------------------------------------
# MAD (Median Absolute Deviation) winsorization + z-score normalisation
# ---------------------------------------------------------------------------

def _mad_winsorize(series: pd.Series, n_mad: float = 3.0) -> pd.Series:
    """Apply MAD winsorization then z-score normalisation to a Series.

    Standard A-share quant approach:
      1. Compute median M and MAD = median(|x - M|)
      2. Clip values to [M - n_mad*MAD, M + n_mad*MAD]
      3. Z-score the clipped series

    Returns normalised Series with same index. NaN rows preserved.
    """
    valid = series.dropna()
    if len(valid) < 5:
        return series

    median = float(valid.median())
    mad    = float((valid - median).abs().median())

    if mad < 1e-10:
        # All values equal after median → simple z-score
        std = float(valid.std())
        if std < 1e-10:
            return pd.Series(0.0, index=series.index)
        return (series - median) / std

    lower = median - n_mad * mad
    upper = median + n_mad * mad
    clipped = series.clip(lower=lower, upper=upper)

    mu  = float(clipped.mean())
    std = float(clipped.std())
    if std < 1e-10:
        return pd.Series(0.0, index=series.index)

    return (clipped - mu) / std
