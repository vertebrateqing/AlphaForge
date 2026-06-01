"""Unit tests for the FactorStore."""

from __future__ import annotations

import pandas as pd
import pytest

from app.research.factor_store import FactorStore


def _make_bars(n: int = 100, start_price: float = 50.0) -> pd.DataFrame:
    """Create synthetic OHLCV bars for factor computation."""
    close = start_price
    rows = []
    for i in range(n):
        close = close * (1 + (i % 7 - 3) * 0.001)
        rows.append(
            {
                "date": f"2022-{(i // 30 + 1):02d}-{(i % 28 + 1):02d}",
                "open": close * 0.99,
                "high": close * 1.01,
                "low": close * 0.98,
                "close": close,
                "volume": 500_000 + i * 1_000,
            }
        )
    return pd.DataFrame(rows)


class TestFactorStore:
    @pytest.fixture
    def store(self) -> FactorStore:
        # FactorStore.__init__ no longer registers built-ins (Qlib migration).
        # Use with_builtins() to get the legacy 16 built-in factors for these tests.
        return FactorStore.with_builtins()

    def test_list_factors_returns_builtins(self, store: FactorStore) -> None:
        factors = store.list_factors()
        names = {f["name"] for f in factors}
        assert "momentum_20d" in names
        assert "rsi_14" in names
        assert "macd_signal" in names
        assert "bollinger_pct" in names
        assert len(factors) >= 9

    def test_list_factors_by_category(self, store: FactorStore) -> None:
        factors = store.list_factors(category="price_volume")
        assert len(factors) > 0
        assert all(f["category"] == "price_volume" for f in factors)

    def test_compute_momentum_20d(self, store: FactorStore) -> None:
        bars = _make_bars(60)
        result = store.compute("momentum_20d", bars)
        assert isinstance(result, pd.Series)
        assert len(result) == len(bars)
        # First 20 should be NaN (not enough history)
        assert result.iloc[:20].isna().sum() > 0

    def test_compute_rsi(self, store: FactorStore) -> None:
        bars = _make_bars(60)
        result = store.compute("rsi_14", bars)
        assert isinstance(result, pd.Series)
        valid = result.dropna()
        # RSI should be in [0, 100]
        assert (valid >= 0).all()
        assert (valid <= 100).all()

    def test_compute_batch(self, store: FactorStore) -> None:
        bars = _make_bars(80)
        names = ["momentum_5d", "rsi_14", "volatility_20d"]
        df = store.compute_batch(names, bars)
        assert isinstance(df, pd.DataFrame)
        assert set(df.columns) == set(names)
        assert len(df) == len(bars)

    def test_compute_unknown_factor_raises(self, store: FactorStore) -> None:
        bars = _make_bars(40)
        with pytest.raises(Exception):
            store.compute("not_a_real_factor", bars)

    def test_register_custom_factor(self, store: FactorStore) -> None:
        def my_factor(bars: pd.DataFrame, **_: object) -> pd.Series:
            return bars["close"].rolling(3).mean()

        store.register("my_custom", "custom", my_factor, "Rolling 3-day mean")
        factors = store.list_factors()
        assert any(f["name"] == "my_custom" for f in factors)
        bars = _make_bars(30)
        result = store.compute("my_custom", bars)
        assert isinstance(result, pd.Series)

    def test_ic_computation(self, store: FactorStore) -> None:
        bars = _make_bars(100)
        ic_result = store.compute_ic("momentum_5d", bars, forward_days=5)
        assert "ic" in ic_result
        assert "rank_ic" in ic_result
        assert isinstance(ic_result["ic"], float)
