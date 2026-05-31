"""Unit tests for StockFilter — TDD Red phase."""

from __future__ import annotations

import pytest
import pandas as pd

from app.selection.filter import StockFilter, FilterConfig


def _make_bars(
    close: float = 10.0,
    volume: float = 1e7,
    amount: float = 1e8,
    n: int = 30,
) -> pd.DataFrame:
    dates = [f"2024-01-{i + 1:02d}" for i in range(n)]
    return pd.DataFrame(
        {
            "date": dates,
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": volume,
            "amount": amount,
        }
    )


def test_filter_passes_normal_stock() -> None:
    f = StockFilter()
    bars = {"600519": _make_bars()}
    result = f.filter(["600519"], bars, FilterConfig())
    assert "600519" in result


def test_filter_excludes_low_price() -> None:
    f = StockFilter()
    bars = {"000001": _make_bars(close=1.5)}
    result = f.filter(["000001"], bars, FilterConfig(min_price=2.0))
    assert "000001" not in result


def test_filter_excludes_high_price() -> None:
    f = StockFilter()
    bars = {"000001": _make_bars(close=600.0)}
    result = f.filter(["000001"], bars, FilterConfig(max_price=500.0))
    assert "000001" not in result


def test_filter_excludes_suspended() -> None:
    f = StockFilter()
    bars = {"000002": _make_bars(volume=0)}
    result = f.filter(["000002"], bars, FilterConfig(exclude_suspended=True))
    assert "000002" not in result


def test_filter_does_not_exclude_suspended_when_disabled() -> None:
    f = StockFilter()
    bars = {"000002": _make_bars(volume=0)}
    result = f.filter(["000002"], bars, FilterConfig(exclude_suspended=False))
    assert "000002" in result


def test_filter_excludes_st() -> None:
    f = StockFilter()
    bars = {"000003": _make_bars()}
    meta = {"000003": {"name": "*ST某某", "list_date": "2000-01-01"}}
    result = f.filter(["000003"], bars, FilterConfig(exclude_st=True), meta)
    assert "000003" not in result


def test_filter_excludes_st_without_asterisk() -> None:
    f = StockFilter()
    bars = {"000003": _make_bars()}
    meta = {"000003": {"name": "ST某某", "list_date": "2000-01-01"}}
    result = f.filter(["000003"], bars, FilterConfig(exclude_st=True), meta)
    assert "000003" not in result


def test_filter_passes_non_st() -> None:
    f = StockFilter()
    bars = {"000003": _make_bars()}
    meta = {"000003": {"name": "正常股票", "list_date": "2000-01-01"}}
    result = f.filter(["000003"], bars, FilterConfig(exclude_st=True), meta)
    assert "000003" in result


def test_filter_excludes_high_recent_return() -> None:
    f = StockFilter()
    # Build 30 bars where close jumps 50% in last 5 days
    closes = [10.0] * 25 + [13.0, 13.5, 14.0, 14.5, 15.0]  # +50% in 5d
    bars_df = _make_bars()
    bars_df["close"] = closes
    result = f.filter(
        ["000004"],
        {"000004": bars_df},
        FilterConfig(max_recent_return_5d=0.25),
    )
    assert "000004" not in result


def test_filter_passes_normal_recent_return() -> None:
    f = StockFilter()
    bars_df = _make_bars(close=10.0)
    result = f.filter(
        ["000004"],
        {"000004": bars_df},
        FilterConfig(max_recent_return_5d=0.25),
    )
    assert "000004" in result


def test_filter_excludes_low_turnover() -> None:
    f = StockFilter()
    # amount = 10 yuan per bar → avg = 10 yuan = 0 million CNY
    bars_df = _make_bars(close=10.0, amount=10.0)
    result = f.filter(
        ["000005"],
        {"000005": bars_df},
        FilterConfig(min_turnover_million=3000.0),
    )
    assert "000005" not in result


def test_filter_empty_bars_excluded() -> None:
    f = StockFilter()
    result = f.filter(["000005"], {"000005": pd.DataFrame()}, FilterConfig())
    assert "000005" not in result


def test_filter_missing_bars_excluded() -> None:
    f = StockFilter()
    # Symbol in universe but not in bars dict
    result = f.filter(["000006"], {}, FilterConfig())
    assert "000006" not in result


def test_filter_multiple_symbols_mixed() -> None:
    f = StockFilter()
    bars = {
        "PASS": _make_bars(close=10.0, amount=1e9),
        "FAIL_PRICE": _make_bars(close=1.0),
    }
    result = f.filter(["PASS", "FAIL_PRICE"], bars, FilterConfig(min_price=2.0))
    assert "PASS" in result
    assert "FAIL_PRICE" not in result


def test_filter_listing_days() -> None:
    f = StockFilter()
    bars_df = _make_bars()
    # list_date is 2024-01-01, as_of last bar ≈ 2024-01-30 → only 29 days
    meta = {"NEW": {"name": "新股", "list_date": "2024-01-01"}}
    result = f.filter(["NEW"], {"NEW": bars_df}, FilterConfig(min_listing_days=365), meta)
    assert "NEW" not in result


def test_filter_old_stock_passes_listing() -> None:
    f = StockFilter()
    bars_df = _make_bars()
    meta = {"OLD": {"name": "老股票", "list_date": "2010-01-01"}}
    result = f.filter(["OLD"], {"OLD": bars_df}, FilterConfig(min_listing_days=365), meta)
    assert "OLD" in result
