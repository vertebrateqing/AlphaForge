"""Unit tests for ICAnalyzer — TDD Red phase."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.validation.ic_analyzer import ICAnalyzer, _get_verdict


def _make_correlated_data(
    n_dates: int = 100,
    n_stocks: int = 50,
    true_ic: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    np.random.seed(seed)
    dates = (
        pd.date_range("2023-01-01", periods=n_dates, freq="B")
        .strftime("%Y-%m-%d")
        .tolist()
    )
    factor = pd.DataFrame(
        np.random.randn(n_dates, n_stocks),
        index=dates,
        columns=[f"S{i}" for i in range(n_stocks)],
    )
    noise = np.random.randn(n_dates, n_stocks)
    returns_arr = true_ic * factor.values + np.sqrt(max(1 - true_ic**2, 0)) * noise
    returns = pd.DataFrame(returns_arr, index=dates, columns=factor.columns)
    return factor, returns


def test_ic_analyzer_positive_ic() -> None:
    factor, returns = _make_correlated_data(true_ic=0.15)
    analyzer = ICAnalyzer()
    report = analyzer.compute("test_factor", factor, returns)
    assert report.ic_mean > 0.05
    assert report.icir > 0.3
    assert report.positive_ratio > 0.55


def test_ic_analyzer_zero_ic() -> None:
    factor, _ = _make_correlated_data(true_ic=0.0, seed=1)
    _, returns = _make_correlated_data(true_ic=0.0, seed=99)
    analyzer = ICAnalyzer()
    report = analyzer.compute("noise_factor", factor, returns)
    assert abs(report.ic_mean) < 0.05


def test_ic_series_length() -> None:
    factor, returns = _make_correlated_data(n_dates=50)
    analyzer = ICAnalyzer()
    report = analyzer.compute("f", factor, returns)
    assert len(report.ic_series) <= 50
    assert all("date" in d and "ic" in d for d in report.ic_series)


def test_ic_verdict_thresholds() -> None:
    assert _get_verdict(ic_mean=0.06, icir=0.6, pos_ratio=0.65, p_value=0.005) == "strong"
    assert _get_verdict(ic_mean=0.04, icir=0.35, pos_ratio=0.57, p_value=0.03) == "moderate"
    assert _get_verdict(ic_mean=0.015, icir=0.15, pos_ratio=0.52, p_value=0.08) == "weak"
    assert _get_verdict(ic_mean=0.005, icir=0.05, pos_ratio=0.48, p_value=0.5) == "invalid"


def test_ic_report_has_all_fields() -> None:
    factor, returns = _make_correlated_data(n_dates=30)
    analyzer = ICAnalyzer()
    report = analyzer.compute("f", factor, returns)
    assert report.factor_name == "f"
    assert report.method in ("pearson", "spearman")
    assert isinstance(report.ic_mean, float)
    assert isinstance(report.ic_std, float)
    assert isinstance(report.icir, float)
    assert 0.0 <= report.positive_ratio <= 1.0
    assert report.verdict in ("strong", "moderate", "weak", "invalid")


def test_ic_spearman_vs_pearson() -> None:
    """Both methods should return results; spearman is default."""
    factor, returns = _make_correlated_data(n_dates=50)
    analyzer = ICAnalyzer()
    report_sp = analyzer.compute("f", factor, returns, method="spearman")
    report_pe = analyzer.compute("f", factor, returns, method="pearson")
    assert report_sp.method == "spearman"
    assert report_pe.method == "pearson"


def test_ic_skips_dates_with_few_valid_pairs() -> None:
    """Dates with fewer than 10 valid pairs should be skipped."""
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=30, freq="B").strftime("%Y-%m-%d").tolist()
    # Only 5 valid stocks
    factor = pd.DataFrame(
        np.random.randn(30, 5),
        index=dates,
        columns=[f"S{i}" for i in range(5)],
    )
    returns = pd.DataFrame(
        np.random.randn(30, 5),
        index=dates,
        columns=factor.columns,
    )
    analyzer = ICAnalyzer()
    # Should not crash — just return empty/invalid IC
    report = analyzer.compute("sparse", factor, returns)
    assert report.verdict in ("strong", "moderate", "weak", "invalid")
