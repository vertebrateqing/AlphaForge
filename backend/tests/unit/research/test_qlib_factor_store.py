"""Unit tests for QlibFactorStore."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

import app.research.qlib_factor_store as _qfs_mod
from app.research.qlib_factor_store import (
    ALPHA158_FIELDS,
    ALPHA360_FIELDS,
    QlibFactorStore,
)


@pytest.fixture(autouse=True)
def reset_qlib_singleton():
    """Reset the module-level _QLIB_INITIALIZED singleton before each test."""
    _qfs_mod._QLIB_INITIALIZED = False
    yield
    _qfs_mod._QLIB_INITIALIZED = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_bars(n: int = 60, base_price: float = 10.0) -> pd.DataFrame:
    dates = pd.date_range("2023-01-03", periods=n, freq="B")
    close = base_price + np.arange(n, dtype=float) * 0.1
    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": close * 0.99,
            "high": close * 1.01,
            "low": close * 0.98,
            "close": close,
            "volume": 1_000_000 + np.arange(n) * 1000,
        }
    )


def _make_store_no_qlib(tmp_path: Path) -> QlibFactorStore:
    """Return a QlibFactorStore whose data dir does not contain calendars/day.txt."""
    return QlibFactorStore(qlib_dir=str(tmp_path / "nonexistent"))


# ---------------------------------------------------------------------------
# Test: _try_init_qlib when dir does not exist
# ---------------------------------------------------------------------------


class TestTryInitQlib:
    def test_not_ready_when_dir_missing(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        assert store.is_ready is False

    def test_not_ready_when_calendar_missing(self, tmp_path: Path) -> None:
        # Create instruments dir but NOT calendars/day.txt
        (tmp_path / "instruments").mkdir(parents=True)
        store = QlibFactorStore(qlib_dir=str(tmp_path))
        assert store.is_ready is False

    def test_not_ready_when_qlib_import_fails(self, tmp_path: Path) -> None:
        """Simulate environment where pyqlib is not installed."""
        with patch.dict("sys.modules", {"qlib": None}):
            store = QlibFactorStore(qlib_dir=str(tmp_path))
        assert store.is_ready is False

    def test_no_exception_when_dir_missing(self, tmp_path: Path) -> None:
        """Constructor must not raise even if data dir is absent."""
        try:
            _make_store_no_qlib(tmp_path)
        except Exception as exc:
            pytest.fail(f"QlibFactorStore.__init__ raised unexpectedly: {exc}")

    def test_no_exception_when_qlib_not_installed(self, tmp_path: Path) -> None:
        with patch.dict("sys.modules", {"qlib": None}):
            try:
                QlibFactorStore(qlib_dir=str(tmp_path))
            except Exception as exc:
                pytest.fail(f"QlibFactorStore.__init__ raised unexpectedly: {exc}")


# ---------------------------------------------------------------------------
# Test: compute_alpha158 returns empty DataFrame when not ready
# ---------------------------------------------------------------------------


class TestComputeAlpha158:
    def test_returns_empty_dataframe_when_not_ready(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        result = store.compute_alpha158(
            instruments=["000001"],
            start_time="2023-01-01",
            end_time="2023-12-31",
        )
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_no_exception_when_not_ready(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        try:
            store.compute_alpha158(["000001"], "2023-01-01", "2023-12-31")
        except Exception as exc:
            pytest.fail(f"compute_alpha158 raised unexpectedly: {exc}")

    def test_returns_empty_on_qlib_internal_error(self, tmp_path: Path) -> None:
        """Even if _qlib_ready is True but Alpha158 import fails, return empty."""
        store = _make_store_no_qlib(tmp_path)
        store._qlib_ready = True  # force ready flag
        with patch.dict("sys.modules", {"qlib.contrib.data.handler": None}):
            result = store.compute_alpha158(["000001"], "2023-01-01", "2023-12-31")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_optional_fit_time_defaults_to_start_end(self, tmp_path: Path) -> None:
        """fit_start_time / fit_end_time optional args should default gracefully."""
        store = _make_store_no_qlib(tmp_path)
        # Just check it doesn't raise (store is not ready, so returns empty)
        result = store.compute_alpha158(
            ["000001"],
            "2023-01-01",
            "2023-12-31",
            fit_start_time=None,
            fit_end_time=None,
        )
        assert isinstance(result, pd.DataFrame)


# ---------------------------------------------------------------------------
# Test: compute_alpha360 returns empty DataFrame when not ready
# ---------------------------------------------------------------------------


class TestComputeAlpha360:
    def test_returns_empty_dataframe_when_not_ready(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        result = store.compute_alpha360(
            instruments=["000001"],
            start_time="2023-01-01",
            end_time="2023-12-31",
        )
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_no_exception_when_not_ready(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        try:
            store.compute_alpha360(["000001"], "2023-01-01", "2023-12-31")
        except Exception as exc:
            pytest.fail(f"compute_alpha360 raised unexpectedly: {exc}")

    def test_returns_empty_on_qlib_internal_error(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        store._qlib_ready = True
        with patch.dict("sys.modules", {"qlib.contrib.data.handler": None}):
            result = store.compute_alpha360(["000001"], "2023-01-01", "2023-12-31")
        assert isinstance(result, pd.DataFrame)
        assert result.empty


# ---------------------------------------------------------------------------
# Test: register_llm_factor
# ---------------------------------------------------------------------------


class TestRegisterLlmFactor:
    def test_stores_callable(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        fn = lambda bars: bars["close"]  # noqa: E731
        store.register_llm_factor("my_factor", fn)
        assert "my_factor" in store._llm_factors

    def test_stored_callable_is_callable(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        fn = MagicMock(return_value=pd.Series([1.0, 2.0]))
        store.register_llm_factor("test_fn", fn)
        assert callable(store._llm_factors["test_fn"])

    def test_register_multiple_factors(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        for i in range(5):
            store.register_llm_factor(f"factor_{i}", lambda b: b["close"])
        assert len(store._llm_factors) == 5

    def test_register_overwrites_existing_name(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        fn1 = lambda b: b["close"]  # noqa: E731
        fn2 = lambda b: b["open"]   # noqa: E731
        store.register_llm_factor("dup", fn1)
        store.register_llm_factor("dup", fn2)
        assert store._llm_factors["dup"] is fn2

    def test_description_parameter_accepted(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        # Should not raise
        store.register_llm_factor(
            "described_factor", lambda b: b["close"], description="A test factor"
        )
        assert "described_factor" in store._llm_factors


# ---------------------------------------------------------------------------
# Test: list_factors
# ---------------------------------------------------------------------------


class TestListFactors:
    def test_alpha158_returns_158_names(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        names = store.list_factors("alpha158")
        assert len(names) == 158, f"Expected 158 Alpha158 factors, got {len(names)}"

    def test_alpha360_returns_360_names(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        names = store.list_factors("alpha360")
        assert len(names) == 360, f"Expected 360 Alpha360 factors, got {len(names)}"

    def test_alpha158_names_are_strings(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        names = store.list_factors("alpha158")
        assert all(isinstance(n, str) for n in names)

    def test_alpha360_names_are_strings(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        names = store.list_factors("alpha360")
        assert all(isinstance(n, str) for n in names)

    def test_alpha158_contains_kbar_factors(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        names = store.list_factors("alpha158")
        for kbar in ["KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT", "KSFT2"]:
            assert kbar in names, f"KBAR factor {kbar} missing from alpha158"

    def test_alpha158_contains_price_factors(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        names = store.list_factors("alpha158")
        for price_f in ["OPEN0", "HIGH0", "LOW0", "VWAP0"]:
            assert price_f in names

    def test_alpha158_contains_rolling_factors(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        names = store.list_factors("alpha158")
        for win in [5, 10, 20, 30, 60]:
            assert f"ROC{win}" in names
            assert f"MA{win}" in names
            assert f"STD{win}" in names

    def test_alpha360_contains_close_fields(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        names = store.list_factors("alpha360")
        for d in range(60):
            assert f"CLOSE{d}" in names

    def test_alpha360_contains_volume_fields(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        names = store.list_factors("alpha360")
        for d in range(60):
            assert f"VOLUME{d}" in names

    def test_combined_includes_llm_factors(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        store.register_llm_factor("my_llm_factor", lambda b: b["close"])
        names = store.list_factors("combined")
        assert "my_llm_factor" in names
        # Also includes alpha158 base
        assert "KMID" in names

    def test_alpha158_no_duplicates(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        names = store.list_factors("alpha158")
        assert len(names) == len(set(names)), "Duplicate names found in alpha158"

    def test_alpha360_no_duplicates(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        names = store.list_factors("alpha360")
        assert len(names) == len(set(names)), "Duplicate names found in alpha360"


# ---------------------------------------------------------------------------
# Test: module-level ALPHA158_FIELDS and ALPHA360_FIELDS
# ---------------------------------------------------------------------------


class TestModuleLevelConstants:
    def test_alpha158_fields_length(self) -> None:
        assert len(ALPHA158_FIELDS) == 158

    def test_alpha360_fields_length(self) -> None:
        assert len(ALPHA360_FIELDS) == 360


# ---------------------------------------------------------------------------
# Test: graceful fallback — no Qlib — never raises
# ---------------------------------------------------------------------------


class TestGracefulFallback:
    def test_compute_combined_returns_empty_when_not_ready_no_bars(
        self, tmp_path: Path
    ) -> None:
        store = _make_store_no_qlib(tmp_path)
        result = store.compute_combined(
            instruments=["000001"],
            start_time="2023-01-01",
            end_time="2023-12-31",
        )
        assert isinstance(result, pd.DataFrame)

    def test_compute_combined_no_exception_without_qlib(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        try:
            store.compute_combined(
                instruments=["000001", "000002"],
                start_time="2023-01-01",
                end_time="2023-12-31",
                bars_dict={"000001": _make_bars(), "000002": _make_bars(base_price=20.0)},
                factor_set="alpha158",
                include_llm_factors=True,
            )
        except Exception as exc:
            pytest.fail(f"compute_combined raised unexpectedly: {exc}")

    def test_is_ready_false_never_raises(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        _ = store.is_ready  # should not raise

    def test_with_fallback_factor_store(self, tmp_path: Path) -> None:
        """When a fallback FactorStore is provided and Qlib is not ready,
        compute_combined should call the fallback and return a DataFrame."""
        from app.research.factor_store import FactorStore

        fallback = FactorStore()
        store = QlibFactorStore(
            qlib_dir=str(tmp_path / "nonexistent"),
            fallback_factor_store=fallback,
        )
        bars = {"000001": _make_bars(n=100)}
        # Should not raise; may return empty or fallback result
        result = store.compute_combined(
            instruments=["000001"],
            start_time="2023-01-01",
            end_time="2023-12-31",
            bars_dict=bars,
        )
        assert isinstance(result, pd.DataFrame)

    def test_llm_factor_invoked_via_compute_combined(self, tmp_path: Path) -> None:
        """LLM factor compute_fn should be called when bars_dict is provided."""
        store = _make_store_no_qlib(tmp_path)
        call_count = {"n": 0}

        def counting_factor(bars: pd.DataFrame) -> pd.Series:
            call_count["n"] += 1
            return bars["close"].rename("counting_factor")

        store.register_llm_factor("counting_factor", counting_factor)
        bars = {"000001": _make_bars(n=30), "000002": _make_bars(n=30, base_price=20.0)}
        # Even though Qlib is not ready, the LLM factor path runs when bars_dict given
        # (but qlib features will be empty so we just confirm no exception)
        try:
            store.compute_combined(
                instruments=list(bars.keys()),
                start_time="2023-01-03",
                end_time="2023-03-15",
                bars_dict=bars,
                include_llm_factors=True,
            )
        except Exception as exc:
            pytest.fail(f"compute_combined raised unexpectedly: {exc}")

    def test_unknown_factor_set_falls_back_to_alpha158(self, tmp_path: Path) -> None:
        store = _make_store_no_qlib(tmp_path)
        # Should not raise with unknown factor_set
        try:
            store.compute_combined(
                instruments=["000001"],
                start_time="2023-01-01",
                end_time="2023-12-31",
                factor_set="unknown_set",
            )
        except Exception as exc:
            pytest.fail(f"compute_combined raised unexpectedly: {exc}")
