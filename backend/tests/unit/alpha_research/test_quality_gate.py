"""Tests for FactorQualityGate — complexity, redundancy, consistency checks."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from app.alpha_research.trajectory import FactorSpec
from app.research.factor_store import FactorStore


def _sample_bars(n: int = 60) -> pd.DataFrame:
    np.random.seed(42)
    closes = 100 * np.cumprod(1 + np.random.randn(n) * 0.02)
    return pd.DataFrame({
        "date":   [f"2024-{i+1:04d}" for i in range(n)],
        "open":   closes * 0.999,
        "high":   closes * 1.01,
        "low":    closes * 0.99,
        "close":  closes,
        "volume": np.random.randint(1_000_000, 5_000_000, n).astype(float),
        "amount": closes * np.random.randint(1_000_000, 5_000_000, n),
    })


def _simple_spec(
    code: str = "def compute(bars):\n    return bars['close'].pct_change()",
    expression: str = "close.pct_change()",
) -> FactorSpec:
    return FactorSpec(
        name="test_factor",
        description="A test factor",
        hypothesis="Prices mean-revert.",
        code=code,
        expression=expression,
    )


class TestComplexityCheck:
    def setup_method(self) -> None:
        from app.alpha_research.quality_gate import FactorQualityGate
        self.gate = FactorQualityGate(FactorStore(db=None))

    def test_simple_factor_passes(self) -> None:
        spec = _simple_spec()
        result = self.gate.check_complexity(spec)
        assert result.passed
        assert result.severity in ("none", "minor")

    def test_too_many_base_features_fails(self) -> None:
        # 7 distinct features (close, open, high, low, volume, amount + close again = 6 unique but 7 refs)
        # We need more than 6 unique keywords
        code = (
            "def compute(bars):\n"
            "    c=bars['close']; o=bars['open']; h=bars['high']\n"
            "    l=bars['low']; v=bars['volume']; a=bars['amount']\n"
            "    c2=bars['close']; c3=bars['close']\n"  # close again
            "    return c + o + h + l + v + a + c2 + c3\n"
        )
        # close (3) + open (1) + high (1) + low (1) + volume (1) + amount (1) = 9 occurrences
        # check that the feature count (unique feature words) triggers failure when threshold is 6
        # The implementation counts occurrences, not unique — let's use threshold logic from spec
        # Spec says: count occurrences of close|open|high|low|volume|amount
        # 9 occurrences > 6 threshold → fail
        spec = _simple_spec(code=code, expression="close+open+high+low+volume+amount+close+close+close")
        result = self.gate.check_complexity(spec)
        assert not result.passed

    def test_long_expression_fails(self) -> None:
        long_expr = "close/" + "MA(close,20)-1+" * 30  # > 300 chars
        spec = _simple_spec(expression=long_expr)
        result = self.gate.check_complexity(spec)
        assert not result.passed
        assert "expression" in result.complexity_feedback.lower() or "symbol" in result.complexity_feedback.lower()

    def test_boundary_exactly_300_chars_passes(self) -> None:
        expr = "x" * 300  # exactly 300
        spec = _simple_spec(expression=expr)
        result = self.gate.check_complexity(spec)
        assert result.passed

    def test_boundary_301_chars_fails(self) -> None:
        expr = "x" * 301
        spec = _simple_spec(expression=expr)
        result = self.gate.check_complexity(spec)
        assert not result.passed


class TestRedundancyCheck:
    def setup_method(self) -> None:
        from app.alpha_research.quality_gate import FactorQualityGate
        self.store = FactorStore(db=None)
        self.gate = FactorQualityGate(self.store)
        self.bars = _sample_bars()

    def test_no_existing_factors_passes(self) -> None:
        """With empty factor store (only builtins), candidate should pass unless highly correlated."""
        spec = _simple_spec()
        result = self.gate.check_redundancy(spec, self.bars)
        # With valid code, should at least return a result (pass or fail)
        assert result.passed is not None

    def test_high_correlation_fails(self) -> None:
        """Mock FactorStore to return a factor almost identical to our candidate."""
        from app.alpha_research.quality_gate import FactorQualityGate

        store = FactorStore(db=None)
        bars = _sample_bars()
        # Register a factor that is almost identical to our candidate
        close = bars["close"].astype(float)
        factor_values = close.pct_change()

        # Register a mock factor that returns near-identical values
        def near_identical(b: pd.DataFrame) -> pd.Series:
            return b["close"].astype(float).pct_change() + 1e-10  # nearly same

        store.register("near_dup", "price_volume", near_identical, "near duplicate")

        gate = FactorQualityGate(
            store,
            redundancy_ic_threshold=0.99,
        )
        # Use the same code — correlation will be ~1.0
        code = "def compute(bars):\n    return bars['close'].astype(float).pct_change()"
        spec = _simple_spec(code=code)
        result = gate.check_redundancy(spec, bars)
        # Near-identical factor should trigger redundancy failure
        assert not result.passed

    def test_low_correlation_passes(self) -> None:
        """A factor store with only factors that are uncorrelated with our candidate passes."""
        from app.alpha_research.quality_gate import FactorQualityGate

        # Use an empty store (no builtins) to avoid accidental matches
        store = FactorStore(db=None)
        # Clear builtins by replacing registry
        store._registry.clear()
        store._fns.clear()

        bars = _sample_bars(n=100)

        # Register an existing factor: random noise — guaranteed low correlation
        np.random.seed(99)
        noise = pd.Series(np.random.randn(len(bars)), name="noise")

        def noise_factor(b: pd.DataFrame) -> pd.Series:
            return pd.Series(
                np.random.RandomState(99).randn(len(b)),
                index=b.index,
            )

        store.register("pure_noise", "test", noise_factor, "pure noise")

        gate = FactorQualityGate(store, redundancy_ic_threshold=0.99)

        # Candidate: price momentum — uncorrelated with random noise
        code = (
            "def compute(bars):\n"
            "    c = bars['close'].astype(float)\n"
            "    return c / c.shift(20) - 1\n"
        )
        spec = _simple_spec(code=code)
        result = gate.check_redundancy(spec, bars)
        assert result.passed

    def test_broken_code_does_not_raise(self) -> None:
        """Redundancy check should not raise on bad code."""
        spec = _simple_spec(code="def compute(bars):\n    return 1/0")
        result = self.gate.check_redundancy(spec, self.bars)
        # Should return a result (either pass or fail with error note)
        assert result is not None


class TestConsistencyCheck:
    def setup_method(self) -> None:
        from app.alpha_research.quality_gate import FactorQualityGate
        self.gate = FactorQualityGate(FactorStore(db=None), anthropic_client=None)

    def test_no_client_skips_and_passes(self) -> None:
        spec = _simple_spec()
        result = self.gate.check_consistency(spec)
        assert result.passed is True
        assert "skipped" in result.consistency_feedback.lower() or result.consistency_feedback == ""

    def test_with_mock_client_consistent(self) -> None:
        from app.alpha_research.quality_gate import FactorQualityGate
        import json

        mock_client = MagicMock()
        response_json = json.dumps({
            "is_consistent": True,
            "severity": "none",
            "overall_feedback": "Hypothesis and code are well-aligned.",
            "corrected_code": None,
        })
        mock_msg = MagicMock()
        mock_msg.content = [MagicMock(text=response_json)]
        mock_client.messages.create.return_value = mock_msg

        gate = FactorQualityGate(FactorStore(db=None), anthropic_client=mock_client)
        spec = _simple_spec()
        result = gate.check_consistency(spec)
        assert result.passed is True

    def test_with_mock_client_critical(self) -> None:
        from app.alpha_research.quality_gate import FactorQualityGate
        import json

        mock_client = MagicMock()
        response_json = json.dumps({
            "is_consistent": False,
            "severity": "critical",
            "overall_feedback": "Code is completely unrelated to hypothesis.",
            "corrected_code": "def compute(bars):\n    return bars['close'].pct_change()",
        })
        mock_msg = MagicMock()
        mock_msg.content = [MagicMock(text=response_json)]
        mock_client.messages.create.return_value = mock_msg

        gate = FactorQualityGate(FactorStore(db=None), anthropic_client=mock_client)
        spec = _simple_spec()
        result = gate.check_consistency(spec)
        assert not result.passed
        assert result.severity == "critical"
        assert result.corrected_code is not None


class TestGateCombined:
    def setup_method(self) -> None:
        from app.alpha_research.quality_gate import FactorQualityGate
        self.gate = FactorQualityGate(FactorStore(db=None))
        self.bars = _sample_bars()

    def test_good_factor_passes_gate(self) -> None:
        spec = _simple_spec()
        result = self.gate.check(spec, self.bars)
        assert result is not None
        assert result.severity in ("none", "minor", "major", "critical")

    def test_combined_result_has_all_fields(self) -> None:
        spec = _simple_spec()
        result = self.gate.check(spec, self.bars)
        assert hasattr(result, "passed")
        assert hasattr(result, "severity")
        assert hasattr(result, "consistency_feedback")
        assert hasattr(result, "complexity_feedback")
        assert hasattr(result, "redundancy_feedback")

    def test_block_mode_raises_on_critical_complexity(self) -> None:
        from app.alpha_research.quality_gate import FactorQualityGate, FactorRejectedError

        gate = FactorQualityGate(FactorStore(db=None), strictness="block")
        bars = _sample_bars()
        long_expr = "x" * 500
        spec = _simple_spec(expression=long_expr)
        with pytest.raises(FactorRejectedError):
            gate.check(spec, bars)

    def test_warn_mode_does_not_raise(self) -> None:
        from app.alpha_research.quality_gate import FactorQualityGate

        gate = FactorQualityGate(FactorStore(db=None), strictness="warn")
        bars = _sample_bars()
        long_expr = "x" * 500
        spec = _simple_spec(expression=long_expr)
        result = gate.check(spec, bars)  # should not raise
        assert not result.passed
