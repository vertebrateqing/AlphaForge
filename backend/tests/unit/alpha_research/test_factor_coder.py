"""Tests for FactorCoder — code generation and validation."""
import pandas as pd
import numpy as np
import pytest
from app.alpha_research.factor_coder import FactorCoder, FactorCodeValidator


def _sample_bars(n=60) -> pd.DataFrame:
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


class TestFactorCodeValidator:
    def setup_method(self):
        self.validator = FactorCodeValidator()
        self.bars = _sample_bars()

    def test_valid_syntax(self):
        code = "def compute(bars):\n    return bars['close'].pct_change()"
        ok, err = self.validator.validate_syntax(code)
        assert ok, err

    def test_invalid_syntax(self):
        ok, err = self.validator.validate_syntax("def compute(bars: return None")
        assert not ok

    def test_safety_rejects_import(self):
        code = "import os\ndef compute(bars):\n    return bars['close']"
        ok, err = self.validator.validate_safety(code)
        assert not ok
        assert "banned" in err.lower()

    def test_safety_rejects_exec(self):
        code = "def compute(bars):\n    exec('x=1')\n    return bars['close']"
        ok, err = self.validator.validate_safety(code)
        assert not ok

    def test_valid_execution(self):
        code = (
            "def compute(bars):\n"
            "    close = bars['close'].astype(float)\n"
            "    return close / close.shift(20) - 1\n"
        )
        ok, err, result = self.validator.validate_execution(code, self.bars)
        assert ok, err
        assert isinstance(result, pd.Series)
        assert len(result) == len(self.bars)

    def test_wrong_return_type_rejected(self):
        code = "def compute(bars):\n    return 42"
        ok, err, _ = self.validator.validate_execution(code, self.bars)
        assert not ok


class TestFactorCoder:
    def setup_method(self):
        self.coder = FactorCoder(anthropic_client=None)   # fallback mode
        self.bars = _sample_bars()

    def test_fallback_returns_factor_specs(self):
        specs = self.coder.generate("Price momentum drives returns", n_factors=2)
        assert len(specs) >= 1
        for s in specs:
            assert s.name
            assert s.code
            assert "compute" in s.code

    def test_fallback_code_is_executable(self):
        specs = self.coder.generate("Momentum", n_factors=1, sample_bars=self.bars)
        assert len(specs) >= 1
        validator = FactorCodeValidator()
        ok, err, result = validator.validate_execution(specs[0].code, self.bars)
        assert ok, f"Fallback factor failed: {err}"
        assert len(result) == len(self.bars)
