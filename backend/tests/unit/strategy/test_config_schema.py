"""Unit tests for strategy configuration schema validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.strategy.config_schema import (
    StrategyConfig,
    StrategyMetadata,
    StrategyParamSchema,
)


class TestStrategyParamSchema:
    def test_valid_int_param(self) -> None:
        p = StrategyParamSchema(
            name="fast_period",
            param_type="int",
            default=5,
            min=1,
            max=500,
            description="Fast MA period",
        )
        assert p.name == "fast_period"
        assert p.default == 5

    def test_choice_requires_choices(self) -> None:
        with pytest.raises(ValidationError):
            StrategyParamSchema(
                name="mode",
                param_type="choice",
                default="a",
            )

    def test_choice_with_choices_ok(self) -> None:
        p = StrategyParamSchema(
            name="mode",
            param_type="choice",
            default="a",
            choices=["a", "b", "c"],
        )
        assert p.choices == ["a", "b", "c"]


class TestStrategyConfig:
    def test_defaults(self) -> None:
        cfg = StrategyConfig(strategy_id="dual_ma", name="Dual MA")
        assert cfg.enabled is True
        assert cfg.max_position_pct == 0.3
        assert cfg.rebalance_freq == "1d"
        assert cfg.timeout_seconds == 5.0

    def test_max_position_pct_range(self) -> None:
        with pytest.raises(ValidationError):
            StrategyConfig(
                strategy_id="x", name="x", max_position_pct=1.5
            )
        with pytest.raises(ValidationError):
            StrategyConfig(
                strategy_id="x", name="x", max_position_pct=-0.1
            )

    def test_timeout_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            StrategyConfig(strategy_id="x", name="x", timeout_seconds=0.0)

    def test_params_must_be_dict(self) -> None:
        with pytest.raises(ValidationError):
            StrategyConfig(strategy_id="x", name="x", params="bad")

    def test_validate_against_schema_ok(self) -> None:
        schema = [
            StrategyParamSchema(name="fast", param_type="int", default=5, min=1, max=100),
            StrategyParamSchema(name="slow", param_type="int", default=20, min=1, max=100),
        ]
        cfg = StrategyConfig(
            strategy_id="dual_ma", name="Dual MA", params={"fast": 10}
        )
        validated = cfg.validate_against_schema(schema)
        assert validated["fast"] == 10
        assert validated["slow"] == 20  # default applied

    def test_validate_unknown_param_raises(self) -> None:
        schema = [
            StrategyParamSchema(name="fast", param_type="int", default=5, min=1, max=100),
        ]
        cfg = StrategyConfig(
            strategy_id="dual_ma", name="Dual MA", params={"unknown": 1}
        )
        with pytest.raises(ValueError, match="Unknown parameter"):
            cfg.validate_against_schema(schema)

    def test_validate_type_mismatch_raises(self) -> None:
        schema = [
            StrategyParamSchema(name="fast", param_type="int", default=5, min=1, max=100),
        ]
        cfg = StrategyConfig(
            strategy_id="dual_ma", name="Dual MA", params={"fast": "not_an_int"}
        )
        with pytest.raises(ValueError, match="must be of type int"):
            cfg.validate_against_schema(schema)

    def test_validate_range_violation_raises(self) -> None:
        schema = [
            StrategyParamSchema(name="fast", param_type="int", default=5, min=1, max=100),
        ]
        cfg = StrategyConfig(
            strategy_id="dual_ma", name="Dual MA", params={"fast": 200}
        )
        with pytest.raises(ValueError, match="must be <= 100"):
            cfg.validate_against_schema(schema)

    def test_validate_choice_violation_raises(self) -> None:
        schema = [
            StrategyParamSchema(
                name="mode",
                param_type="choice",
                default="a",
                choices=["a", "b"],
            ),
        ]
        cfg = StrategyConfig(
            strategy_id="s", name="S", params={"mode": "c"}
        )
        with pytest.raises(ValueError, match="must be one of"):
            cfg.validate_against_schema(schema)


class TestStrategyMetadata:
    def test_model_dump(self) -> None:
        meta = StrategyMetadata(
            strategy_id="dual_ma",
            name="Dual Moving Average",
            description="Fast/slow MA crossover",
            tags=["rule_based"],
        )
        d = meta.model_dump()
        assert d["strategy_id"] == "dual_ma"
        assert d["name"] == "Dual Moving Average"
        assert d["tags"] == ["rule_based"]
