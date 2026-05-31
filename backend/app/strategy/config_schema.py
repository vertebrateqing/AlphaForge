"""Pydantic models for strategy configuration and parameter schemas.

All strategy parameters are declared via :class:`StrategyParamSchema` and
validated through :class:`StrategyConfig`.  Each concrete strategy must
expose a ``get_param_schema()`` classmethod so the registry can inspect
its configuration surface without instantiating it.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class StrategyParamSchema(BaseModel):
    """Schema definition for a single strategy parameter."""

    name: str = Field(..., description="Parameter identifier.")
    param_type: Literal["int", "float", "str", "bool", "choice"] = Field(
        ..., description="Runtime type of the parameter."
    )
    default: Any = Field(..., description="Default value used when not supplied.")
    min: float | None = Field(default=None, description="Minimum allowed value (numeric).")
    max: float | None = Field(default=None, description="Maximum allowed value (numeric).")
    choices: list[Any] | None = Field(
        default=None, description="Allowed values when param_type is 'choice'."
    )
    description: str = Field(default="", description="Human-readable explanation.")

    @model_validator(mode="after")
    def _check_choice_consistency(self) -> "StrategyParamSchema":
        if self.param_type == "choice" and not self.choices:
            raise ValueError(f"Param '{self.name}': 'choice' type requires 'choices' list.")
        return self


class StrategyMetadata(BaseModel):
    """Metadata describing a registered strategy class."""

    strategy_id: str
    name: str
    description: str = ""
    source: Literal["built_in", "user_uploaded"] = "built_in"
    params_schema: list[StrategyParamSchema] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class StrategyConfig(BaseModel):
    """Validated configuration for a strategy instance."""

    strategy_id: str = Field(..., description="Registered strategy identifier.")
    name: str = Field(..., description="Human-readable instance name.")
    params: dict[str, Any] = Field(default_factory=dict, description="Runtime parameters.")
    enabled: bool = Field(default=True, description="Whether the instance is active.")
    tags: list[str] = Field(default_factory=list)
    max_position_pct: float = Field(default=0.3, ge=0.0, le=1.0)
    rebalance_freq: Literal["1d", "1w", "2w", "1m"] = "1d"
    timeout_seconds: float = Field(default=5.0, gt=0.0)

    @field_validator("params")
    @classmethod
    def _params_must_be_dict(cls, v: Any) -> dict[str, Any]:
        if not isinstance(v, dict):
            raise TypeError("params must be a dictionary.")
        return v

    def validate_against_schema(
        self, schema: list[StrategyParamSchema]
    ) -> dict[str, Any]:
        """Validate :attr:`params` against a list of parameter schemas.

        Returns a copy of *params* with defaults applied for missing keys.
        Raises ``ValueError`` on type or range violations.
        """
        validated: dict[str, Any] = {}
        schema_by_name = {p.name: p for p in schema}

        # Apply defaults and check unknown keys
        for key, value in self.params.items():
            if key not in schema_by_name:
                raise ValueError(f"Unknown parameter: '{key}'")
            validated[key] = value

        for param in schema:
            if param.name not in validated:
                validated[param.name] = param.default

        # Type and range checks
        for key, value in validated.items():
            param = schema_by_name[key]
            self._check_type(key, value, param.param_type)
            self._check_range(key, value, param.min, param.max)
            self._check_choice(key, value, param.choices)

        return validated

    @staticmethod
    def _check_type(name: str, value: Any, expected: str) -> None:
        type_map = {
            "int": int,
            "float": (int, float),
            "str": str,
            "bool": bool,
            "choice": (str, int, float, bool),
        }
        expected_type = type_map.get(expected)
        if expected_type is None:
            return
        if not isinstance(value, expected_type):
            raise ValueError(
                f"Parameter '{name}' must be of type {expected}, got {type(value).__name__}"
            )

    @staticmethod
    def _check_range(name: str, value: Any, min_val: float | None, max_val: float | None) -> None:
        if not isinstance(value, (int, float)):
            return
        if min_val is not None and value < min_val:
            raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {value}")
        if max_val is not None and value > max_val:
            raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {value}")

    @staticmethod
    def _check_choice(name: str, value: Any, choices: list[Any] | None) -> None:
        if choices is not None and value not in choices:
            raise ValueError(f"Parameter '{name}' must be one of {choices}, got {value}")
