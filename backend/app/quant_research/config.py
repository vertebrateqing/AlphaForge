"""RunConfig — single source of truth for all quant_research pipeline parameters."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RunConfig:
    # Identity
    run_id:     str = ""
    phase:      str = "mutation"   # original | mutation | crossover
    hypothesis: str = ""

    # Universe
    universe: str = "csi300"      # "csi300" | list of 6-digit codes as JSON string

    # Universe codes cache (populated by pipeline when fetching CSI300)
    universe_codes: list[str] = field(default_factory=list)

    # Time windows (must satisfy: train_end < valid_start <= valid_end < test_start)
    # As of 2026-06-03: test = last 6 months before 2026-06-01; train/valid pushed back
    train_start: str = "2018-01-01"
    train_end:   str = "2025-05-31"
    valid_start: str = "2025-06-01"
    valid_end:   str = "2025-11-30"
    test_start:  str = "2025-12-01"
    # test_end is set 2 weeks before last available data to give Qlib room to
    # look up "next trading day" without hitting calendar boundary (IndexError).
    test_end:    str = "2026-05-16"

    # Strategy parameters (TopkDropoutStrategy defaults from QuantAlpha configs/backtest.yaml)
    topk:   int = 50
    n_drop: int = 5

    # Label expression (Qlib DSL)
    label_expr: str = "Ref($close,-2)/Ref($close,-1)-1"

    # Factor source — controls which features are fed to LGBModel
    #   "alpha158" : Qlib's built-in Alpha158 (158 price/volume features, default)
    #   "custom"   : use only expressions in custom_factor_exprs (from factor library)
    #   "combined" : Alpha158 + custom_factor_exprs merged into one feature set
    factor_source: str = "alpha158"
    custom_factor_exprs: list[str] = field(default_factory=list)

    # Initial capital
    account: float = 10_000_000

    # ── Risk controls (P0: hard exclusions, P1: position limits) ──────────────
    filter_st:            bool  = True    # P0: exclude ST/ST* stocks
    filter_suspended:     bool  = True    # P0: exclude stocks suspended in last 3 days
    filter_new_listing:   bool  = True    # P0: exclude stocks listed < 60 trading days
    min_price:            float = 1.0     # P0: exclude penny stocks (yuan)
    min_avg_volume_m:     float = 50.0   # P0: min avg daily turnover (million yuan)
    max_single_position:  float = 0.05   # P1: max 5% single stock weight
    max_turnover_rate:    float = 1.0    # P1: max daily portfolio turnover rate (1.0=100%)

    # ── Walk-forward monthly retraining ───────────────────────────────────────
    walk_forward:         bool = False  # enable monthly retraining
    wf_validation_months: int  = 3      # months of validation window before each prediction month
    wf_expanding_window:  bool = True   # True = expanding train window; False = rolling N years
    wf_rolling_years:     int  = 5      # only used when wf_expanding_window=False

    # Model hyperparameters (QuantAlpha configs/backtest.yaml defaults)
    model_params: dict[str, Any] = field(default_factory=lambda: {
        "loss":                  "mse",
        "learning_rate":         0.1,
        "max_depth":             8,
        "num_leaves":            210,
        "colsample_bytree":      0.8879,
        "subsample":             0.8789,
        "lambda_l1":             205.6999,
        "lambda_l2":             580.9768,
        "num_threads":             4,
        "seed":                    42,
        "early_stopping_rounds":   50,
        "n_estimators":            500,
        "min_child_samples":       100,
        "feature_fraction_bynode": 0.8,   # MI-5: matches QuantaAlpha configs/backtest.yaml
    })

    # ------------------------------------------------------------------ #
    # Validation                                                           #
    # ------------------------------------------------------------------ #

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        """Raise ValueError if time windows overlap or are out of order."""
        if self.train_end >= self.valid_start:
            raise ValueError(
                f"train_end ({self.train_end}) must be < valid_start ({self.valid_start})"
            )
        if self.valid_start > self.valid_end:
            raise ValueError(
                f"valid_start ({self.valid_start}) must be <= valid_end ({self.valid_end})"
            )
        if self.valid_end >= self.test_start:
            raise ValueError(
                f"valid_end ({self.valid_end}) must be < test_start ({self.test_start})"
            )

    # ------------------------------------------------------------------ #
    # Serialisation                                                        #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_json(cls, path: str) -> "RunConfig":
        """Load RunConfig from a JSON file.

        Unknown keys are silently ignored so that old config files remain
        forward-compatible.
        """
        with open(path, encoding="utf-8") as fh:
            data: dict[str, Any] = json.load(fh)
        # Extract only the fields that RunConfig knows about
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)

    def to_json(self, path: str) -> None:
        """Persist RunConfig to a JSON file (pretty-printed, UTF-8)."""
        import dataclasses
        data = dataclasses.asdict(self)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
