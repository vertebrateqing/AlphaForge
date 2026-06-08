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

    # Time windows: train_end < valid_start <= valid_end < test_start
    train_start: str = "2015-01-01"  # 延伸到2015，支持2020年的5年滚动训练窗口
    train_end:   str = "2025-05-31"
    valid_start: str = "2025-06-01"
    valid_end:   str = "2025-11-30"
    test_start:  str = "2021-01-01"   # 扩展回测到2021年起（共6年）
    test_end:    str = "2026-12-31"   # 扩展到2026年底

    # Strategy parameters — v3 optimised baseline (topk=20 / n_drop=10 selected via
    # walk-forward backtest; reduces index-hugger effect and increases monthly turnover)
    topk:   int = 20
    n_drop: int = 10

    # Label expression (Qlib DSL)
    # 10d forward return matches monthly rebalance horizon better than 5d
    label_expr: str = "Ref($close,-10)/Ref($close,-1)-1"

    # Factor source:
    #   "alpha158" : Qlib Alpha158 (158 price/volume features) — for IC eval and baseline
    #   "custom"   : only custom_factor_exprs
    #   "combined" : Alpha158 + custom_factor_exprs (recommended when library is non-empty)
    factor_source: str = "alpha158"
    custom_factor_exprs: list[str] = field(default_factory=list)

    # Exponential decay sample reweighter — 0 = disabled (equal weights, recommended for A-shares)
    # A-share regime shifts make time-weighted training counterproductive in practice.
    reweight_halflife_months: int = 0

    # Initial capital
    account: float = 10_000_000

    # Benchmark index for performance comparison
    # SH000300 = CSI300（沪深300，适合 csi300 股票池）
    # SH000001 = 上证综指（适合 shanghai_main 股票池）
    # SH000002 = 上证A股指数
    benchmark: str = "SH000300"

    # ── Risk controls (P0: hard exclusions, P1: position limits) ──────────────
    filter_st:                  bool  = True   # P0: exclude ST/ST* stocks
    filter_suspended:           bool  = True   # P0: exclude stocks suspended last 3 days
    filter_new_listing:         bool  = True   # P0: exclude stocks listed < N trading days
    new_listing_days:           int   = 60     # P0: minimum trading days since listing
    min_price:                  float = 1.0    # P0: exclude penny stocks (yuan)
    min_avg_volume_m:           float = 50.0   # P0: min avg daily turnover (million yuan)
    min_market_cap_b:           float = 0.0    # P0: min floating market cap (亿元, 0=off)
    exclude_negative_net_assets: bool = False  # P0: exclude negative BPS (年报净资产<0)
    max_single_position:  float = 0.05   # P1: max 5% single stock weight
    max_turnover_rate:    float = 1.0    # P1: max daily portfolio turnover rate (1.0=100%)

    # ── Fundamental features ──────────────────────────────────────────────────
    use_fundamental:        bool       = False
    fundamental_features:   list[str]  = field(default_factory=list)
    # Supported values: "EP", "BP", "ROE_trend", "OCF_quality"
    # Note: when use_fundamental=True, consider setting:
    #   label_expr = "Ref($close,-22)/Ref($close,-1)-1"  (22d aligns with monthly rebalance)
    #   wf_validation_months = 2                          (extra buffer for 22d label horizon)

    # ── Walk-forward monthly retraining ───────────────────────────────────────
    walk_forward:         bool = False  # enable monthly retraining
    wf_validation_months: int  = 1      # months of validation window before each prediction month
    wf_expanding_window:  bool = False  # True = expanding train window; False = rolling N years
    wf_rolling_years:     int  = 5      # only used when wf_expanding_window=False

    # ── Parallel training support ─────────────────────────────────────────────
    year_only:      int  = 0     # 0=全部年份；>0=仅训练该年份的月份（跳过回测）
    backtest_only:  bool = False # 跳过所有训练，从断点加载预测数据，仅运行回测

    # ── Convergence-based training stopping ──────────────────────────────────
    # Training stops when train-MSE improvement over the last `conv_window` rounds
    # falls below `conv_min_delta`.  `max_estimators` is a hard upper-bound.
    # These replace the old fixed n_estimators / early_stopping_rounds approach.
    conv_window:     int   = 50      # rolling window for convergence check (rounds)
    conv_min_delta:  float = 0.001   # min MSE improvement over window to continue
    max_estimators:  int   = 10000   # hard cap (prevents infinite loops)

    # Model hyperparameters — v3 optimised baseline
    # Uses lgb-native keys (objective, not loss) since walk_forward now calls
    # lgb.train() directly instead of Qlib's LGBModel wrapper.
    # Tuning rationale:
    #   lr 0.05 — reaches regularisation floor within ~800 rounds
    #   lambda_l1/l2 120/320 — moderate regularisation; floor ~0.78, detectable plateau
    #   num_leaves 80 / max_depth 7 — balanced capacity with regularisation
    #   min_child_samples 60 — slightly looser leaf constraint on 350k samples
    model_params: dict[str, Any] = field(default_factory=lambda: {
        "objective":               "mse",
        "learning_rate":           0.05,
        "max_depth":               7,
        "num_leaves":              80,
        "colsample_bytree":        0.85,
        "subsample":               0.85,
        "lambda_l1":               120.0,
        "lambda_l2":               320.0,
        "num_threads":             4,
        "seed":                    42,
        "min_child_samples":       60,
        "feature_fraction_bynode": 0.8,
        "verbose":                 -1,
    })

    # ------------------------------------------------------------------ #
    # Validation                                                           #
    # ------------------------------------------------------------------ #

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        """Raise ValueError if time windows overlap or are out of order.

        Note: valid_start/valid_end serve as IC evaluation window and may
        overlap with test_start/test_end in walk-forward mode (where test_start
        can predate the valid window).  Only the train/valid boundary is
        strictly enforced.
        """
        if self.train_end >= self.valid_start:
            raise ValueError(
                f"train_end ({self.train_end}) must be < valid_start ({self.valid_start})"
            )
        if self.valid_start > self.valid_end:
            raise ValueError(
                f"valid_start ({self.valid_start}) must be <= valid_end ({self.valid_end})"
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
