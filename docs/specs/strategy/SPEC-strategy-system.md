# SPEC — Strategy System

**Module**: `backend/app/strategy/`  
**Goal**: Provide a unified framework for strategy registration, configuration, signal generation, and parameter optimization across rule-based and ML-based strategies.

**Status**: Draft  
**Owner**: Research Agent  
**Last Updated**: 2026-05-31

---

## 1. Goal

The Strategy System is responsible for:

1. **Strategy Registration**: Dynamically load and register Python strategy classes (rule-based and ML-based) at runtime.
2. **Configuration Management**: Validate strategy parameters via Pydantic schemas with type safety and range constraints.
3. **Signal Generation**: Produce standardized `Signal` objects from market bar data, consumed by the Backtest and Portfolio modules.
4. **Parameter Optimization**: Grid search and walk-forward optimization to find optimal strategy parameters.
5. **Lifecycle Management**: Enable strategies to be created, updated, enabled, disabled, and deleted.

**Non-Goals**:
- Direct order execution (handled by Trading module).
- Real-time tick-level signal generation (target is daily/weekly bar frequency).
- Cross-asset strategies (A-share only).

---

## 2. Interface Contract

### 2.1 Base Classes

#### `Signal`

```python
from dataclasses import dataclass
from typing import Literal

@dataclass(frozen=True)
class Signal:
    """A standardized trading signal produced by a strategy.

    Attributes:
        symbol: Stock symbol (e.g., "600519.SH").
        side: Direction of the trade ("buy" or "sell").
        weight: Portfolio weight allocation (0.0 to 1.0).
        reason: Human-readable explanation of the signal.
    """
    symbol: str
    side: Literal["buy", "sell"]
    weight: float  # 0.0 to 1.0
    reason: str

    def __post_init__(self) -> None:
        if not (0.0 <= self.weight <= 1.0):
            raise ValueError(f"weight must be in [0, 1], got {self.weight}")
        if self.side not in ("buy", "sell"):
            raise ValueError(f"side must be 'buy' or 'sell', got {self.side}")
```

#### `BaseStrategy` (Abstract Base Class)

```python
from abc import ABC, abstractmethod
from typing import Optional, Any

class BaseStrategy(ABC):
    """Abstract base class for all trading strategies.

    All strategies must implement name, on_bar, and get_params.
    Strategies may optionally implement on_init and on_deinit for setup/teardown.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique human-readable strategy name."""
        ...

    @abstractmethod
    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        """Process a single bar and optionally emit a Signal.

        Args:
            context: Strategy context object (holds portfolio state, history, etc.).
            bar: Current market bar (OHLCV + metadata).

        Returns:
            A Signal if the strategy triggers, otherwise None.
        """
        ...

    @abstractmethod
    def get_params(self) -> dict[str, Any]:
        """Return the current strategy parameters as a dictionary.

        Returns:
            Dictionary of parameter names to values.
        """
        ...

    def set_params(self, params: dict[str, Any]) -> None:
        """Update strategy parameters at runtime.

        Default implementation updates attributes matching param keys.
        Subclasses may override for custom validation.

        Args:
            params: Dictionary of parameter names to new values.

        Raises:
            ValueError: If a parameter is invalid or out of range.
        """
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown parameter: {key}")

    def on_init(self, context: Any) -> None:
        """Called once before the first bar. Optional hook for initialization."""
        pass

    def on_deinit(self, context: Any) -> None:
        """Called once after the last bar. Optional hook for cleanup."""
        pass
```

### 2.2 Registry

#### `StrategyRegistry`

```python
class StrategyRegistry:
    """Central registry for strategy classes.

    Supports both built-in strategies (loaded from examples/) and
    user-uploaded strategies (loaded from database or file system).
    """

    def __init__(self) -> None:
        ...

    def register(
        self,
        strategy_class: type[BaseStrategy],
        strategy_id: str | None = None,
        source: Literal["built_in", "user_uploaded"] = "built_in",
    ) -> str:
        """Register a strategy class. Returns the assigned strategy_id.

        Args:
            strategy_class: Class inheriting from BaseStrategy.
            strategy_id: Optional explicit ID. Auto-generated if None.
            source: Origin of the strategy.

        Returns:
            The strategy_id assigned to this strategy.
        """
        ...

    def unregister(self, strategy_id: str) -> None:
        """Remove a strategy from the registry."""
        ...

    def get(self, strategy_id: str) -> type[BaseStrategy]:
        """Retrieve a strategy class by ID. Raises StrategyNotFoundError."""
        ...

    def instantiate(
        self,
        strategy_id: str,
        params: dict[str, Any] | None = None,
    ) -> BaseStrategy:
        """Instantiate a strategy with optional parameters."""
        ...

    def list_strategies(
        self,
        source: Literal["built_in", "user_uploaded", "all"] = "all",
    ) -> list[StrategyMeta]:
        """List all registered strategies with metadata."""
        ...

    def load_from_module(self, module_path: str) -> list[str]:
        """Dynamically import a Python module and register all BaseStrategy subclasses.

        Returns:
            List of strategy_ids that were registered.
        """
        ...
```

### 2.3 Configuration and Validation

#### `StrategyConfig` (Pydantic Model)

```python
from pydantic import BaseModel, Field, field_validator
from typing import Literal, Any

class StrategyConfig(BaseModel):
    """Validated configuration for a strategy instance."""

    strategy_id: str
    name: str
    params: dict[str, Any] = Field(default_factory=dict)
    status: Literal["active", "inactive", "draft"] = "draft"
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    max_position_pct: float = Field(default=0.3, ge=0.0, le=1.0)
    rebalance_freq: Literal["1d", "1w", "2w", "1m"] = "1d"

    @field_validator("params")
    @classmethod
    def validate_params_against_schema(cls, v: dict, info) -> dict:
        """Validate params against the strategy's parameter schema."""
        # Delegated to StrategyRegistry.get(info.data['strategy_id']).params_schema
        return v
```

#### `ParameterSchema` (Pydantic Model)

```python
class ParameterSchema(BaseModel):
    """Schema definition for a single strategy parameter."""

    name: str
    type: Literal["int", "float", "str", "bool", "choice"]
    default: Any
    min: float | None = None
    max: float | None = None
    choices: list[Any] | None = None
    description: str = ""

class StrategyMeta(BaseModel):
    """Metadata for a registered strategy."""

    strategy_id: str
    name: str
    description: str
    source: Literal["built_in", "user_uploaded"]
    params_schema: list[ParameterSchema]
    created_at: datetime = Field(default_factory=datetime.utcnow)
```

### 2.4 Parameter Optimizer

#### `ParameterOptimizer`

```python
class ParameterOptimizer:
    """Grid search and walk-forward parameter optimization for strategies."""

    def __init__(self, backtest_service: Any) -> None:
        ...

    def grid_search(
        self,
        strategy_id: str,
        param_grid: dict[str, list[Any]],
        start_date: str,
        end_date: str,
        metric: Literal["sharpe", "return", "max_drawdown", "win_rate"] = "sharpe",
        optimization_direction: Literal["maximize", "minimize"] = "maximize",
    ) -> OptimizationResult:
        """Run grid search over parameter combinations.

        Args:
            strategy_id: Strategy to optimize.
            param_grid: Mapping of param name to list of values to try.
            start_date, end_date: Backtest date range.
            metric: Metric to optimize.
            optimization_direction: Whether to maximize or minimize the metric.

        Returns:
            OptimizationResult with best params and all results.
        """
        ...

    def walk_forward_optimize(
        self,
        strategy_id: str,
        param_grid: dict[str, list[Any]],
        train_window: int,      # days
        test_window: int,       # days
        step: int,              # days
        metric: Literal["sharpe", "return", "max_drawdown"] = "sharpe",
    ) -> WalkForwardResult:
        """Walk-forward optimization to reduce overfitting.

        For each fold:
          1. Train (grid search) on [T, T+train_window]
          2. Evaluate best params on [T+train_window, T+train_window+test_window]
          3. Step forward by `step` days

        Returns:
            WalkForwardResult with per-fold results and aggregated stats.
        """
        ...
```

### 2.5 Data Transfer Objects

```python
class OptimizationResult(BaseModel):
    strategy_id: str
    best_params: dict[str, Any]
    best_metric_value: float
    metric: str
    all_results: list[dict[str, Any]]  # Each dict has params + metrics
    total_combinations: int
    completed_combinations: int
    failed_combinations: int
    elapsed_seconds: float

class WalkForwardResult(BaseModel):
    strategy_id: str
    folds: list[FoldResult]
    aggregated_sharpe: float
    aggregated_return: float
    aggregated_max_drawdown: float
    stability_score: float  # Std dev of fold metrics / mean

class FoldResult(BaseModel):
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    best_params: dict[str, Any]
    test_metrics: dict[str, float]
```

---

## 3. Data Model

### 3.1 PostgreSQL Tables

#### `strategies`

```sql
CREATE TABLE strategies (
    id              SERIAL PRIMARY KEY,
    strategy_id     VARCHAR(64) UNIQUE NOT NULL,
    name            VARCHAR(255) NOT NULL,
    type            VARCHAR(50) NOT NULL,  -- 'rule_based', 'ml_based'
    source          VARCHAR(20) NOT NULL DEFAULT 'built_in',  -- 'built_in', 'user_uploaded'
    code_path       VARCHAR(512),  -- Path to Python file for user-uploaded strategies
    params_schema   JSONB NOT NULL DEFAULT '{}',
    description     TEXT,
    tags            TEXT[] DEFAULT '{}',
    status          VARCHAR(20) NOT NULL DEFAULT 'active',  -- 'active', 'inactive', 'draft'
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW()
);
```

#### `strategy_instances`

```sql
CREATE TABLE strategy_instances (
    id              SERIAL PRIMARY KEY,
    instance_id     VARCHAR(64) UNIQUE NOT NULL,
    strategy_id     VARCHAR(64) NOT NULL REFERENCES strategies(strategy_id),
    name            VARCHAR(255) NOT NULL,
    params          JSONB NOT NULL DEFAULT '{}',
    status          VARCHAR(20) NOT NULL DEFAULT 'draft',  -- 'active', 'inactive', 'draft'
    max_position_pct DECIMAL(5,4) NOT NULL DEFAULT 0.30,
    rebalance_freq  VARCHAR(10) NOT NULL DEFAULT '1d',
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW()
);
```

#### `optimization_runs`

```sql
CREATE TABLE optimization_runs (
    id              SERIAL PRIMARY KEY,
    run_id          VARCHAR(64) UNIQUE NOT NULL,
    strategy_id     VARCHAR(64) NOT NULL REFERENCES strategies(strategy_id),
    method          VARCHAR(20) NOT NULL,  -- 'grid_search', 'walk_forward'
    param_grid      JSONB NOT NULL,
    start_date      DATE NOT NULL,
    end_date        DATE NOT NULL,
    metric          VARCHAR(50) NOT NULL,
    best_params     JSONB,
    best_metric_value DECIMAL(18,8),
    status          VARCHAR(20) NOT NULL DEFAULT 'running',  -- 'running', 'completed', 'failed'
    results         JSONB,  -- Full results array
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    completed_at    TIMESTAMPTZ
);
```

### 3.2 In-Memory Registry

The `StrategyRegistry` maintains an in-memory mapping:

```python
_registry: dict[str, RegistryEntry] = {
    "dual_ma": RegistryEntry(
        strategy_class=DualMovingAverageStrategy,
        meta=StrategyMeta(...),
    ),
    "xgboost_alpha": RegistryEntry(...),
    "multi_factor_rank": RegistryEntry(...),
}
```

---

## 4. Behavior

### 4.1 Strategy Registration

1. **Built-in Strategies**: On application startup, `StrategyRegistry.load_from_module("backend.app.strategy.examples")` scans the module for all `BaseStrategy` subclasses and registers them automatically.
2. **User-Uploaded Strategies**: API receives a Python file, validates it (AST parsing to ensure it defines a `BaseStrategy` subclass), writes to a sandboxed directory, and calls `load_from_module()`.
3. **Validation**: Registration fails if:
   - The class does not inherit from `BaseStrategy`.
   - The `name` property is not implemented or returns an empty string.
   - The `get_params()` method is not implemented.

### 4.2 Strategy Loading

1. API receives a `strategy_id` and optional `params`.
2. `StrategyRegistry.instantiate(strategy_id, params)`:
   a. Looks up the class in the registry.
   b. Instantiates with default params.
   c. Calls `set_params(params)` if params provided.
   d. Returns the instance.
3. The instance is passed to the Backtest Engine or Portfolio Service.

### 4.3 Signal Generation

1. Backtest Engine iterates over historical bars in chronological order.
2. For each bar, it calls `strategy.on_bar(context, bar)`.
3. If a `Signal` is returned:
   a. The Backtest Engine validates the signal (symbol exists, weight in range).
   b. Applies Risk Service checks (position limits, blacklist).
   c. Simulates order execution (RQAlpha or Paper Exchange).
4. For ML-based strategies, `on_bar` may load pre-computed predictions from the Research Engine rather than computing on-the-fly.

### 4.4 Parameter Optimization

#### Grid Search

1. Generate the Cartesian product of `param_grid` values.
2. For each combination:
   a. Instantiate strategy with those params.
   b. Run backtest over the date range.
   c. Record the target metric.
3. Sort results by metric value (descending for maximize, ascending for minimize).
4. Return the best params and full results table.
5. **Parallelization**: Grid search runs are embarrassingly parallel; distribute across Celery workers.

#### Walk-Forward Optimization

1. Split the date range into overlapping train/test folds.
2. For each fold:
   a. Run grid search on the training window.
   b. Evaluate the best params on the test window.
   c. Record test metrics.
3. Aggregate fold results:
   - Mean Sharpe, mean return, mean max drawdown.
   - Stability score = std(fold metrics) / mean(fold metrics).
4. Select params with best aggregated performance and lowest stability score.

### 4.5 State Transitions

```
Strategy Instance:
  draft → active (user enables)
  active → inactive (user disables)
  inactive → active (user re-enables)
  any → deleted (user deletes, cascades to instances)

Optimization Run:
  running → completed (all combinations finished)
  running → failed (exception or timeout)
```

### 4.6 Error Handling

| Error | Cause | Response |
|-------|-------|----------|
| `StrategyNotFoundError` | Invalid strategy_id | HTTP 404 |
| `InvalidParamsError` | Params violate schema | HTTP 400 with validation details |
| `StrategyCompilationError` | User-uploaded code has syntax/runtime error | HTTP 400 with traceback |
| `OptimizationTimeoutError` | Grid search exceeds max duration | HTTP 408, partial results returned |

---

## 5. Dependencies

### 5.1 External Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| `pydantic` | >=2.0 | Config validation |
| `sqlalchemy` | >=2.0 | PostgreSQL ORM |
| `pandas` | >=2.0 | Data manipulation in strategies |
| `numpy` | >=1.24 | Numerical operations |

### 5.2 Internal Dependencies

- `backend/app/backtest/` — Receives signals, executes backtests for optimization.
- `backend/app/research/` — ML strategies load predictions from trained models.
- `backend/app/risk/` — Validates signals before execution.
- `backend/app/data/` — Provides historical bars to strategies.

### 5.3 Infrastructure

- PostgreSQL for strategy metadata and optimization runs.
- Celery for async parameter optimization tasks.
- File system for user-uploaded strategy code (sandboxed).

---

## 6. Test Strategy

### 6.1 Unit Tests (`tests/unit/strategy/`)

| Test | Description |
|------|-------------|
| `test_signal.py` | Signal dataclass validation (weight bounds, side values) |
| `test_base_strategy.py` | BaseStrategy ABC enforcement (missing methods raise) |
| `test_registry.py` | Register, unregister, instantiate, list strategies |
| `test_config_validation.py` | StrategyConfig Pydantic validation (ranges, types) |
| `test_optimizer.py` | Grid search and walk-forward with mocked backtest service |

### 6.2 Integration Tests (`tests/integration/strategy/`)

| Test | Description |
|------|-------------|
| `test_strategy_lifecycle.py` | Register → instantiate → generate signals → update params |
| `test_user_upload.py` | Upload Python file → validate → register → instantiate |
| `test_optimization_pipeline.py` | Grid search with dummy strategy, verify best params |

### 6.3 E2E Tests (`tests/e2e/strategy/`)

| Test | Description |
|------|-------------|
| `test_strategy_api.py` | POST /api/v1/strategies → GET /api/v1/strategies/{id} → run backtest |
| `test_optimization_api.py` | POST /api/v1/strategies/{id}/optimize → poll → GET results |

### 6.4 Coverage Targets

- Signal and BaseStrategy: >= 95%
- Registry: >= 90%
- Config validation: >= 90%
- Optimizer: >= 85%

---

## 7. Appendix: Built-in Strategy Catalog

| Strategy ID | Name | Type | Description |
|-------------|------|------|-------------|
| `dual_ma` | Dual Moving Average | Rule-based | Fast/slow MA crossover |
| `xgboost_alpha` | XGBoost Alpha | ML-based | Qlib XGBoost prediction ranking |
| `multi_factor_rank` | Multi-Factor Rank | Rule-based | Composite rank of price/volume + financial factors |
| `rsi_reversal` | RSI Reversal | Rule-based | RSI oversold/overbought |
| `momentum_breakout` | Momentum Breakout | Rule-based | Price momentum breakout |

See `backend/app/strategy/examples/` for full implementations.
