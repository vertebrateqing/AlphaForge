# SPEC — Stock Selection System

**Module**: `backend/app/selection/`  
**Goal**: Multi-layer stock filtering and ML-based scoring pipeline that outputs ranked buy signals for downstream backtesting and trading.

**Status**: Draft  
**Owner**: Research Agent + Backend Agent  
**Last Updated**: 2026-05-31

---

## 1. Goal

The Selection System provides:

1. **Hard Filtering**: Rule-based exclusion of ineligible stocks (ST, suspended, illiquid, price/market-cap out of range).
2. **Soft Scoring**: Factor-weighted or ML-model scoring to rank remaining stocks.
3. **Top-N Selection**: Emit buy signals for the highest-ranked N stocks with configurable weight allocation.
4. **Universe Management**: Predefined stock pools (CSI300, CSI500, full-A) loaded from MongoDB.

**Non-Goals**:
- Real-time tick-level filtering (daily batch only).
- Short-selling (A-share T+1 long-only constraints apply).
- Portfolio rebalancing scheduling (handled by Portfolio module, Phase 4).

---

## 2. Interface Contract

### 2.1 Public Classes

#### `StockFilter`

```python
class StockFilter:
    """Hard filter: exclude stocks that fail any rule."""

    def filter(
        self,
        universe: list[str],
        bars: dict[str, pd.DataFrame],   # symbol -> OHLCV DataFrame
        config: FilterConfig,
    ) -> list[str]:
        """Return subset of universe that passes all enabled filters.

        Filters applied in order (fail-fast):
          1. ST / special treatment flag
          2. Suspended (zero volume)
          3. Price range [min_price, max_price]
          4. Average daily turnover >= min_turnover_million (CNY millions)
          5. Recent N-day return <= max_recent_return (avoid chasing)
          6. Listing age >= min_listing_days
        """
```

#### `StockScorer`

```python
class StockScorer:
    """Soft scorer: assign a float score to each stock."""

    def score(
        self,
        universe: list[str],
        bars: dict[str, pd.DataFrame],
        config: ScoreConfig,
        factor_store: FactorStore,
        experiment_id: str | None = None,   # ML model experiment
    ) -> dict[str, float]:
        """Return symbol -> score mapping (higher = more attractive).

        Modes (from config.mode):
          "factor"  — weighted sum of factor z-scores
          "ml"      — load trained model from experiment_id, predict scores
          "hybrid"  — alpha * ml_score + (1 - alpha) * factor_score
        """
```

#### `StockSelector`

```python
class StockSelector:
    """Orchestrates filter → score → rank → signal emission."""

    def __init__(
        self,
        filter_: StockFilter,
        scorer: StockScorer,
        factor_store: FactorStore,
    ) -> None: ...

    async def select(
        self,
        universe: list[str],
        bars: dict[str, pd.DataFrame],
        config: SelectionConfig,
        as_of_date: str,
    ) -> SelectionResult:
        """Full pipeline: filter → score → top-N → signals.

        Args:
            universe: Candidate stock symbols.
            bars: OHLCV data keyed by symbol.
            config: Combined filter + score + top-N config.
            as_of_date: Selection date (YYYY-MM-DD).

        Returns:
            SelectionResult with ranked stocks and buy Signals.
        """
```

### 2.2 Data Transfer Objects

```python
class FilterConfig(BaseModel):
    exclude_st: bool = True
    exclude_suspended: bool = True
    min_price: float = 2.0
    max_price: float = 500.0
    min_turnover_million: float = 3000.0   # CNY 3000万/day
    max_recent_return_5d: float = 0.25     # exclude stocks up >25% in 5d
    min_listing_days: int = 365

class FactorWeight(BaseModel):
    name: str          # factor name from FactorStore
    weight: float      # relative weight, will be normalised to sum=1
    direction: int = 1 # +1 = higher is better, -1 = lower is better

class ScoreConfig(BaseModel):
    mode: Literal["factor", "ml", "hybrid"] = "factor"
    factor_weights: list[FactorWeight] = Field(default_factory=list)
    experiment_id: str | None = None   # for ml / hybrid modes
    hybrid_alpha: float = 0.5          # weight of ML score in hybrid

class SelectionConfig(BaseModel):
    filter_config: FilterConfig = Field(default_factory=FilterConfig)
    score_config: ScoreConfig = Field(default_factory=ScoreConfig)
    top_n: int = 10
    weight_scheme: Literal["equal", "score_proportional"] = "equal"
    rebalance_freq: Literal["daily", "weekly", "monthly"] = "weekly"

class StockRank(BaseModel):
    symbol: str
    rank: int
    score: float
    weight: float              # portfolio weight [0, 1]
    filter_passed: bool = True

class SelectionResult(BaseModel):
    as_of_date: str
    universe_size: int         # before filter
    filtered_size: int         # after hard filter
    selected: list[StockRank]  # top-N ranked stocks
    signals: list[dict]        # Signal dicts for backtest engine
```

---

## 3. Data Model

### 3.1 MongoDB Collections

#### `selection_configs`
```json
{
  "_id": ObjectId,
  "config_id": "uuid-v4",
  "name": "CSI300 ML Top10",
  "universe": "csi300",
  "filter_config": { ... },
  "score_config": { "mode": "ml", "experiment_id": "..." },
  "top_n": 10,
  "weight_scheme": "equal",
  "created_at": ISODate,
  "updated_at": ISODate
}
```

#### `selection_results`
```json
{
  "_id": ObjectId,
  "config_id": "uuid-v4",
  "as_of_date": "2024-01-15",
  "universe_size": 300,
  "filtered_size": 241,
  "selected": [
    { "symbol": "600519", "rank": 1, "score": 0.87, "weight": 0.1 },
    ...
  ],
  "created_at": ISODate
}
```

---

## 4. Behavior

### 4.1 Filter Pipeline

Filters are applied sequentially. A stock failing any filter is excluded immediately:

```
1. exclude_st        → drop if name contains "ST" or "*ST"
2. exclude_suspended → drop if volume == 0 on as_of_date
3. price range       → drop if close < min_price or > max_price
4. turnover          → drop if 20d avg(close * volume) < min_turnover_million * 1e6
5. recent return     → drop if 5d return > max_recent_return_5d
6. listing age       → drop if listing_date > as_of_date - min_listing_days
```

ST flag and listing date are stored in the `instruments` MongoDB collection (set by DataService).

### 4.2 Factor Scoring

For `mode = "factor"`:
1. Compute each factor via `FactorStore.compute(name, bars[symbol])` for the last row (today).
2. Cross-sectionally z-score all values: `(x - mean) / std` across the filtered universe.
3. Multiply by direction (+1 or -1) and weight, sum to composite score.
4. Clip to [-3, 3] to limit outlier influence.

### 4.3 ML Scoring

For `mode = "ml"`:
1. Load model via `ModelTrainer.predict(experiment_id, bars)`.
2. Use the prediction score directly as the ranking score.
3. If model inference fails → fall back to factor mode with default weights.

### 4.4 Weight Allocation

- `"equal"`: each selected stock gets weight = `1 / top_n`.
- `"score_proportional"`: weight = `score_i / sum(scores)` (only positive scores count).

### 4.5 Error Handling

| Error | Cause | Behavior |
|-------|-------|----------|
| `UniverseEmptyError` | All stocks filtered out | Return empty SelectionResult |
| `InsufficientDataError` | Bars too short for factor computation | Skip factor, use 0 score |
| `ModelNotFoundError` | experiment_id not found | Fall back to factor mode |

---

## 5. Dependencies

- `app.research.factor_store.FactorStore` — factor computation
- `app.research.model_trainer.ModelTrainer` — ML model inference
- `app.services.data_service.DataService` — fetch bars and instrument metadata
- MongoDB `instruments` collection — ST flag, listing date

---

## 6. Test Strategy

### Unit Tests (`tests/unit/selection/`)

| Test | Description |
|------|-------------|
| `test_filter.py` | Each filter rule independently; edge cases (all filtered, none filtered) |
| `test_scorer.py` | Factor mode z-score; ML mode with mock predictor; hybrid blend |
| `test_selector.py` | Full pipeline with synthetic bars; top-N count; weight sum = 1 |

### Integration Tests (`tests/integration/selection/`)

| Test | Description |
|------|-------------|
| `test_selection_pipeline.py` | Real FactorStore + synthetic bars, end-to-end SelectionResult |

### E2E Tests (`tests/e2e/`)

| Test | Description |
|------|-------------|
| `test_selection_api.py` | POST /selection/run → SelectionResult; GET /selection/configs |

### Coverage Targets
- Filter logic: ≥ 90%
- Scorer: ≥ 85%
- Selector orchestration: ≥ 80%
