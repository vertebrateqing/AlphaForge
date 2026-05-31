# SPEC — Research Engine

**Module**: `backend/app/research/`  
**Goal**: Enable AI-driven factor research, model training, and experiment tracking for A-share quantitative strategies via Microsoft Qlib integration.

**Status**: Draft  
**Owner**: Research Agent  
**Last Updated**: 2026-05-31

---

## 1. Goal

The Research Engine is responsible for:

1. **Factor Management**: Register, compute, and store custom factors alongside Qlib built-in factors (Alpha158, Alpha360).
2. **Data Adaptation**: Convert AlphaForge's MongoDB/Parquet market data into Qlib-compatible binary format.
3. **Model Training**: Train ML models (LightGBM, XGBoost, LSTM, Transformer) on factor data with proper walk-forward validation.
4. **Experiment Tracking**: Persist hyperparameters, metrics, and model artifacts for reproducibility and comparison.
5. **Signal Generation**: Produce ranked stock predictions from trained models for downstream Strategy and Portfolio modules.

**Non-Goals**:
- Live model inference at tick frequency (out of scope; batch inference only).
- RD-Agent automatic factor mining (Phase 9 future work).
- GPU cluster management (single-node training only).

---

## 2. Interface Contract

### 2.1 Public Classes and Functions

#### `FactorStore`

```python
class FactorStore:
    """Registry and computation engine for quantitative factors."""

    def __init__(self, mongo_uri: str, db_name: str = "alphaforge") -> None:
        ...

    def register(
        self,
        name: str,
        category: FactorCategory,
        compute_fn: Callable[[pd.DataFrame], pd.Series],
        description: str = "",
        params_schema: dict | None = None,
    ) -> FactorMeta:
        """Register a new custom factor. Idempotent by name."""
        ...

    def compute(
        self,
        name: str,
        bars: pd.DataFrame,
        params: dict | None = None,
    ) -> pd.Series:
        """Compute a single factor for given OHLCV bars."""
        ...

    def compute_batch(
        self,
        names: list[str],
        bars: pd.DataFrame,
        params: dict | None = None,
    ) -> pd.DataFrame:
        """Compute multiple factors, returning a DataFrame indexed by (symbol, date)."""
        ...

    def list_factors(self, category: FactorCategory | None = None) -> list[FactorMeta]:
        """List all registered factors, optionally filtered by category."""
        ...

    def get_factor(self, name: str) -> FactorMeta:
        """Retrieve factor metadata by name. Raises FactorNotFoundError."""
        ...
```

#### `QlibAdapter`

```python
class QlibAdapter:
    """Bridge between AlphaForge data layer and Qlib binary format."""

    def __init__(self, provider_uri: str, region: str = "cn") -> None:
        ...

    def init_qlib(self) -> None:
        """Initialize Qlib with provider URI and region."""
        ...

    def dump_from_dataframe(
        self,
        df: pd.DataFrame,
        fields: list[str],
        instruments: list[str] | None = None,
    ) -> None:
        """Convert a DataFrame (symbol, date, open, close, high, low, volume, ...)
        into Qlib binary format under provider_uri.
        """
        ...

    def get_data_handler(
        self,
        handler_class: str,
        start_time: str,
        end_time: str,
        fit_start_time: str,
        fit_end_time: str,
        instruments: str = "csi300",
    ) -> Any:
        """Instantiate a Qlib DataHandler (Alpha158, Alpha360, or custom)."""
        ...
```

#### `ModelTrainer`

```python
class ModelTrainer:
    """Orchestrates model training with cross-validation and experiment tracking."""

    def __init__(
        self,
        experiment_tracker: ExperimentTracker,
        qlib_adapter: QlibAdapter,
    ) -> None:
        ...

    def train(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        experiment_name: str,
        tags: list[str] | None = None,
    ) -> ExperimentRecord:
        """Train a model and return the experiment record.

        Args:
            model_config: Model type, hyperparameters, and module path.
            dataset_config: Data handler, date splits, and label configuration.
            experiment_name: Human-readable experiment identifier.
            tags: Optional list of tags for filtering.

        Returns:
            ExperimentRecord with metrics, model path, and config snapshot.
        """
        ...

    def predict(
        self,
        experiment_id: str,
        start_time: str,
        end_time: str,
    ) -> pd.DataFrame:
        """Load a trained model and generate predictions for a date range.

        Returns DataFrame indexed by (date, instrument) with 'score' column.
        """
        ...
```

#### `ExperimentTracker`

```python
class ExperimentTracker:
    """Persist experiment metadata, hyperparameters, metrics, and artifact paths."""

    def __init__(self, mongo_uri: str, db_name: str = "alphaforge") -> None:
        ...

    def create_experiment(
        self,
        name: str,
        model_type: str,
        hyperparams: dict,
        dataset_config: dict,
        tags: list[str] | None = None,
    ) -> str:
        """Create a new experiment record. Returns experiment_id (UUID)."""
        ...

    def log_metrics(self, experiment_id: str, metrics: dict) -> None:
        """Log training/validation/test metrics."""
        ...

    def log_artifact(self, experiment_id: str, artifact_type: str, path: str) -> None:
        """Log a model file or other artifact path."""
        ...

    def get_experiment(self, experiment_id: str) -> ExperimentRecord:
        """Retrieve full experiment record by ID."""
        ...

    def list_experiments(
        self,
        model_type: str | None = None,
        tags: list[str] | None = None,
        limit: int = 100,
    ) -> list[ExperimentRecord]:
        """List experiments with optional filtering."""
        ...
```

### 2.2 Data Transfer Objects (Pydantic Models)

```python
from enum import Enum
from pydantic import BaseModel, Field
from typing import Literal
from datetime import datetime

class FactorCategory(str, Enum):
    PRICE_VOLUME = "price_volume"
    FINANCIAL = "financial"
    MICROSTRUCTURE = "microstructure"
    CUSTOM = "custom"

class FactorMeta(BaseModel):
    name: str
    category: FactorCategory
    description: str
    params_schema: dict | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)

class ModelConfig(BaseModel):
    model_type: Literal["lightgbm", "xgboost", "lstm", "transformer", "catboost"]
    module_path: str = "qlib.contrib.model.gbdt"  # or pytorch
    hyperparams: dict = Field(default_factory=dict)
    # Example LightGBM defaults:
    #   loss: "mse", colsample_bytree: 0.8879, learning_rate: 0.0421,
    #   subsample: 0.8789, lambda_l1: 205.7, lambda_l2: 580.98,
    #   max_depth: 8, num_leaves: 210, num_threads: 20

class DatasetConfig(BaseModel):
    handler_class: Literal["Alpha158", "Alpha360", "CustomHandler"]
    handler_module: str = "qlib.contrib.data.handler"
    start_time: str
    end_time: str
    fit_start_time: str
    fit_end_time: str
    instruments: str = "csi300"
    label_horizon: int = 5  # days; 5 for weekly, 20 for monthly

class ExperimentRecord(BaseModel):
    experiment_id: str
    name: str
    model_type: str
    hyperparams: dict
    dataset_config: dict
    metrics: dict = Field(default_factory=dict)
    artifacts: dict = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    status: Literal["running", "completed", "failed"] = "running"
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: datetime | None = None
```

---

## 3. Data Model

### 3.1 MongoDB Collections

#### `factors`

```json
{
  "_id": ObjectId,
  "name": "momentum_20d",
  "category": "price_volume",
  "description": "20-day price momentum",
  "params_schema": {
    "period": {"type": "integer", "default": 20, "min": 5, "max": 250}
  },
  "compute_fn_source": "def compute(bars, period=20): ...",
  "created_at": ISODate,
  "updated_at": ISODate
}
```

#### `factor_values` (Timeseries Collection)

```json
{
  "symbol": "600519.SH",
  "date": ISODate("2024-01-15"),
  "factor_name": "momentum_20d",
  "value": 0.0523,
  "params": {"period": 20}
}
```

- **Timeseries options**: `timeField: "date"`, `metaField: "factor_name"`, `granularity: "daily"`.

#### `research_experiments`

```json
{
  "_id": ObjectId,
  "experiment_id": "exp-uuid-v4",
  "name": "lightgbm_alpha158_csi300_2024",
  "model_type": "lightgbm",
  "hyperparams": {
    "loss": "mse",
    "colsample_bytree": 0.8879,
    "learning_rate": 0.0421,
    "subsample": 0.8789,
    "lambda_l1": 205.7,
    "lambda_l2": 580.98,
    "max_depth": 8,
    "num_leaves": 210,
    "num_threads": 20
  },
  "dataset_config": {
    "handler_class": "Alpha158",
    "start_time": "2018-01-01",
    "end_time": "2024-12-31",
    "fit_start_time": "2018-01-01",
    "fit_end_time": "2021-12-31",
    "instruments": "csi300",
    "label_horizon": 5
  },
  "metrics": {
    "ic": 0.0498,
    "icir": 0.3779,
    "rank_ic": 0.0505,
    "rank_icir": 0.4131,
    "annualized_return": 0.078,
    "sharpe_ratio": 0.907,
    "max_drawdown": -0.1168
  },
  "artifacts": {
    "model_path": "/data/models/exp-uuid-v4/model.pkl",
    "predictions_path": "/data/models/exp-uuid-v4/predictions.parquet"
  },
  "tags": ["lightgbm", "alpha158", "csi300", "weekly"],
  "status": "completed",
  "created_at": ISODate,
  "completed_at": ISODate
}
```

### 3.2 File System

```
/data/qlib/
  cn_data/
    features/           # Qlib binary feature data
    calendars/          # Trading day calendars
    instruments/        # Stock universe definitions (CSI300, CSI500, etc.)

/data/models/
  {experiment_id}/
    model.pkl           # Serialized trained model
    predictions.parquet # Prediction outputs
    config.yaml         # Snapshot of model + dataset config
```

---

## 4. Behavior

### 4.1 Factor Computation

1. **Registration**: `FactorStore.register()` validates the compute function signature and stores metadata in MongoDB.
2. **Computation**: `FactorStore.compute()` loads raw OHLCV bars from MongoDB `daily_bars`, applies the compute function, and stores results in `factor_values`.
3. **Batch Computation**: `FactorStore.compute_batch()` parallelizes across symbols using `ProcessPoolExecutor` (CPU-bound operations).
4. **Built-in Factors**: Qlib's Alpha158 and Alpha360 are computed via `QlibAdapter.get_data_handler()` and cached as Parquet files.

### 4.2 Model Training Pipeline

```
1. Data Preparation
   a. QlibAdapter.init_qlib() → ensure binary data exists
   b. QlibAdapter.get_data_handler() → instantiate Alpha158/Alpha360
   c. DatasetH splits data into train/valid/test by date

2. Model Initialization
   a. ModelTrainer reads ModelConfig
   b. Dynamically imports model class from Qlib (LGBModel, XGBModel, etc.)

3. Training
   a. model.fit(dataset) on train split
   b. Validation on valid split for early stopping
   c. ExperimentTracker logs metrics per fold

4. Evaluation
   a. model.predict(dataset) on test split
   b. Compute IC, RankIC, ICIR, portfolio returns
   c. ExperimentTracker.log_metrics() persists results

5. Artifact Storage
   a. Save model pickle to /data/models/{experiment_id}/
   b. Save predictions Parquet
   c. Save config snapshot YAML
```

### 4.3 Walk-Forward Validation

To prevent lookahead bias and overfitting:

- Use **expanding-window walk-forward**: train on [start, T], validate on [T+1, T+N], test on [T+N+1, T+N+M].
- Minimum **10-day purge window** between train and test to prevent information leakage.
- Per-fold scaler fitting to prevent data leakage.
- Block bootstrap confidence intervals for Sharpe ratio (10,000 resamples).

### 4.4 Signal Generation

1. `ModelTrainer.predict(experiment_id, start, end)` loads the trained model.
2. Generates prediction scores for all instruments in the universe.
3. Returns a DataFrame with columns: `date`, `instrument`, `score`.
4. Downstream `PortfolioService` ranks by score and constructs positions.

### 4.5 Error Handling

| Error | Cause | Response |
|-------|-------|----------|
| `FactorNotFoundError` | Requested factor not registered | HTTP 404, suggest similar factors |
| `QlibDataError` | Missing binary data or corrupted files | HTTP 500, trigger data re-dump |
| `ModelTrainingError` | Invalid hyperparams or insufficient data | HTTP 400, return validation errors |
| `ExperimentNotFoundError` | Invalid experiment_id | HTTP 404 |

---

## 5. Dependencies

### 5.1 External Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| `pyqlib` | >=0.9.0 | Core Qlib framework |
| `lightgbm` | >=4.0 | Gradient boosting model |
| `xgboost` | >=2.0 | Gradient boosting model |
| `torch` | >=2.0 | Deep learning models (LSTM, Transformer) |
| `pandas` | >=2.0 | Data manipulation |
| `numpy` | >=1.24 | Numerical computing |
| `pydantic` | >=2.0 | Config validation |
| `pymongo` | >=4.0 | MongoDB driver |
| `pyyaml` | >=6.0 | Config serialization |

### 5.2 Internal Dependencies

- `backend/app/data/` — Raw market data (daily_bars, instruments).
- `backend/app/strategy/` — Consumes prediction signals.
- `backend/app/portfolio/` — Uses ranked predictions for allocation.

### 5.3 Infrastructure

- MongoDB 6.0+ for factor metadata and experiment tracking.
- Local filesystem for Qlib binary data and model artifacts.
- Celery worker for async model training tasks.

---

## 6. Test Strategy

### 6.1 Unit Tests (`tests/unit/research/`)

| Test | Description |
|------|-------------|
| `test_factor_store.py` | Register, compute, and list factors with mocked MongoDB |
| `test_qlib_adapter.py` | DataFrame to Qlib format conversion with temp directories |
| `test_experiment_tracker.py` | CRUD operations on experiment records |
| `test_model_trainer.py` | Mock Qlib model fitting and metric logging |

### 6.2 Integration Tests (`tests/integration/research/`)

| Test | Description |
|------|-------------|
| `test_factor_pipeline.py` | End-to-end: register factor → compute → store → query |
| `test_qlib_workflow.py` | Full Qlib init → data handler → dummy model training |
| `test_experiment_lifecycle.py` | Create → train → log metrics → retrieve experiment |

### 6.3 E2E Tests (`tests/e2e/research/`)

| Test | Description |
|------|-------------|
| `test_research_api.py` | POST /api/v1/research/train → poll task → GET results |

### 6.4 Coverage Targets

- Factor computation logic: >= 90%
- Qlib adapter: >= 85%
- Experiment tracker: >= 90%
- Model trainer (orchestration): >= 80%

---

## 7. Future Work

- **RD-Agent Integration** (Phase 9): Automatic factor mining pipeline.
- **Deep Learning Models**: Transformer, TabNet, HIST model support.
- **Real-time Factor Updates**: Stream computation for intraday factors.
- **Distributed Training**: Multi-GPU support for large models.
