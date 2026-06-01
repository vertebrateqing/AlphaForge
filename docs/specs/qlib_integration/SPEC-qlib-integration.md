# SPEC — Qlib Integration

**Status**: Draft  
**Owner**: All Agents  
**Last Updated**: 2026-06-01

---

## 1. Goal

Replace AlphaForge's 16 hand-written pandas factors with Qlib's production-grade
Alpha158 and Alpha360 factor libraries. Reuse Qlib's LightGBM model training and
TopkDropoutStrategy for stock selection. Minimise custom code where Qlib already
has a battle-tested implementation.

---

## 2. Architecture

```
AkShare (OHLCV Parquet)
       ↓
QlibDataWriter              ← NEW: converts Parquet → Qlib binary (.bin)
       ↓
~/.qlib/qlib_data/cn_data/  ← Qlib native data directory
       ↓
qlib.init(provider_uri, region=REG_CN)
       ↓
┌─────────────────────────────────────────┐
│  QlibFactorStore  (replaces FactorStore)│
│  • Alpha158: 158 factors                │
│  • Alpha360: 360 factors                │
│  • LLM-generated: registered at runtime │
└─────────────────────────────────────────┘
       ↓
QlibModelTrainer            ← NEW: wraps qlib.contrib.model.gbdt.LGBModel
       ↓
QlibSelector                ← NEW: wraps qlib.contrib.strategy.TopkDropoutStrategy
       ↓
BacktestEngine              ← KEEP existing (T+1, stamp duty, price limits)
```

---

## 3. Module Breakdown

### 3.1 QlibDataWriter  (`backend/app/research/qlib_data_writer.py`)

Converts AlphaForge's Parquet/DataFrame data into Qlib `.bin` format.

```python
class QlibDataWriter:
    def __init__(self, qlib_dir: str = "~/.qlib/qlib_data/cn_data") -> None: ...

    def write_bars(
        self,
        bars_dict: dict[str, pd.DataFrame],  # symbol -> OHLCV DataFrame
        overwrite: bool = False,
    ) -> int:
        """Convert bars_dict to Qlib binary format.
        
        Each symbol gets:
          - features/: open.bin, close.bin, high.bin, low.bin, volume.bin, factor.bin
          - calendars/day.txt  (trading dates)
          - instruments/all.txt (symbol list)
        
        Returns count of symbols written.
        """

    def init_qlib(self) -> None:
        """Call qlib.init() with this writer's provider_uri."""
```

Qlib binary format per field: float32, one value per trading day, in date order.
Calendar file: one date per line, YYYY-MM-DD format.
Instruments file: `{symbol}\t{start_date}\t{end_date}` per line.

### 3.2 QlibFactorStore  (`backend/app/research/qlib_factor_store.py`)

Wraps Qlib's Alpha158/Alpha360 handlers. Replaces `FactorStore` as the canonical
factor computation engine.

```python
class QlibFactorStore:
    """Compute Alpha158/Alpha360 factors via Qlib DataHandler."""

    ALPHA158_FIELDS: list[str]  # 158 factor names
    ALPHA360_FIELDS: list[str]  # 360 factor names

    def __init__(self, qlib_dir: str = "~/.qlib/qlib_data/cn_data") -> None:
        """Init and call qlib.init() if not already done."""

    def compute_alpha158(
        self,
        instruments: list[str],
        start_time: str,
        end_time: str,
        fit_start_time: str,
        fit_end_time: str,
    ) -> pd.DataFrame:
        """Return Alpha158 feature matrix.
        
        Returns DataFrame with MultiIndex (datetime, instrument),
        columns = 158 factor names.
        Preprocessing: DropnaLabel → CSZScoreNorm (matching Qlib defaults).
        """

    def compute_alpha360(
        self,
        instruments: list[str],
        start_time: str,
        end_time: str,
    ) -> pd.DataFrame:
        """Return Alpha360 feature matrix (360 columns)."""

    def register_llm_factor(
        self,
        name: str,
        compute_fn: Callable[[pd.DataFrame], pd.Series],
        description: str = "",
    ) -> None:
        """Register an LLM-generated factor alongside Alpha158/360."""

    def compute_combined(
        self,
        instruments: list[str],
        start_time: str,
        end_time: str,
        factor_set: str = "alpha158",      # "alpha158" | "alpha360" | "combined"
        include_llm_factors: bool = True,
    ) -> pd.DataFrame:
        """Return factor matrix combining Qlib built-ins + LLM factors."""

    def list_factors(self, factor_set: str = "alpha158") -> list[str]:
        """List all factor names for a given set."""
```

Alpha158 factor names (158 total):
- KBAR (9): KMID, KLEN, KMID2, KUP, KUP2, KLOW, KLOW2, KSFT, KSFT2
- PRICE (5): OPEN0, HIGH0, LOW0, VWAP0, (CLOSE implicit)
- ROLLING across windows [5,10,20,30,60] (29 types × 5 windows = 145, deduped to 144):
  ROC, MA, STD, BETA, RSQR, RESI, MAX, MIN, QTLU, QTLD, RANK, RSV,
  IMAX, IMIN, IMXD, CORR, CORD, CNTP, CNTN, CNTD, SUMP, SUMN, SUMD,
  VMA, VSTD, WVMA, VSUMP, VSUMN, VSUMD

Alpha360 factor names (360 total):
- CLOSE0..59, OPEN0..59, HIGH0..59, LOW0..59, VWAP0..59 (5 × 60 = 300)
- VOLUME0..59 (60)
Total: 360

### 3.3 QlibModelTrainer  (`backend/app/research/qlib_model_trainer.py`)

Wraps `qlib.contrib.model.gbdt.LGBModel` directly.

```python
class QlibModelTrainer:
    """Train LightGBM via Qlib's native model interface."""

    DEFAULT_HYPERPARAMS = {
        "loss": "mse",
        "colsample_bytree": 0.8879,
        "learning_rate": 0.0421,
        "subsample": 0.8789,
        "lambda_l1": 205.7,
        "lambda_l2": 580.98,
        "max_depth": 8,
        "num_leaves": 210,
        "num_threads": 4,
        "n_estimators": 500,
        "early_stopping_rounds": 50,
    }

    def __init__(
        self,
        experiment_tracker: ExperimentTracker,
        qlib_factor_store: QlibFactorStore,
        models_dir: str = "/tmp/alphaforge_qlib_models",
    ) -> None: ...

    async def train(
        self,
        experiment_id: str,
        instruments: list[str],
        train_start: str,
        train_end: str,
        valid_start: str,
        valid_end: str,
        test_start: str,
        test_end: str,
        factor_set: str = "alpha158",
        label_expr: str = "Ref($close,-2)/Ref($close,-1)-1",  # Qlib default T+1
        hyperparams: dict | None = None,
    ) -> dict[str, Any]:
        """Train LGBModel on Qlib Alpha158/360 features.
        
        Returns metrics: IC, RankIC, ICIR, RankICIR, annualized_return.
        Saves model to models_dir/{experiment_id}/model.pkl
        """

    async def predict(
        self,
        experiment_id: str,
        instruments: list[str],
        start_time: str,
        end_time: str,
    ) -> pd.DataFrame:
        """Load model and predict scores.
        
        Returns DataFrame with columns: [instrument, date, score]
        sorted by (date, score desc).
        """
```

### 3.4 QlibSelector  (`backend/app/research/qlib_selector.py`)

Wraps `qlib.contrib.strategy.TopkDropoutStrategy`.

```python
class QlibSelector:
    """Stock selection using Qlib's TopkDropoutStrategy."""

    def __init__(
        self,
        topk: int = 50,
        n_drop: int = 5,
    ) -> None: ...

    def select(
        self,
        pred_scores: pd.DataFrame,   # columns: instrument, date, score
        as_of_date: str,
        current_holdings: set[str],
    ) -> tuple[list[str], list[str], list[str]]:
        """Apply TopkDropout logic: returns (new_holdings, to_buy, to_sell).
        
        If qlib.contrib.strategy is available: delegate to TopkDropoutStrategy.
        Otherwise: fall back to existing TopkDropoutSelector.
        """
```

---

## 4. Migration Plan

### Step 1: Install Qlib
Add to `requirements.txt`:
```
pyqlib>=0.9.0,<1.0
```

### Step 2: Data layer
- `QlibDataWriter.write_bars()` reads from existing AkShare Parquet cache
- Writes to `~/.qlib/qlib_data/cn_data/` in Qlib binary format
- `qlib.init()` called once at startup
- Config: add `qlib_data_dir: str = "~/.qlib/qlib_data/cn_data"` to `Settings`

### Step 3: Remove old FactorStore built-ins
- Delete all `_register_builtins()` content from `factor_store.py`
- Keep `FactorStore` class but empty its registry on init
- `QlibFactorStore` becomes the new primary factor engine
- `FactorStore` kept for LLM-generated factor registration only

### Step 4: Update AlphaResearchPipeline
Replace in `pipeline.py`:
```python
# Before
features_df = self._factor_store.compute_batch(factor_names, bars_df)

# After
features_df = self._qlib_factor_store.compute_combined(
    instruments=list(bars_dict.keys()),
    start_time=train_start,
    end_time=train_end,
    factor_set="alpha158",
    include_llm_factors=True,
)
```

### Step 5: Update ModelTrainer
- `ModelTrainer` (existing): keep for LLM factor training with sklearn fallback
- `QlibModelTrainer` (new): use for Alpha158/360 model training
- `AlphaResearchService` uses `QlibModelTrainer` when Qlib data is available

### Step 6: Update API schemas
Add to `BacktestRunCreate`:
```python
factor_set: Literal["alpha158", "alpha360", "custom"] = "alpha158"
use_qlib_model: bool = True
```

---

## 5. Backward Compatibility

- If Qlib data dir does not exist: fall back to existing pandas FactorStore
- If `qlib.init()` fails: log warning, use existing factor computation
- All existing 290 tests must still pass
- New Qlib-specific tests in `tests/unit/research/test_qlib_*.py`

---

## 6. Test Strategy

| Test | Description |
|------|-------------|
| `test_qlib_data_writer.py` | Write synthetic bars → verify .bin files created |
| `test_qlib_factor_store.py` | Alpha158 shape (n_dates × 158), no lookahead |
| `test_qlib_model_trainer.py` | Train on synthetic data, verify IC metric keys |
| `test_qlib_selector.py` | TopkDropout with mock scores, verify n_drop limit |
| `test_qlib_pipeline.py` | End-to-end with synthetic data |

---

## 7. Config Changes

`backend/.env.example`:
```
QLIB_DATA_DIR=~/.qlib/qlib_data/cn_data
```

`backend/app/config.py`:
```python
qlib_data_dir: str = "~/.qlib/qlib_data/cn_data"
qlib_region: str = "cn"
qlib_factor_set: str = "alpha158"   # "alpha158" | "alpha360"
```
