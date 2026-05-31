# Qlib Integration Guide for AlphaForge

**Date**: 2026-05-31  
**Scope**: Preparing A-share data for Microsoft Qlib, recommended workflow, key configuration parameters, and code snippets.

---

## 1. Overview

Microsoft Qlib is the research backbone of AlphaForge. This guide documents how to:

1. Prepare A-share data from AkShare for Qlib consumption.
2. Configure Qlib for China A-share market rules (T+1, limit up/down, 100-share lots).
3. Execute the standard workflow: Data → Features → Models → Backtest.
4. Use Qlib's built-in Alpha models and Risk models.

---

## 2. Data Preparation

### 2.1 Installation

```bash
pip install pyqlib akshare pandas numpy tqdm
```

### 2.2 Fetching Data from AkShare

AkShare is the recommended free data source for A-shares. Qlib's official data download is currently disabled.

```python
import akshare as ak
import pandas as pd
from pathlib import Path

DATA_DIR = Path("~/alphaforge_data/raw").expanduser()
DATA_DIR.mkdir(parents=True, exist_ok=True)


def fetch_stock_daily(symbol: str, start: str, end: str, adjust: str = "qfq") -> pd.DataFrame:
    """Fetch daily bars for a single A-share stock.

    Args:
        symbol: Stock code (e.g. "600519" for Kweichow Moutai).
        start: Start date (YYYYMMDD).
        end: End date (YYYYMMDD).
        adjust: Adjustment type — "qfq" (前复权) or "hfq" (后复权).

    Returns:
        DataFrame with Qlib-compatible column names.
    """
    df = ak.stock_zh_a_hist(
        symbol=symbol,
        period="daily",
        start_date=start,
        end_date=end,
        adjust=adjust,
    )

    # Rename to Qlib format
    df = df.rename(columns={
        "日期": "date",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume",
        "成交额": "amount",
        "振幅": "amplitude",
        "涨跌幅": "pct_change",
        "涨跌额": "change",
        "换手率": "turnover",
    })

    df["symbol"] = symbol
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    return df[["symbol", "date", "open", "close", "high", "low", "volume", "amount"]]


def fetch_universe(symbols: list[str], start: str, end: str) -> pd.DataFrame:
    """Fetch daily bars for multiple stocks and concatenate."""
    frames = []
    for sym in symbols:
        try:
            df = fetch_stock_daily(sym, start, end)
            frames.append(df)
        except Exception as e:
            print(f"Failed to fetch {sym}: {e}")
    return pd.concat(frames, ignore_index=True)
```

### 2.3 Converting to Qlib Binary Format

Qlib stores data in a custom binary format for fast random access.

```python
from qlib.data.dataset.loader import StaticDataLoader
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data import D
from qlib.config import C
from qlib.constant import REG_CN
import qlib

QLIB_DATA_DIR = Path("~/.qlib/qlib_data/cn_data").expanduser()


def dump_to_qlib(df: pd.DataFrame, qlib_dir: Path) -> None:
    """Dump a DataFrame to Qlib binary format.

    Expected columns: symbol, date, open, close, high, low, volume
    """
    # Ensure directory exists
    qlib_dir.mkdir(parents=True, exist_ok=True)

    # Save as CSV first (Qlib's dump_bin.py expects CSV input)
    csv_dir = qlib_dir / "csv_temp"
    csv_dir.mkdir(exist_ok=True)

    for symbol, group in df.groupby("symbol"):
        group = group.drop(columns=["symbol"])
        group.to_csv(csv_dir / f"{symbol}.csv", index=False)

    # Use Qlib's dump_bin.py
    from qlib.tests.data import GetData
    from qlib.data.dataset.loader import StaticDataLoader

    # Alternative: use Qlib's built-in dump script
    import subprocess
    cmd = [
        "python", "-m", "qlib.scripts.dump_bin",
        "dump_all",
        "--csv_path", str(csv_dir),
        "--qlib_dir", str(qlib_dir),
        "--date_field_name", "date",
        "--include_fields", "open,close,high,low,volume,amount",
        "--symbol_field_name", "symbol",
    ]
    subprocess.run(cmd, check=True)
```

### 2.4 Data Directory Structure

After conversion, Qlib expects this structure:

```
~/.qlib/qlib_data/cn_data/
├── features/
│   ├── sh600000/
│   │   ├── open.day.bin
│   │   ├── close.day.bin
│   │   ├── high.day.bin
│   │   ├── low.day.bin
│   │   ├── volume.day.bin
│   │   └── amount.day.bin
│   ├── sz000001/
│   └── ...
├── calendars/
│   └── day.txt          # Trading day calendar
└── instruments/
    ├── all.txt          # All stocks
    ├── csi300.txt       # CSI 300 constituents
    └── csi500.txt       # CSI 500 constituents
```

---

## 3. Qlib Initialization for A-Share

### 3.1 Basic Initialization

```python
import qlib
from qlib.constant import REG_CN

qlib.init(
    provider_uri="~/.qlib/qlib_data/cn_data",
    region=REG_CN,  # Critical: sets T+1, 100-unit trading, 10% limit
)
```

### 3.2 Key A-Share Configuration Parameters

| Parameter | REG_CN Value | Description |
|-----------|-------------|-------------|
| `trade_unit` | 100 | Minimum lot size (100 shares) |
| `limit_threshold` | 0.099 | ~10% daily price limit |
| `deal_price` | `close` | Default execution price |
| `open_cost` | 0.0005 | 0.05% commission on buy |
| `close_cost` | 0.0015 | 0.15% total cost on sell (commission + stamp duty) |
| `min_cost` | 5 | Minimum commission per trade (¥5) |
| `shift` | 1 | T+1 execution lag |

```python
from qlib.config import C

# Verify A-share settings
print(C.trade_unit)          # 100
print(C.limit_threshold)     # 0.099
print(C.deal_price)          # close
```

### 3.3 Custom Configuration

```python
import qlib
from qlib.config import C
from qlib.constant import REG_CN

# Override specific settings
C.trade_unit = 100
C.limit_threshold = 0.099
C.deal_price = "close"
C.open_cost = 0.0005
C.close_cost = 0.0015
C.min_cost = 5

qlib.init(
    provider_uri="~/.qlib/qlib_data/cn_data",
    region=REG_CN,
)
```

---

## 4. Recommended Workflow

### 4.1 Standard Pipeline

```
Step 1: Data Preparation
    └── AkShare → CSV → Qlib binary (dump_bin.py)

Step 2: Feature Engineering
    └── Alpha158 (158 factors) or Alpha360 (360 factors)
    └── Custom factors via DataHandler

Step 3: Model Training
    └── LightGBM / XGBoost / LSTM / Transformer
    └── Walk-forward validation

Step 4: Backtest
    └── Signal generation → Portfolio construction → Performance analysis
```

### 4.2 Complete Workflow Example

```python
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset import DatasetH
from qlib.contrib.model.gbdt import LGBModel
from qlib.contrib.strategy.strategy import TopkDropoutStrategy
from qlib.contrib.evaluate import backtest as qlib_backtest
from qlib.utils import init_instance_by_config
from qlib.workflow import R
from qlib.workflow.record_temp import SignalRecord, PortAnaRecord
import qlib

# 1. Initialize Qlib
qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region=REG_CN)

# 2. Define data handler configuration
data_handler_config = {
    "start_time": "2018-01-01",
    "end_time": "2024-12-31",
    "fit_start_time": "2018-01-01",
    "fit_end_time": "2021-12-31",
    "instruments": "csi300",
    "label": ["Ref($close, -2) / Ref($close, -1) - 1"],  # T+1 adjusted label
}

# 3. Define model configuration
model_config = {
    "class": "LGBModel",
    "module_path": "qlib.contrib.model.gbdt",
    "kwargs": {
        "loss": "mse",
        "colsample_bytree": 0.8879,
        "learning_rate": 0.0421,
        "subsample": 0.8789,
        "lambda_l1": 205.6999,
        "lambda_l2": 580.9768,
        "max_depth": 8,
        "num_leaves": 210,
        "num_threads": 20,
    },
}

# 4. Define dataset configuration
dataset_config = {
    "class": "DatasetH",
    "module_path": "qlib.data.dataset",
    "kwargs": {
        "handler": {
            "class": "Alpha158",
            "module_path": "qlib.contrib.data.handler",
            "kwargs": data_handler_config,
        },
        "segments": {
            "train": ("2018-01-01", "2021-12-31"),
            "valid": ("2022-01-01", "2022-12-31"),
            "test": ("2023-01-01", "2024-12-31"),
        },
    },
}

# 5. Initialize model and dataset
model = init_instance_by_config(model_config)
dataset = init_instance_by_config(dataset_config)

# 6. Train model
model.fit(dataset)

# 7. Generate predictions
pred = model.predict(dataset)

# 8. Backtest configuration (A-share specific)
backtest_config = {
    "start_time": "2023-01-01",
    "end_time": "2024-12-31",
    "account": 100000000,  # 100M CNY
    "benchmark": "SH000300",  # CSI 300
    "exchange_kwargs": {
        "freq": "day",
        "limit_threshold": 0.099,
        "deal_price": "close",
        "open_cost": 0.0005,
        "close_cost": 0.0015,
        "min_cost": 5,
        "trade_unit": 100,
    },
}

# 9. Portfolio strategy
strategy_config = {
    "class": "TopkDropoutStrategy",
    "module_path": "qlib.contrib.strategy.strategy",
    "kwargs": {
        "topk": 50,
        "n_drop": 5,
        "signal": pred,
    },
}

strategy = init_instance_by_config(strategy_config)

# 10. Run backtest
from qlib.contrib.evaluate import long_short_backtest

result = long_short_backtest(
    pred=pred,
    topk=50,
    shift=1,              # T+1 execution
    trade_unit=100,       # China lot size
    limit_threshold=0.1,  # 10% limit up/down
    open_cost=0.0005,
    close_cost=0.0015,
    min_cost=5,
)

print(result)
```

---

## 5. Built-in Models

### 5.1 Alpha Models (Prediction)

| Model | Module Path | Type | Best For |
|-------|-------------|------|----------|
| LightGBM | `qlib.contrib.model.gbdt` | Tree | Primary A-share model |
| XGBoost | `qlib.contrib.model.gbdt` | Tree | Risk-return balance |
| CatBoost | `qlib.contrib.model.gbdt` | Tree | Categorical features |
| LSTM | `qlib.contrib.model.pytorch` | Deep Learning | Temporal patterns |
| ALSTM | `qlib.contrib.model.pytorch` | Deep Learning | Attention-based |
| Transformer | `qlib.contrib.model.pytorch` | Deep Learning | Self-attention |
| TRA | `qlib.contrib.model.pytorch` | Specialized | Highest IR |

### 5.2 Factor Libraries

| Library | Factors | Stability | Raw Predictive Power |
|---------|---------|-----------|---------------------|
| Alpha158 | 158 | Lower (IC std 0.130) | Higher IC |
| Alpha360 | 360 | **Higher** (IC std 0.119) | Lower IC |

> **Key Insight**: Alpha360 achieves better portfolio returns (AER, IR) despite lower raw IC because of its greater stability.

### 5.3 Portfolio Strategies

| Strategy | Module Path | Description |
|----------|-------------|-------------|
| TopkDropoutStrategy | `qlib.contrib.strategy.strategy` | Hold top-k, replace bottom with new top |
| EnhancedIndexingStrategy | `qlib.contrib.strategy.strategy` | Track index with alpha overlay |
| WeightStrategyBase | `qlib.contrib.strategy.strategy` | Custom weight allocation |

---

## 6. Handling A-Share-Specific Rules

### 6.1 T+1 Settlement

Qlib's label construction accounts for T+1:

```python
# Alpha158 default label
label = ["Ref($close, -2) / Ref($close, -1) - 1"]
```

This means: buy at T+1 close, sell at T+2 close.

In backtest, always use `shift=1`:

```python
result = long_short_backtest(pred=pred, shift=1, ...)
```

### 6.2 Limit Up/Down (涨停/跌停)

```python
exchange_kwargs = {
    "limit_threshold": 0.099,  # 9.9% ≈ 10%
    "deal_price": "close",
}
```

> Note: ST stocks have 5% limits. For precise simulation, filter ST stocks from the universe or use a custom exchange with per-symbol limits.

### 6.3 Transaction Costs

A-share cost model:

| Component | Rate | Notes |
|-----------|------|-------|
| Commission (buy) | 0.03% | Broker fee, minimum ¥5 |
| Commission (sell) | 0.03% | Broker fee, minimum ¥5 |
| Stamp duty (sell) | 0.1% | Government tax, sell only |
| Transfer fee | 0.002% | Both sides |

```python
exchange_kwargs = {
    "open_cost": 0.0005,   # Commission + transfer fee
    "close_cost": 0.0015,  # Commission + stamp duty + transfer fee
    "min_cost": 5,
}
```

### 6.4 Trade Unit (100 Shares)

```python
C.trade_unit = 100  # Default for REG_CN
```

Order quantities are automatically rounded to multiples of 100.

---

## 7. Custom Data Provider

If you need to feed data directly from MongoDB or another source without converting to Qlib binary:

```python
from qlib.data.dataset.loader import StaticDataLoader
from qlib.data.dataset.handler import DataHandlerLP
import pandas as pd

class MongoDBDataLoader(StaticDataLoader):
    """Custom data loader that fetches from MongoDB."""

    def __init__(self, mongo_client, db_name: str, collection: str):
        self.mongo = mongo_client
        self.db = db_name
        self.collection = collection

    def load(self, instruments, start_time, end_time) -> pd.DataFrame:
        query = {
            "symbol": {"$in": list(instruments)},
            "date": {"$gte": start_time, "$lte": end_time},
        }
        cursor = self.mongo[self.db][self.collection].find(query)
        df = pd.DataFrame(list(cursor))
        df = df.drop(columns=["_id"])
        df = df.set_index(["symbol", "date"])
        return df

# Usage in DataHandler
handler = DataHandlerLP(
    instruments="csi300",
    start_time="2020-01-01",
    end_time="2024-12-31",
    data_loader=MongoDBDataLoader(mongo_client, "alphaforge", "daily_bars"),
)
```

---

## 8. Common Issues and Solutions

| Issue | Cause | Solution |
|-------|-------|----------|
| `Length mismatch` error | DataHandler feature/label misalignment | Check date alignment, ensure no NaN in labels |
| `No data` error | Missing binary data or wrong provider_uri | Verify `~/.qlib/qlib_data/cn_data/features/` exists |
| Slow training | Too many features or large dataset | Use Alpha158 instead of Alpha360; reduce `num_threads` |
| Negative returns in backtest | Overfitting or lookahead bias | Use walk-forward validation, purge windows |
| Memory error | Large dataset with deep learning model | Reduce batch size, use LightGBM instead |

---

## 9. References

- [Qlib GitHub](https://github.com/microsoft/qlib)
- [Qlib Documentation](https://qlib.readthedocs.io/)
- [Qlib Data Layer Docs](https://qlib.readthedocs.io/en/latest/component/data.html)
- [Qlib Portfolio Strategy Docs](https://qlib.readthedocs.io/en/v0.8.1/component/strategy.html)
- [AkShare GitHub](https://github.com/akfamily/akshare)
- [AkShare Documentation](https://www.akshare.xyz/)
- [量化投资新手必看：如何用qlib+akshare快速搭建本地股票数据库](https://blog.csdn.net/weixin_29055137/article/details/159452545)
- [Qlib保姆级实战：从AKShare数据清洗到LightGBM量化策略全流程](https://blog.csdn.net/qq_45684508/article/details/157939064)
