# SPEC: quant_research 重构

**版本**: 1.0  
**状态**: 待实现  
**日期**: 2026-06-02

---

## 1. 目标

将当前职责混乱的三层结构（`scripts/`、`alpha_research/`、`research/`）合并为
**一个职责清晰的模块 `backend/app/quant_research/`**，完全参照 QuantAlpha 的实现路径：

```
AkShare 行情数据
    ↓ (Qlib binary format)
Alpha158（158 个价量因子，Qlib 原生）
    ↓ (CSRankNorm 截面归一化)
LGBModel（Qlib 原生 LightGBM）
    ↓ (T+1 open 成交)
TopkDropoutStrategy + qlib_backtest（Qlib 原生回测）
    ↓
risk_analysis → 指标 + 月度报告
```

进化搜索（假设生成 → 变异 → 交叉）**仍由 Claude skill 驱动**，Python 只负责
"给定一组参数，跑完整 pipeline 并返回指标"，不在 Python 里实现搜索逻辑。

---

## 2. 删除清单

### 2.1 完整删除的目录

| 目录 | 原因 |
|------|------|
| `backend/app/alpha_research/` | LLM-in-the-loop Python 代码，全部由 Claude skill 替代 |
| `backend/app/research/` | 已被 `quant_research/` 取代，qlib_*.py 逻辑迁移进去 |
| `backend/app/strategy/` | 抽象层无实际用处，选股逻辑由 Qlib TopkDropoutStrategy 承担 |
| `backend/app/selection/` | 选股逻辑由 Qlib TopkDropoutStrategy 承担 |

### 2.2 删除的 API / 服务文件

| 文件 | 原因 |
|------|------|
| `backend/app/api/v1/alpha_research.py` | auto_research 接口，按需求删除 |
| `backend/app/api/v1/research.py` | 对应 research/ 模块，一并删除 |
| `backend/app/services/alpha_research_service.py` | 依赖 alpha_research/ |
| `backend/app/services/research_service.py` | 依赖 research/ |
| `backend/app/services/selection_service.py` | 依赖 selection/ |
| `backend/app/services/strategy_service.py` | 依赖 strategy/ |
| `backend/app/tasks/research_tasks.py` | 依赖 research/ |
| `backend/app/schemas/research.py` | 随 research/ 删除 |
| `backend/app/schemas/selection.py` | 随 selection/ 删除 |
| `backend/app/schemas/strategy.py` | 随 strategy/ 删除 |
| `backend/app/validation/` | 整个目录，依赖 research/ 和 strategy/ |

### 2.2b 完整删除：backtest 相关

| 路径 | 原因 |
|------|------|
| `backend/app/backtest/` | 整个目录；`quant_research/` 用 Qlib 原生 `qlib.backtest`，不再需要自研引擎 |
| `backend/app/services/backtest_service.py` | 唯一消费方是 `/backtests` API，随端点一起删 |
| `backend/app/tasks/backtest_tasks.py` | Celery 异步任务，依赖 backtest_service |
| `backend/app/api/v1/backtests.py` | REST 端点，重构后由 `quant_research/` 重新设计 |
| `backend/app/models/backtest.py` | ORM 模型，随端点一起废弃 |
| `backend/app/schemas/backtest.py` | 请求/响应 schema，随端点废弃 |

`tasks/backtest_tasks` 同时从 `core/celery_app.py` 的 `include` 列表移除。  
`api/v1/router.py` 移除 `backtests` router 注册。

> **后续**：`/backtests` 端点将在 `quant_research/` 稳定后重新设计，
> 直接复用 `quant_research.pipeline.run(config)` 作为后端实现。

### 2.3 删除的 scripts/ 文件

| 文件 | 原因 |
|------|------|
| `scripts/run_pipeline_full.py` | 被 `scripts/run.py` + `quant_research/pipeline.py` 取代 |
| `scripts/loop_runner.py` | 数据获取逻辑迁移到 `quant_research/data.py` |
| `scripts/select_top10.py` | 废弃 |
| `scripts/config.json` | 旧格式，被新 `RunConfig` 取代 |
| `scripts/alpha_research_config.json` | 旧日志配置，删除 |
| `scripts/alpha_research_log.md` | 旧研究日志，删除 |
| `scripts/loop_log.md` | 旧日志，删除 |
| `scripts/loop_history.jsonl` | 旧日志，删除 |
| `scripts/configs/` | 旧测试配置目录，删除 |
| `scripts/reports/` | 旧报告目录，删除（新报告写入 `runs/` 目录） |

### 2.4 删除的文档

| 文件 | 原因 |
|------|------|
| `docs/RESEARCH.md` | 对应旧 research/ 模块 |
| `docs/QLIB_INTEGRATION.md` | 内容迁移进 DESIGN.md |
| `docs/pipeline_review.md` | 历史审查报告，已修复 |
| `PROGRESS.md` | 进度日志，已过时 |

### 2.5 保留不动

| 路径 | 说明 |
|------|------|
| `backend/app/api/v1/` (其余) | auth/market/portfolios/trading 等（backtests 端点已删） |
| `backend/app/core/` | 数据库、celery、logging |
| `backend/app/data/akshare_adapter.py` | AkShare 适配器（数据获取复用） |
| `backend/app/models/` | ORM 模型 |
| `backend/app/schemas/` (通用部分) | auth/market/portfolio/trading |
| `scripts/.cache/` | Parquet 行情缓存，不动 |
| `.claude/commands/` | Claude skill 文件，重写内容 |
| `CLAUDE.md` | 更新内容 |
| `DESIGN.md` | 更新内容 |

---

## 3. 新模块结构：`backend/app/quant_research/`

```
backend/app/quant_research/
├── __init__.py              # 仅导出 run()
├── config.py                # RunConfig dataclass（所有可调参数）
├── data.py                  # AkShare 拉数据 + 写 Qlib binary（合并自 qlib_data_writer + loop_runner.fetch_bars）
├── pipeline.py              # 主编排：data → Alpha158 → LGBModel → backtest → report
└── report.py                # 月度收益/持仓快照/Markdown 报告（从 run_pipeline_full.py 提取）
```

### 3.1 `config.py` — RunConfig

```python
from dataclasses import dataclass, field
from typing import Any

@dataclass
class RunConfig:
    # 身份
    run_id:       str  = ""
    phase:        str  = "mutation"   # original | mutation | crossover
    hypothesis:   str  = ""

    # 股票池
    universe:     str  = "csi300"    # "csi300" | 股票代码列表

    # 时间段（必须非重叠，测试期必须最晚）
    train_start:  str  = "2018-01-01"
    train_end:    str  = "2023-11-30"
    valid_start:  str  = "2023-12-01"
    valid_end:    str  = "2024-05-31"
    test_start:   str  = "2024-12-01"
    test_end:     str  = "2025-05-31"

    # 策略参数（TopkDropoutStrategy，默认值来自 QuantAlpha configs/backtest.yaml）
    topk:         int  = 50
    n_drop:       int  = 5

    # 标签（Alpha158 label 表达式，Qlib DSL）
    label_expr:   str  = "Ref($close,-2)/Ref($close,-1)-1"  # 默认 T+2 日收益

    # 初始资金
    account:      float = 10_000_000

    # 模型超参（完全参照 QuantAlpha configs/backtest.yaml，不携带任何历史搜索结论）
    model_params: dict[str, Any] = field(default_factory=lambda: {
        "loss":                 "mse",
        "learning_rate":        0.1,
        "max_depth":            8,
        "num_leaves":           210,
        "colsample_bytree":     0.8879,
        "subsample":            0.8789,
        "lambda_l1":            205.6999,
        "lambda_l2":            580.9768,
        "num_threads":          4,
        "seed":                 42,
        "early_stopping_rounds": 50,
        "n_estimators":         500,
        "min_child_samples":    100,
    })

    @classmethod
    def from_json(cls, path: str) -> "RunConfig": ...
    def to_json(self, path: str) -> None: ...
```

### 3.2 `data.py` — 数据层

**职责**：AkShare 拉取 → Parquet 缓存 → Qlib binary 写入

```python
def fetch_bars(code: str, start: str, end: str) -> pd.DataFrame:
    """从 AkShare 获取日线数据，带 Parquet 本地缓存（scripts/.cache/）。
    返回列：date, open, high, low, close, volume, factor(=1.0), vwap
    """

def write_qlib_data(
    bars_dict: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame,
    qlib_dir: Path,
) -> tuple[list[str], list[str]]:
    """写入 Qlib binary 格式。
    返回 (global_calendar, qlib_symbols)
    格式：first float32 = start_index，后续 float32 数组
    """
```

规则：
- Parquet 缓存路径：`scripts/.cache/{code}.parquet`
- Qlib 数据目录：`~/.qlib/qlib_data/cn_data`（每次跑前全量重建）
- fields：`["open","high","low","close","volume","factor","vwap"]`
- vwap = (open+high+low+close)/4（AkShare 无 tick 数据时的近似）
- factor = 1.0（价格已前复权）

### 3.3 `pipeline.py` — 主编排

**职责**：给定 `RunConfig`，完整跑一遍 pipeline，返回指标字典

```python
def run(config: RunConfig) -> dict[str, Any]:
    """
    完整 QuantAlpha pipeline：
      1. 数据准备（data.fetch_bars → data.write_qlib_data）
      2. Qlib init
      3. Alpha158 DataHandler（fit 仅在 train 段）
      4. DatasetH（train/valid/test 三段）
      5. LGBModel.fit(dataset)（early stopping 监控 valid）
      6. model.predict(dataset, segment="test")
      7. qlib_backtest（TopkDropoutStrategy，deal_price="open" T+1）
      8. risk_analysis + 月度分解 + 持仓快照
      9. 保存报告到 runs/{run_id}/

    Returns:
        {
          "annualized_return": float,   # 策略年化收益
          "sharpe_ratio":      float,   # 策略收益/策略波动
          "max_drawdown":      float,
          "information_ratio": float,   # 超额收益/超额波动
          "win_rate":          float,
          "report_path":       str,
        }

    Raises:
        RuntimeError: backtest 失败时（不静默返回零）
    """
```

关键实现约束（参照 QuantAlpha `configs/backtest.yaml`）：

| 参数 | 值 | 来源 |
|------|-----|------|
| learn_processors | Fillna → ProcessInf → DropnaLabel → CSRankNorm(feature) → CSRankNorm(label) | QuantAlpha |
| infer_processors | Fillna → ProcessInf → CSRankNorm(feature) → CSRankNorm(label) | QuantAlpha |
| fit_start_time / fit_end_time | = train_start / train_end | 防泄露 |
| deal_price | "open" | T+1 次日开盘成交 |
| limit_threshold | 0.095 | A 股 ±10% 涨跌停 |
| open_cost | 0.0005 | 买入手续费 0.05% |
| close_cost | 0.0010 | 卖出 0.05%+0.05% 印花税（2023-08-28 降税后） |
| benchmark | "SH000300" | 沪深 300 |

### 3.4 `report.py` — 报告生成

**职责**：给定 `port_df` 和 `pred`，生成月度明细 + 持仓快照 + Markdown 文件

```python
def build_report(
    config: RunConfig,
    port_df: pd.DataFrame,     # daily: index=datetime, cols=[return, bench, account]
    pred: pd.Series,           # (datetime, instrument) → float
    metrics: dict[str, float],
    output_dir: Path,
) -> Path:
    """
    写入 output_dir/report.md，包含：
    - 核心指标汇总表
    - 月度收益明细（策略/基准/超额/MDD/累计净值）
    - 月度持仓快照（模拟 TopkDropoutStrategy，标注新增/移除）
    - 关键日期 Top-15 模型评分

    返回报告文件路径。
    """
```

---

## 4. `scripts/run.py` — 极简入口

```python
#!/usr/bin/env python3
"""AlphaForge quant_research entry point.
Usage:
  python scripts/run.py --config path/to/config.json
"""
import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from app.quant_research import run
from app.quant_research.config import RunConfig

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    cfg = RunConfig.from_json(args.config)
    metrics = run(cfg)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
```

**skill 调用方式**：
```bash
MLFLOW_ALLOW_FILE_STORE=true \
  python scripts/run.py --config runs/current/config.json \
  2>&1 | tee runs/current/stdout.log
```

---

## 5. `runs/` 目录结构（运行产物）

```
runs/
└── {run_id}/
    ├── config.json       # 本次运行的完整参数快照
    ├── stdout.log        # pipeline 完整输出
    ├── report.md         # 月度报告（report.py 生成）
    └── metrics.json      # { annualized_return, sharpe_ratio, ... }
```

`runs/` 目录由 `.gitignore` 忽略（不提交运行产物）。
进化搜索日志由 Claude skill 维护在 `runs/evolution_log.md`（skill 可读写）。

---

## 6. Claude Skill：`.claude/commands/alpha-research.md`

**重写内容，保留以下职责**：

1. **读状态**：读 `runs/evolution_log.md`，提取当前最优配置和已试组合
2. **选下一个实验**：根据搜索空间（topk/n_drop/lr/label_expr/train_start）选一个未试组合
3. **写 config**：生成 `runs/current/config.json`
4. **执行**：`python scripts/run.py --config runs/current/config.json`
5. **评估**：读 `runs/current/metrics.json`，判断 COMMIT / REVERT
6. **更新日志**：追加到 `runs/evolution_log.md`
7. **立刻开始下一轮**（never stop）

**搜索空间维度**（每轮只改一个维度，其余保持默认）：

| 维度 | 参数名 | 默认值 | 候选范围 |
|------|--------|--------|---------|
| 持仓数 | `topk` | 30 | 5, 8, 10, 12, 15, 20, 25, 30 |
| 每轮换出上限 | `n_drop` | 5 | 1, 2, 3, 4, 5, 7, 10 |
| 预测标签天数 | `label_expr` | 2d | `Ref($close,-1)/Ref($close,0)-1`(1d), `Ref($close,-2)/Ref($close,-1)-1`(2d), `Ref($close,-5)/Ref($close,-1)-1`(5d), `Ref($close,-10)/Ref($close,-1)-1`(10d) |
| 训练期起始 | `train_start` | 2018-01-01 | 2016, 2017, 2018, 2019, 2020, 2021 |
| 验证期滑动 | `valid_start`/`valid_end` | 根据 test_start 倒推6个月 | 滑动窗口 ±3 个月 |
| 学习率 | `learning_rate` | 0.05 | 0.01, 0.03, 0.05, 0.07, 0.1 |
| 树的数量 | `n_estimators` | 800 | 200, 500, 800, 1000, 1500 |

---

## 7. API 层变更

### 7.1 删除

`backend/app/api/v1/alpha_research.py` 整个文件（对应 auto_research 接口）

`backend/app/api/v1/router.py` 中移除对 alpha_research router 的注册：
```python
# 删除这一行
router.include_router(alpha_research.router, prefix="/alpha-research", ...)
```

同样删除 `backend/app/api/v1/research.py` 及其 router 注册。

### 7.2 不动

`market`、`portfolios`、`auth`、`trading` 等路由保持原样。  
`backtests`、`alpha_research`、`research`、`strategies` 路由全部删除。

---

## 8. 文档更新

| 文件 | 操作 | 内容 |
|------|------|------|
| `CLAUDE.md` | 更新 | 替换 `scripts/` 说明为 `quant_research/` + `scripts/run.py`；更新 skill 命令 |
| `DESIGN.md` | 重写架构图 | 去掉 alpha_research/research/strategy；加入 quant_research |
| `README.md` | 更新 Getting Started | 改为 `python scripts/run.py` 方式 |
| `docs/specs/quant_research/SPEC-REFACTOR.md` | 本文件 | — |

---

## 9. 依赖关系（重构后）

```
scripts/run.py
    └── app.quant_research.pipeline.run(config)
            ├── app.quant_research.data.fetch_bars()        ← AkShare
            ├── app.quant_research.data.write_qlib_data()   ← Qlib binary
            ├── qlib.contrib.data.handler.Alpha158          ← Qlib 原生
            ├── qlib.contrib.model.gbdt.LGBModel            ← Qlib 原生
            ├── qlib.contrib.strategy.signal_strategy.TopkDropoutStrategy  ← Qlib 原生
            ├── qlib.backtest.backtest                      ← Qlib 原生
            ├── qlib.contrib.evaluate.risk_analysis         ← Qlib 原生
            └── app.quant_research.report.build_report()
```

`quant_research/pipeline.py` 使用 Qlib 原生 `qlib.backtest`，不依赖 `app.backtest`。  
`app.backtest/` 已删除，未来如需 REST API 回测端点，直接复用 `quant_research.pipeline.run()`。

---

## 10. 测试策略

| 测试 | 位置 | 覆盖内容 |
|------|------|---------|
| `test_config.py` | `backend/tests/unit/quant_research/` | RunConfig 序列化/反序列化，参数校验 |
| `test_data.py` | 同上 | fetch_bars 缓存逻辑，write_qlib_data 格式正确性 |
| `test_pipeline.py` | `backend/tests/integration/quant_research/` | 端到端用 5 只股票跑完整 pipeline，断言 metrics 结构 |
| `test_report.py` | `backend/tests/unit/quant_research/` | 月度分解、持仓模拟正确性 |

---

## 11. 实施顺序

1. **删除**：按第 2 节清单逐一删除文件/目录，删后确认 `git status`
2. **创建 `quant_research/`**：按第 3 节实现四个文件
3. **创建 `scripts/run.py`**：按第 4 节
4. **创建 `runs/` 目录**：空目录 + `.gitignore` 规则
5. **重写 skill**：`.claude/commands/alpha-research.md`
6. **更新 API 层**：删除 router 注册
7. **更新文档**：CLAUDE.md / DESIGN.md / README.md
8. **验证**：跑一次 `python scripts/run.py --config <test_config>` 通过
9. **提交**

---

## 12. 前端改写范围（单独 spec 待补充）

本次重构同步废弃 `/backtests` 端点，前端相关页面需配套改写。
详细需求在单独的 `docs/specs/frontend/SPEC-FRONTEND.md` 中定义，此处仅标注边界。

**后端接口变化对前端的影响：**

| 旧端点 | 状态 | 前端处理 |
|--------|------|---------|
| `POST /api/v1/backtests` | 删除 | 移除相关页面/组件 |
| `GET  /api/v1/backtests/{id}` | 删除 | 同上 |
| `GET  /api/v1/alpha-research/...` | 删除 | 移除自动因子研究页面 |
| `GET  /api/v1/research/...` | 删除 | 移除 research 相关页面 |

**前端改写原则（待 SPEC-FRONTEND.md 细化）：**
- 删除所有依赖上述废弃端点的页面和组件
- 研究结果展示改为读取 `runs/*/report.md` 静态文件或新设计的端点
- 其余页面（market、portfolio、trading）保持原样

---

## 附：QuantAlpha 关键参数对照

以下参数来自 QuantAlpha `configs/backtest.yaml`，重构后代码必须与之对齐：

```yaml
dataset:
  label: "Ref($close, -2) / Ref($close, -1) - 1"
  learn_processors:
    - Fillna
    - ProcessInf
    - DropnaLabel
    - CSRankNorm(feature)
    - CSRankNorm(label)
  infer_processors:
    - Fillna
    - ProcessInf
    - CSRankNorm(feature)
    - CSRankNorm(label)

model:
  type: lgb
  params:
    loss: mse
    learning_rate: 0.1
    max_depth: 8
    num_leaves: 210
    colsample_bytree: 0.8879
    subsample: 0.8789
    lambda_l1: 205.6999
    lambda_l2: 580.9768
    num_threads: 20
    seed: 42
    early_stopping_round: 50
    num_boost_round: 500
    min_child_samples: 100

backtest:
  strategy:
    class: TopkDropoutStrategy
    topk: 50
    n_drop: 5
  account: 100000000
  benchmark: "SH000300"
  exchange_kwargs:
    limit_threshold: 0.095
    deal_price: open
    open_cost: 0.0005
    close_cost: 0.0015
    min_cost: 5
```
