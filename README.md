# AlphaForge

A股 AI 量化研究平台，基于 [Microsoft Qlib](https://github.com/microsoft/qlib) 构建。

## 架构

```
AkShare 行情数据
    ↓ Parquet 缓存 (scripts/.cache/)
Qlib Alpha158（158 个价量因子）
    ↓ CSRankNorm 截面归一化
Qlib LGBModel（LightGBM，early stopping）
    ↓ TopkDropoutStrategy
qlib_backtest（T+1 开盘成交，A 股交易规则）
    ↓
runs/{run_id}/  →  metrics.json + report.md
```

## 快速开始

```bash
# 安装依赖
pip install pyqlib akshare lightgbm pandas numpy

# 创建配置文件
cp runs/current/config.json.example runs/current/config.json  # 或直接编辑

# 运行单次 pipeline
python scripts/run.py --config runs/current/config.json

# 进化搜索（Claude skill 驱动）
# 在 Claude Code 中执行：
/alpha-research
```

## 目录结构

```
backend/app/quant_research/   核心研究模块
    config.py                 RunConfig 参数定义
    data.py                   AkShare 数据获取 + Qlib binary 写入
    pipeline.py               run(config) → metrics dict
    report.py                 月度报告 + 持仓快照生成

scripts/
    run.py                    极简入口 (--config path/to/config.json)
    .cache/                   Parquet 行情缓存（git ignored）

runs/                         运行产物（git ignored，evolution_log.md 除外）
    evolution_log.md          进化搜索日志（Claude skill 维护）
    {run_id}/
        config.json           本次参数快照
        metrics.json          { annualized_return, sharpe_ratio, ... }
        report.md             月度收益 + 持仓变化报告
        stdout.log            完整 pipeline 输出

docs/specs/quant_research/    重构规格文档
```

## RunConfig 核心参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `topk` | 50 | 持仓股票数 |
| `n_drop` | 5 | 每期最多换出数 |
| `label_expr` | `Ref($close,-2)/Ref($close,-1)-1` | 预测标签（Qlib DSL） |
| `train_start` | `2018-01-01` | 训练期起始 |
| `test_start` | `2024-12-01` | 测试期起始 |
| `account` | 10,000,000 | 初始资金（元） |

完整参数见 `backend/app/quant_research/config.py`。

## 技术栈

| 层 | 技术 |
|----|------|
| 因子 | Qlib Alpha158（158 个价量因子） |
| 模型 | Qlib LGBModel（LightGBM） |
| 选股 | Qlib TopkDropoutStrategy |
| 回测 | qlib_backtest（SimulatorExecutor，T+1） |
| 数据 | AkShare（免费，带 Parquet 缓存） |
| 后端 | FastAPI + Celery + SQLAlchemy |
| 前端 | Vue 3 + TypeScript + ECharts（重构中） |

## 注意事项

- **幸存者偏差**：股票池使用今日 CSI300 成分，历史回测不含已退市标的，历史指标偏乐观。
- **印花税**：使用 2023-08-28 降税后税率（0.05%），`close_cost=0.0010`。
- **数据来源**：行情数据来自 AkShare，首次运行时实时拉取并缓存至 `scripts/.cache/`。
