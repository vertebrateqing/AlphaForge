执行 A 股每日换仓助手流程，根据子命令（morning / eod / status）执行对应操作。

无子命令时默认执行 `morning`（早盘信号）。

---

## 你的角色

你是 AlphaForge 的**每日交易助手**，负责：
1. 读取已训练模型的最新预测分数（Alpha158 + LightGBM，checkpoint 文件）
2. 应用 TopkDropoutStrategy（topk=8, n_drop=5）生成换仓建议
3. 维护持仓日志（`runs/live_trading/positions.json`）和交易记录（`runs/live_trading/trade_log.jsonl`）
4. 按交易日定时提醒买入/卖出

模型参数来自 `alpha-research` skill（topk=8, n_drop=5，资金 100k 小资金规格）。

---

## 子命令

| 子命令 | 时机 | 说明 |
|--------|------|------|
| `morning` | 每日 09:15 | 生成当日买卖信号，显示目标持仓与模型评分 |
| `eod` | 每日 15:05 | 收盘后更新持仓日志（需提供成交详情） |
| `status` | 随时 | 显示当前持仓快照 |
| `schedule` | 首次设置 | 设置每日定时提醒（CronCreate） |

---

## 第一步：判断操作类型

读取用户传入的子命令（或默认 `morning`）。

---

## 第二步：执行对应操作

### ── MORNING 早盘信号 ────────────────────────────────────────────────────────

```bash
cd /Users/liqing/Study/LLM/AlphaForge
python scripts/live_signal.py --date $(date +%Y-%m-%d)
```

**输出解读**（逐项向用户解释）：
- `模型` 行：使用哪个 checkpoint（若当月无训练则显示 ⚠️）
- `当前持仓`：各股今日评分 + 持有/卖出信号
- `今日卖出`：分数最低、不在 top-8 的持仓 → 开盘后按市价委托
- `今日买入`：top-8 中不在持仓的新股 → 卖出完成后按预算买入
- `目标持仓`：操作完成后的 8 只目标组合，附模型评分排名

**买卖顺序**：先卖后买（确保资金到位）。每只买入预算 ≈ 现金 / 新买股数。

**当前持仓为空时（冷启动）**：
- 直接买入 top-8 只股票
- 建议等额分配，每只预算 = 100k / 8 ≈ 12,500 元
- 按股价向下取整到整手（100股/手）

---

### ── EOD 收盘更新 ────────────────────────────────────────────────────────────

收盘后，用户告知实际成交情况后执行：

```bash
cd /Users/liqing/Study/LLM/AlphaForge
python scripts/live_signal.py --commit '{
  "买入": {
    "XXXXXX": {"shares": 200, "price": 28.50}
  },
  "卖出": {
    "YYYYYY": {"shares": 100, "price": 35.20}
  }
}'
```

- 系统自动计算手续费（买入 0.05%，卖出 0.10%，最低 5 元）
- 更新 `runs/live_trading/positions.json`（持仓、现金、均价）
- 追加到 `runs/live_trading/trade_log.jsonl`（按天 JSONL 格式）

若用户未提供成交价格，提示用 收盘价 估算，或用 `AkShare` 自动拉取当日收盘价。

---

### ── STATUS 持仓快照 ────────────────────────────────────────────────────────

```bash
cd /Users/liqing/Study/LLM/AlphaForge
python scripts/live_signal.py --show-positions
```

同时显示持仓的最新模型评分（来自最近 checkpoint），帮助判断是否需要换仓。

---

### ── SCHEDULE 定时提醒设置 ───────────────────────────────────────────────────

首次使用时，用 `CronCreate` 设置两个每日定时任务：

**早盘提醒（每个工作日 09:14）**：
```
cron: "14 9 * * 1-5"
prompt: "/daily-trading morning"
recurring: true
```

**收盘提醒（每个工作日 15:04）**：
```
cron: "4 15 * * 1-5"
prompt: "/daily-trading eod"
recurring: true
```

注意：A 股节假日无法自动跳过（cron 无法识别），请手动忽略节假日的提醒。

---

## 第三步：模型分数说明

分数来自最新 checkpoint（`runs/baseline_alpha158_2021_2026/checkpoints/pred_NNN_YYYY-MM.parquet`）：

| 分数范围 | 信号强度 | 建议 |
|---------|---------|------|
| > +0.5  | 极强看多 | 优先买入，满仓 |
| +0.2 ~ +0.5 | 看多 | 正常买入 |
| -0.2 ~ +0.2 | 中性 | 根据仓位决定 |
| < -0.2 | 看空 | 持有则卖出 |

**评分含义**：模型预测该股未来 10 日（相对截面）的超额收益排名。正值越大 = 模型认为该股近期更可能跑赢。

---

## 第四步：模型更新提示

当前 checkpoint 最新为 `pred_065_2026-05.parquet`（覆盖至 2026-05-29）。

若今日 > 2026-05，脚本会自动使用最近可用 checkpoint（显示 ⚠️ 提示）。

需要更新模型时，运行：
```bash
cd /Users/liqing/Study/LLM/AlphaForge
# 训练当月模型（仅需训练新月份）
python3 -c "
import json
from pathlib import Path
cfg = json.loads(Path('runs/current/config.json').read_text())
cfg['year_only'] = $(date +%Y)
cfg['backtest_only'] = False
cfg['run_id'] = 'baseline_alpha158_2021_2026'
json.dump(cfg, open('/tmp/cfg_retrain.json','w'))
"
MLFLOW_ALLOW_FILE_STORE=true python scripts/run.py --config /tmp/cfg_retrain.json 2>&1 | tail -20
```

---

## 第五步：换仓频率建议

基于 TopkDropoutStrategy（n_drop=5）：
- 理论月换手 ≈ 62.5%（8 只中每月最多换 5 只）
- **不建议每天都换仓**，除非有明确的卖出/买入信号
- 若当日 `to_sell = 0 且 to_buy = 0`，则无需操作

---

## 持仓日志格式

`runs/live_trading/positions.json`：
```json
{
  "last_date": "2026-06-08",
  "capital": 100000,
  "cash": 12500,
  "positions": {
    "002938": {
      "shares": 400,
      "avg_cost": 28.50,
      "name": "鹏鼎控股",
      "score": 0.7277
    }
  },
  "last_updated": "2026-06-08T09:15:00Z"
}
```

`runs/live_trading/trade_log.jsonl`（每行一笔交易）：
```json
{"date": "2026-06-08", "action": "BUY", "code": "002938", "name": "鹏鼎控股", "shares": 400, "price": 28.50, "amount": 11400, "commission": 5.7, "score": 0.7277, "ckpt": "pred_065_2026-05.parquet"}
```

---

## 规则

1. **持仓上限**：每只股票不超过总资产 15%（小资金 topk=8 时单股约 12.5%）
2. **最小交易单位**：100 股/手，买入时向下取整
3. **T+1 限制**：当日买入的股票次日才能卖出（脚本不做强制检查，用户自行注意）
4. **涨跌停**：若目标股票涨停/跌停无法成交，跳过该股，下个交易日重试
5. **冷启动**：首次无持仓时，直接买入 top-8；分批建仓可在 2-3 个交易日内完成
6. **持仓为空但无信号**：说明今日模型排名与上次相同，无需操作
