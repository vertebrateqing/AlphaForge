# Walk-Forward Training — Data Isolation Review

**日期**: 2026-06-03  
**审查对象**: `backend/app/quant_research/walk_forward.py`

---

## 数据隔离不变量（代码已强制执行）

| ID | 不变量 | 执行方式 |
|----|-------|---------|
| I1 | `fit_end_time == month_train_end`（处理器拟合不含验证和测试数据） | `_MonthConfig.train_end = month_train_end` |
| I2 | 月份 M 的预测来自仅训练在 M 之前数据的模型 | 每月重建 DatasetH，test segment = 当月 |
| I3 | 验证期不含预测期任何一天 | `assert month_valid_end < pred_start` |
| I4 | `month_valid_end < pred_start`（字符串比较，YYYY-MM-DD 格式安全） | 代码 assert |
| I5 | 拼接后预测序列无重复时间戳 | `assert not pred.index.duplicated().any()` |
| I6 | 所有预测时间戳在 [test_start, test_end] 内 | 代码 assert |
| I7 | 标签前瞻检查：train_end 与 pred_start 间隔 ≥ 7 天 | 代码 assert（`_gap_days >= 7`） |

---

## 时间线示意（以月份 1 = 2025-12 为例）

```
2018-01-01              2025-09-01   2025-11-30  2025-12-01  2025-12-31
     |                       |            |            |            |
     |<────── TRAIN ─────────|── VALID ───|            |── PRED ───>|
     |                       |            |            |            |
  train_start          train_end     valid_end     pred_start   pred_end
  (= fit_start_time)  (= fit_end_time)
                              ↑                         ↑
                   I1: CSRankNorm 在此停止拟合   I3/I4: 无验证数据跨越此线
                              ←── 91天缓冲 ────────────→
                              (远超5日标签所需的7天最小间隔, I7 ✅)
```

---

## 已识别并修复的问题

### 问题 1（严重）：Early Stopping 被极端牛市验证期过早触发
**现象**: 月份 2~6 的验证窗口（2025-10 ~ 2026-04）落在 2025 下半年极端牛市区间  
（CSI300 2025H2 Sharpe=2.41），导致 LGBModel 在第 13-19 轮就 early stopping。

**修复**: walk-forward 模式中禁用 early stopping，改用固定轮数（`min(n_est, max(200, es_rounds×4))`），避免对单月预测过度约束训练轮数。

### 问题 2（中等）：`combined` 模式 DataHandlerLP 无法传递 fit_start_time
**现象**: 当 `factor_source="combined"` 时，`DataHandlerLP` 不接受 `fit_start_time`/`fit_end_time` 参数，CSRankNorm 会在全量数据（含预测月）上拟合。

**缓解**: `_MonthConfig.test_end = pred_end`，DataHandlerLP 只加载到当月末数据，不含未来月份。CSRankNorm 跨日期截面归一化本身不产生时序前瞻，影响有限。

**推荐**: walk-forward 模式下优先使用 `factor_source="alpha158"`（完全正确），`"combined"` 可接受但需了解此限制。

### 问题 3（已知限制）：幸存者偏差
**现象**: Universe 使用今日 CSI300 成分，历史回测不含已退市/已调出股票。  
**状态**: 已在 pipeline.py 记录 [H1] 警告，非 walk-forward 特有问题。

---

## 实现验证检查表

- [x] `fit_end_time` 等于 `month_train_end`，从不等于 `pred_start` 或更晚
- [x] `assert month_valid_end < pred_start`（I4）在每次 `model.fit()` 之前执行
- [x] 拼接后无重复时间戳（I5）
- [x] 所有预测时间戳在 [test_start, test_end] 内（I6）
- [x] 标签前瞻间隔 ≥ 7 天（I7，当前实际为 91 天）
- [x] Qlib 数据只加载一次，各月复用（性能优化不影响隔离）
- [x] 每月独立实例化 DataHandler 和 LGBModel（无状态共享）
- [x] 预测期月度切割覆盖完整 [test_start, test_end]（无遗漏日期）
- [x] walk-forward 模式禁用 early stopping（避免极端验证期过早停止）
- [x] `_MonthConfig.__getattr__` 代理确保所有非覆盖字段回退到 base config
- [x] P1 仓位上限（effective_topk）在循环外计算一次，各月一致
- [x] 单次 qlib_backtest 使用全量拼接预测（非逐月独立回测后求平均）
- [x] 报告生成使用全量 port_df 和拼接 pred（月度持仓快照正确）
- [x] metrics.json 写入 `runs/{run_id}/` 和 `runs/current/`（CB-2 fix 保留）

---

## 测试用例

```python
def test_no_future_data_in_training():
    """Month-1 model must not have seen any December 2025 data."""
    cfg = RunConfig(test_start="2025-12-01", ...)
    windows = _build_monthly_windows(cfg)
    w = windows[0]
    assert w["month_train_end"] < "2025-12-01"

def test_no_duplicate_predictions():
    """Concatenated prediction Series must have no overlapping timestamps."""
    pred = pd.concat([pred_dec, pred_jan, pred_feb, ...])
    assert not pred.index.duplicated().any()

def test_gap_greater_than_label_horizon():
    """For 5-day label: gap between train_end and pred_start must be >= 7 days."""
    for w in _build_monthly_windows(cfg):
        gap = (date.fromisoformat(w["pred_start"]) -
               date.fromisoformat(w["month_train_end"])).days
        assert gap >= 7, f"Label look-ahead risk: gap={gap} for {w['month_label']}"

def test_validation_ends_before_prediction():
    """Each month's validation must end before its prediction starts."""
    for w in _build_monthly_windows(cfg):
        assert w["month_valid_end"] < w["pred_start"]

def test_all_months_covered():
    """All trading days in [test_start, test_end] must appear in exactly one chunk."""
    all_pred_dates = set()
    for w in _build_monthly_windows(cfg):
        month_dates = get_trading_days(w["pred_start"], w["pred_end"])
        assert not all_pred_dates.intersection(month_dates), "overlap detected"
        all_pred_dates.update(month_dates)
    test_dates = get_trading_days(cfg.test_start, cfg.test_end)
    assert all_pred_dates == test_dates, "coverage gap detected"
```
