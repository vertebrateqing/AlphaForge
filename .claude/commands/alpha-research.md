运行一次 AlphaForge QuantAlpha 风格的进化式因子挖掘循环，完成后立即开始下一次。

**除非明确被告知停止，否则永不停止。**

---

## 你的角色

你是 QuantAlpha 进化流水线的 **LLM 组件**，负责：
1. 基于历史实验完整记录，**生成市场假设**
2. **编写 Qlib DSL 因子表达式**来验证每个假设
3. 看到结果后**生成结构化反馈**——反馈驱动后续变异
4. 基于实际轨迹表现，**推动变异和交叉**

Python 负责计算（IC 评估、回测），你负责智能决策。

---

## 轨迹系统（核心数据结构）

每次迭代创建一条**轨迹**，存储在 `runs/trajectories.json`：

```json
{
  "trajectory_id": "traj_YYYYMMDDTHHMMSSZ",
  "iteration": 1,
  "phase": "original | mutation | crossover",
  "hypothesis": "市场假设描述",
  "expressions": ["expr1", "expr2"],
  "ic_results": [
    {"expression": "expr1", "rank_ic": -0.018, "rank_icir": -0.122, "n_days": 1919, "accepted": true,
     "backtest": {"base_sharpe": 1.226, "comb_sharpe": 1.280, "base_ann": 0.168, "comb_ann": 0.181, "base_mdd": -0.049, "comb_mdd": -0.047}},
    {"expression": "expr2", "rank_ic": -0.005, "rank_icir": -0.030, "n_days": 1919, "accepted": false}
  ],
  "best_rank_icir": -0.122,
  "accepted_count": 1,
  "feedback": {
    "signal_type": "contrarian | momentum | volatility | ...",
    "what_worked": "...",
    "what_failed": "...",
    "market_mechanism": "...",
    "blind_spots": "...",
    "mutation_directions": ["方向1", "方向2"],
    "crossover_potential": "哪条轨迹与本轨迹互补性最强"
  },
  "parent_ids": [],
  "created_at": "ISO 时间戳"
}
```

---

## 第零步：选择股票池（必须等待用户回答后才能继续）

**在执行任何操作前，先向用户询问以下问题，等待回答后再继续。**

---

请选择本次因子挖掘使用的**股票池**：

| 选项 | 股票池 | 说明 |
|------|--------|------|
| **1** | 沪深300 (CSI300) | 300只蓝筹，流动性最强；**已有2021-2026历史断点，无需重新训练** |
| **2** | 上交所主板A股 | 约700-900只主板股（过滤后）；覆盖更广，可能发现更多超额；**需从头下载数据+训练** |

> 注：上交所主板A股 = 代码以6开头的股票，排除科创板（688）；应用 ST过滤 + 上市满1年 + 日均成交额≥1亿元 过滤。

---

**根据用户的选择，执行以下操作：**

### 用户选择 1（CSI300）

不修改 `runs/current/config.json`，直接进入第一步。

### 用户选择 2（上交所主板A股）

修改 `runs/current/config.json`，同时提示用户此选项需重新训练：

```python
python3 -c "
import json
from pathlib import Path

cfg = json.loads(Path('runs/current/config.json').read_text())

# 切换股票池
cfg['universe'] = 'shanghai_main'
cfg['universe_codes'] = []          # 清空缓存，触发重新从 AkShare 获取

# 上交所主板 A 股专用风险过滤参数（比 CSI300 更严格）
cfg['new_listing_days']              = 252      # 上市满1个交易年
cfg['min_avg_volume_m']              = 100.0    # 日均成交额≥1亿元
cfg['filter_st']                     = True
cfg['filter_new_listing']            = True
cfg['min_market_cap_b']              = 20.0     # 流通市值≥20亿元
cfg['exclude_negative_net_assets']   = True     # 剔除年报净资产为负的股票

# 基准指数：上交所主板用上证综指（SH000001）更合理
cfg['benchmark']         = 'SH000001'

# 清空断点（新股票池需重新训练）
cfg['run_id'] = 'alpha_shanghai_main'
cfg['backtest_only'] = False
cfg['year_only'] = 0

json.dump(cfg, open('runs/current/config.json', 'w'), indent=2, ensure_ascii=False)
print('✅ 已切换至上交所主板A股')
print('   universe=shanghai_main  new_listing_days=252  min_avg_volume_m=100')
print('⚠️  注意：需要重新下载约700-900只股票历史数据并从头训练模型（耗时较长）')
"
```

切换后，第一次运行会自动从 AkShare 下载全部股票历史数据，时间约 10-30 分钟。

---

## 第一步：加载完整状态

读取以下**所有**文件：

**`runs/trajectories.json`** — 含 IC 结果和反馈的完整轨迹历史。
若文件不存在或为空，则初始化：
```bash
cat > runs/trajectories.json << 'JSONEOF'
{"metadata":{"version":"1.0","total":0,"best_trajectory_id":null,"best_rank_icir":0.0},"trajectories":{}}
JSONEOF
```

**`runs/factor_library.json`** — 已接受因子（全期 |RankICIR| ≥ 0.1 + 回测门槛 ΔSharpe > 0）。

**`runs/current/config.json`** — 含 universe_codes 的 RunConfig。

从 trajectories.json 中提取：
- 迭代总次数 N
- 所有轨迹 ID、阶段、假设、表达式、best_rank_icir 值
- 所有反馈文本（指导下一个假设）
- 已尝试过的表达式（不得重复）
- 父子关系

---

## 第二步：选择阶段和父轨迹

### 阶段选择逻辑

| 条件 | 阶段 |
|------|------|
| N = 0 或轨迹池为空 | `original` |
| N ≤ 2 | `original`（先广泛探索） |
| 已有 ≥ 1 条接受轨迹 且 N % 3 != 0 | `mutation` |
| 已有 ≥ 2 条接受轨迹 且 N % 3 == 0 | `crossover` |
| 已有 ≥ 1 条接受 且 N % 3 == 0 但接受数 < 2 | `mutation`（回退） |
| 连续 3 次以上被拒绝 | `original`（用新机制重启） |

### 变异（MUTATION）的父轨迹选择

选择 **|best_rank_icir| 最高**的轨迹作为父轨迹，读取：
- `hypothesis`：测试的市场机制
- `expressions`：使用的 Qlib DSL 表达式
- `feedback.what_worked`：捕获了什么信号
- `feedback.blind_spots`：遗漏了什么
- `feedback.mutation_directions`：建议的正交方向

### 交叉（CROSSOVER）的父轨迹选择

选择**最互补的两条轨迹**：
1. 最佳已接受轨迹（|best_rank_icir| 最高）
2. 测试**不同**市场机制的次优轨迹

读取两者的完整记录。

---

## 第三步：生成假设和表达式

### ORIGINAL — 新方向探索
生成一个针对**未探索市场机制**的假设。回顾 trajectories.json 中所有历史假设，明确选择**不同的方向**。

可探索的市场维度：
- 价格动量（跨时间窗口的趋势）
- 均值回归（极端后的短期反转）
- 量价背离（有量/无量的价格运动）
- 波动率机制（隐含 vs 实现，短期 vs 长期）
- 日内结构（开高低收形态）
- 订单流代理（买卖压力信号）
- 相对强弱（vs 指数或板块代理）

### MUTATION — 与父轨迹正交

明确展示推理过程：
```
父轨迹: [parent.hypothesis]
父轨迹表达式: [parent.expressions]
父轨迹最优 RankICIR: [值] — [信号方向]
父轨迹反馈: [parent.feedback.what_worked] / [parent.feedback.blind_spots]
建议变异方向: [parent.feedback.mutation_directions]

我的变异理由: [为什么是正交的]
新假设: [...]
```

正交规则：
- 父轨迹用**价格**数据 → 改用**成交量**或 **VWAP**
- 父轨迹是**动量** → 尝试**反转**或**波动率**
- 父轨迹是**短窗口** → 尝试**更长窗口**
- 父轨迹 IC 为**负**（反向） → 探索 IC 为**正**（趋势跟踪）

### CROSSOVER — 融合两条父轨迹

明确展示推理过程：
```
父轨迹 A: [假设] | RankICIR=[值] | 信号=[捕获了什么]
父轨迹 B: [假设] | RankICIR=[值] | 信号=[捕获了什么]

融合逻辑: [A 和 B 如何组合成更强信号]
数学融合: [如何在表达式层面组合]
新混合假设: [...]
```

### 表达式构造（Qlib DSL）

每次迭代提出 **1~3 个表达式**，越聚焦，信号越纯净。

**可用字段**：`$close`, `$open`, `$high`, `$low`, `$volume`, `$vwap`

**时间算子**：
- `Ref(f,n)` — n 期**之前**（n > 0 = 过去）✅ | `Ref(f,-n)` = 未来 ❌ 特征中禁止使用
- `Mean(f,n)`, `Std(f,n)`, `Sum(f,n)`, `Max(f,n)`, `Min(f,n)` — 滚动统计
- `Delta(f,n)` = f - Ref(f,n)，`Slope(f,n)` — 回归斜率，`Wma(f,n)` — 加权均线

**截面算子**：`Corr(f1,f2,n)` — 滚动 Pearson 相关系数

**数学运算**：`+`, `-`, `*`, `/`, `Power(f,n)`, `Log(f)`, `Abs(f)`, `Sign(f)`

**逻辑运算**：`Greater(a,b)`, `Less(a,b)`, `If(cond,a,b)`

---

## 当前模型基准参数（股票池 × 资金规格 双维度选择）

**开始任何实验前，先读取 `runs/current/config.json` 中的 `universe` 和 `account` 字段，
根据股票池和资金规模选择对应参数集。两套参数独立维护，互不覆盖。**

| `universe` | 说明 | 训练集规模 | 收敛轮数 |
|------------|------|-----------|---------|
| `csi300` | 沪深300，300只 | ~356K 行/月 | ~4,200 轮 |
| `shanghai_main` | 上交所主板，~1190只 | ~1,330K 行/月 | ~10,000 轮（实测）|

---

## ── CSI300 参数集 ────────────────────────────────────────────────────────────

### 大资金（≥ 500万，默认 1000万）

网格搜索（2026-01~05，35种组合）发现 **topk=8, n_drop=5** 显著优于原始 topk=20, n_drop=10。

| 维度 | 值 | 说明 |
|------|-----|------|
| `topk` | **8** | 高集中度，信号最纯净的前8只 |
| `n_drop` | **5** | 月换手 62.5%，快速追上信号漂移 |
| `account` | 10,000,000 | — |
| `label_expr` | **`Ref($close,-10)/Ref($close,-1)-1`** | 10日收益 |
| `wf_validation_months` | 1 | 月度滚动重训 |
| `wf_rolling_years` | 5 | 5年滚动窗口 |

**绩效（2026-01 ~ 2026-05，CSI300，10M）**：
年化 +77.77% | Sharpe 3.853 | MDD -7.06% | 累计 +33.00%

对比旧参数（topk=20, n_drop=10）：年化 +35.70% | Sharpe 1.995 → **ΔSharpe +1.858**

### 小资金（< 500万，如 10万）

A股最小下单单位为 100股/手，小资金下每只股票仅能分配 `account / topk` 元。
topk 过大会导致单股仓位不足一手，大量资金无法部署（实测 10万+topk=20 账户终值仅约 100,202 元，几乎无收益）。

网格搜索最优（100k，2026-01~05）：

| 目标 | topk | n_drop | 年化 | Sharpe | 终值 |
|------|------|--------|------|--------|------|
| 最高Sharpe | **8** | **5** | +48.05% | **2.868** | 119,212元 |
| 最高收益 | **5** | **3** | **+50.46%** | 2.627 | **120,105元** |

**推荐：topk=8, n_drop=5**（Sharpe更稳，回撤更低 MDD=-6.73%）

| 维度 | 值 | 说明 |
|------|-----|------|
| `topk` | **8** | 每股 10k/8=12,500元，可覆盖 125元股价 |
| `n_drop` | **5** | 月换手 62.5% |
| `account` | 100,000 | 示例 |
| `label_expr` | **`Ref($close,-10)/Ref($close,-1)-1`** | 同大资金 |
| `wf_validation_months` | 1 | 同大资金 |
| `wf_rolling_years` | 5 | 同大资金 |

**小资金 topk 速查表**（确保每只股票至少可买 1 手）：

| 资金规模 | 建议 topk | 单股仓位 | 最高可买单价 |
|---------|---------|---------|------------|
| 10万 | **5 ~ 8** | 1.25~2万 | 125~200元/股 |
| 50万 | **8 ~ 12** | 4~6万 | 400~600元/股 |
| 200万 | **10 ~ 15** | 13~20万 | 千元级股票可覆盖 |
| 500万+ | **8** | 62.5万 | 全 CSI300 可覆盖 |

### LightGBM 超参数（CSI300，两种资金规格相同）

| 参数 | 值 |
|------|-----|
| `objective` | `mse` |
| `learning_rate` | 0.05 |
| `max_depth` | 7 |
| `num_leaves` | 80 |
| `lambda_l1` | 120.0 |
| `lambda_l2` | 320.0 |
| `colsample_bytree` | 0.85 |
| `subsample` | 0.85 |
| `min_child_samples` | 60 |

**训练停止条件（CSI300）**：
- `conv_window = 50`，`conv_min_delta = 0.001`，`max_estimators = 10000`

---

## ── 上交所主板A股参数集 ──────────────────────────────────────────────────────

> 上交所主板训练集约为 CSI300 的 **3.7倍**（1.33M vs 356K 行/月），需要更多训练轮数才能收敛。
> 其余策略参数（topk、n_drop、label 等）与 CSI300 相同，LightGBM 超参仅 `max_estimators` 不同。

### 风险过滤参数（上交所主板专用）

| 参数 | 值 | 说明 |
|------|-----|------|
| `universe` | `shanghai_main` | 代码以6开头，排除科创板688 |
| `benchmark` | `SH000001` | 上证综指（更合适的基准） |
| `new_listing_days` | `252` | 上市满1年（vs CSI300的60天） |
| `min_avg_volume_m` | `100.0` | 日均成交额≥1亿元（vs CSI300的50M） |
| `min_market_cap_b` | `20.0` | 流通市值≥20亿元（CSI300无此过滤） |
| `exclude_negative_net_assets` | `True` | 剔除年报净资产为负（CSI300无此过滤） |

过滤后股票数量：**~1100~1200只**（从1700只原始列表过滤）

### 策略参数（与 CSI300 相同，10M大资金）

| 维度 | 值 | 说明 |
|------|-----|------|
| `topk` | **8** | 与 CSI300 相同 |
| `n_drop` | **5** | 与 CSI300 相同 |
| `account` | 10,000,000 | — |
| `label_expr` | `Ref($close,-10)/Ref($close,-1)-1` | 10日收益 |
| `wf_validation_months` | 1 | — |
| `wf_rolling_years` | 5 | — |

### LightGBM 超参数（上交所主板）

| 参数 | CSI300 | **上交所主板** | 说明 |
|------|--------|------------|------|
| `objective` | `mse` | `mse` | 同 |
| `learning_rate` | 0.05 | **0.05** | 同（待调优） |
| `max_depth` | 7 | **7** | 同 |
| `num_leaves` | 80 | **80** | 同 |
| `lambda_l1` | 120.0 | **120.0** | 同（待调优） |
| `lambda_l2` | 320.0 | **320.0** | 同（待调优） |
| `colsample_bytree` | 0.85 | **0.85** | 同 |
| `subsample` | 0.85 | **0.85** | 同 |
| `min_child_samples` | 60 | **60** | 同（待调优） |

**训练停止条件（上交所主板）**：
- `conv_window = 50`，`conv_min_delta = 0.001`，`max_estimators = 30000`
- ⚠️ 关键差异：CSI300 约 4,200 轮收敛，上交所主板约 **10,000 轮**收敛（实测：月1=10,077轮）
- 注：Δ50 在 0.001~0.0015 区间震荡约 4,000 轮后才最终收敛，曲线尾部平坦

**绩效（2026-01~05，上证综指基准，10M）**：
年化 +46.09% | Sharpe 1.949 | MDD -10.98% | IR 2.135 | 超额 +38.41%

对比 CSI300（同期同参数）：年化 +77.77% | Sharpe 3.853 → CSI300信号更集中，上交所主板因股票池广（1191只）信号更分散


---

## 第四步：Bootstrap 检查

若 `runs/current/config.json` 中 `universe_codes: []`：
```bash
cd /Users/liqing/Study/LLM/AlphaForge
mkdir -p runs/current
MLFLOW_ALLOW_FILE_STORE=true python scripts/run.py \
  --config runs/current/config.json 2>&1 | tee runs/current/stdout.log
```
然后重新读取 `runs/current/config.json`（universe_codes 会被填充）。

---

## 第五步：评估 IC

```bash
cd /Users/liqing/Study/LLM/AlphaForge
python scripts/eval_factors.py \
  --config runs/current/config.json \
  --factors '["expr1", "expr2"]' \
  --hypothesis "你的假设" \
  --phase original|mutation|crossover \
  --trajectory-id "traj_YYYYMMDDTHHMMSSZ"
```

读取 `runs/current/factor_eval.json` 获取每个表达式的结果。

---

## 第六步：生成结构化反馈（关键步骤）

**这是 QuantAlpha 的反馈循环**——你在这里的分析直接影响后续迭代。

看到 IC 结果后，生成结构化反馈：

```json
{
  "signal_type": "contrarian|momentum|volatility|liquidity|composite",
  "what_worked": "什么市场机制产生了 IC？它衡量什么？",
  "what_failed": "哪些表达式 IC 弱？为什么？",
  "market_mechanism": "为什么高[因子]在A股预测[更低/更高]收益？",
  "blind_spots": "这个假设没有捕获什么？哪个相关维度尚未探索？",
  "mutation_directions": [
    "具体方向1：例如'在成交量上探索相同机制而非价格'",
    "具体方向2：例如'测试该效应在高换手股中是否更强'"
  ],
  "crossover_potential": "轨迹池中哪条轨迹与本轨迹互补性最强？"
}
```

要**具体**。不要说"探索不同机制"，而要说"Corr($close,$volume,10) 的负 IC 意味着量价高相关预测反转——测试在大量能放量后该效应是否更强（加入成交量阈值条件）"。

---

## 第七步：保存轨迹

将完整轨迹写入 `runs/trajectories.json`：

```python
python3 << 'PYEOF'
import json, hashlib
from datetime import datetime, timezone
from pathlib import Path

traj_id = "traj_替换为实际时间戳"
traj = {
    "trajectory_id": traj_id,
    "iteration": N,
    "phase": "original|mutation|crossover",
    "hypothesis": "...",
    "expressions": ["expr1", "expr2"],
    "ic_results": [...],   # 来自 factor_eval.json 的 results 数组
    "best_rank_icir": X.XXX,
    "accepted_count": N,
    "feedback": {
        "signal_type": "...",
        "what_worked": "...",
        "what_failed": "...",
        "market_mechanism": "...",
        "blind_spots": "...",
        "mutation_directions": ["...", "..."],
        "crossover_potential": "..."
    },
    "parent_ids": [],   # mutation/crossover 时填写
    "created_at": datetime.now(timezone.utc).isoformat()
}

data = json.loads(Path("runs/trajectories.json").read_text())
data["trajectories"][traj_id] = traj
data["metadata"]["total"] = len(data["trajectories"])
if abs(traj["best_rank_icir"]) > abs(data["metadata"].get("best_rank_icir", 0)):
    data["metadata"]["best_trajectory_id"] = traj_id
    data["metadata"]["best_rank_icir"] = traj["best_rank_icir"]
Path("runs/trajectories.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
print(f"已保存轨迹 {traj_id}，轨迹池总计：{data['metadata']['total']}")
PYEOF
```

---

## 第八步：更新进化日志 + 有改善则提交

追加到 `runs/evolution_log.md`：
```markdown
## Iter N — phase — 假设标题（5个词）
- ID: traj_xxx | 父轨迹: traj_yyy（mutation/crossover 时填写）
- 表达式: `expr1`, `expr2`
- IC: best RankIC=X.XXXX | RankICIR=X.XXX | Days=NNN | 接受: N/M
- 回测: Sharpe=X.XXX  Ann=X.XX%  MDD=X.XX%  ΔSharpe=X.XXX（仅IC通过时记录）
- 决策: ✅ 接受（库: N 个因子）/ ❌ 拒绝
- 市场机制: [来自 feedback.market_mechanism 的一句话]
- 下一方向: [来自 feedback.mutation_directions[0] 的一句话]
```

若有因子被接受且超越库最优：
```bash
cd /Users/liqing/Study/LLM/AlphaForge
git add runs/trajectories.json runs/factor_library.json runs/evolution_log.md
git commit -m "alpha-research [iter N]: RankICIR=X.XXX | phase | 假设标题"
```

---

## 第九步：触发完整回测（公平对比：对照组 vs 实验组）

**注意：批量回测门槛由 eval_factors.py 自动执行（IC通过的因子暂存库，积累≥5个后并行对比 combined vs baseline，不通过的用贪心后向消除逐个淘汰）。

第九步是**全量因子的整体对比**，满足以下**任一**条件时额外触发：
- 库中已有 ≥ 5 个接受因子 且 尚未做过全量对比
- 每新增第 5 个接受因子时（库中因子数 % 5 == 0）

**必须同期跑两次，才能公平对比：**

```bash
cd /Users/liqing/Study/LLM/AlphaForge

# ── 对照组 A：Alpha158 基线（同一测试期）───────────────────────────────────
python3 -c "
import json
cfg = json.load(open('runs/current/config.json'))
cfg['factor_source'] = 'alpha158'
cfg['custom_factor_exprs'] = []
cfg['run_id'] = 'baseline_alpha158'
json.dump(cfg, open('runs/current/config.json','w'), indent=2)
print('回测 A: Alpha158 基线')
"
MLFLOW_ALLOW_FILE_STORE=true python scripts/run.py \
  --config runs/current/config.json 2>&1 | tee runs/current/stdout_baseline.log
# 保存基线指标
python3 -c "
import json, shutil
from pathlib import Path
m = json.load(open('runs/current/metrics.json'))
Path('runs/baseline_alpha158').mkdir(exist_ok=True)
json.dump(m, open('runs/baseline_alpha158/metrics.json','w'), indent=2)
print(f'基线  Sharpe={m[\"sharpe_ratio\"]:.3f}  Ann={m[\"annualized_return\"]:+.2%}')
"

# ── 实验组 B：combined = Alpha158(158) + 发现因子(N) ───────────────────────
# combined 模式将 Alpha158 的 158 个特征 + 发现的因子合并成一个特征集
# 统一送入 LGBModel 训练，利用更丰富的特征集提升预测能力
python3 -c "
import json, sys
sys.path.insert(0, 'backend')
from app.quant_research.factor_library import FactorLibrary
lib = FactorLibrary()
exprs = lib.export_expressions(n=20)
cfg = json.load(open('runs/current/config.json'))
cfg['factor_source'] = 'combined'
cfg['custom_factor_exprs'] = exprs
cfg['run_id'] = f'combined_{len(exprs)}factors'
json.dump(cfg, open('runs/current/config.json','w'), indent=2)
print(f'回测 B: combined  Alpha158(158) + {len(exprs)} 自定义 = {158+len(exprs)} 个特征')
"
MLFLOW_ALLOW_FILE_STORE=true python scripts/run.py \
  --config runs/current/config.json 2>&1 | tee runs/current/stdout.log

# ── 对比结果 ─────────────────────────────────────────────────────────────
python3 -c "
import json
baseline = json.load(open('runs/baseline_alpha158/metrics.json'))
combined = json.load(open('runs/current/metrics.json'))
delta_sharpe = combined['sharpe_ratio'] - baseline['sharpe_ratio']
delta_ann    = combined['annualized_return'] - baseline['annualized_return']
print()
print('╔══════════════════════════════════════════════════╗')
print('║           回测对比（同一测试期）                  ║')
print('╠══════════════════════════════════════════════════╣')
print(f'║ Alpha158 基线    Sharpe={baseline[\"sharpe_ratio\"]:+.3f}  Ann={baseline[\"annualized_return\"]:+.2%}  ║')
print(f'║ Combined 实验    Sharpe={combined[\"sharpe_ratio\"]:+.3f}  Ann={combined[\"annualized_return\"]:+.2%}  ║')
print(f'║ 改善 ΔSharpe={delta_sharpe:+.3f}  ΔAnn={delta_ann:+.2%}                 ║')
print(f'║ 结论: {\"✅ 发现因子有增量价值\" if delta_sharpe > 0 else \"❌ 因子无增量价值\"}                              ║')
print('╚══════════════════════════════════════════════════╝')
"
```

**重置 config** 回 alpha158 继续探索：
```bash
python3 -c "
import json
cfg = json.load(open('runs/current/config.json'))
cfg['factor_source'] = 'alpha158'
cfg['custom_factor_exprs'] = []
json.dump(cfg, open('runs/current/config.json','w'), indent=2)
"
```

---

## 第十步：汇报并立即继续

输出：
```
## Iter N 完成

阶段: original|mutation|crossover
父轨迹: traj_xxx — "父轨迹假设" (RankICIR=X.XXX)
假设: [你的假设]
表达式: [列表]
最优结果: RankIC=X.XXXX | RankICIR=X.XXX | 状态: 接受/拒绝
反馈: [来自 market_mechanism 的一句话]
轨迹池: N 条 | M 条已接受

下一次迭代:
  阶段: mutation|crossover|original
  方向: [基于本次反馈的具体理由]
```

**立即执行下一次迭代。**

---

## Qlib DSL 参考

```
# 历史数据模式（N > 0）
Ref(f,1)   = 昨天 | Ref(f,5) = 5 天前

# 动量
"Mean($close,5)/Mean($close,20)-1"
"($close-Ref($close,20))/Std($close,20)"      # 20日 z-score
"Slope($close,20)/Mean($close,20)"            # 归一化趋势

# 反转
"Ref($close,1)/$close-1"                      # 1日反转
"$close/Mean($close,5)-1"                     # 偏离5日均线

# 成交量
"Corr($close,$volume,10)"                     # 量价相关系数
"Mean($volume,5)/Mean($volume,20)-1"          # 量能动量
"$volume*$close/Mean($volume*$close,5)-1"     # 成交额比率

# 波动率
"Std($close,20)/Mean($close,20)"              # 变异系数
"($high-$low)/Ref($close,1)"                  # 日内振幅比率
"Mean(($high-$low)/Ref($close,1),5)"          # 平滑振幅比率

# 复合
"Delta($close,5)/Std($close,20)"              # 动量/波动率比
"Corr(Delta($close,1),$volume,10)"            # 收益量能相关
```

---

## 规则

1. **永不停止。** 每次迭代完成后立即开始下一次。
2. **不重复表达式**——提出前检查 trajectories.json 中是否已存在。
3. **反馈必须完整。** 每条轨迹必须有完整的 feedback 对象，这是进化搜索而非随机搜索的关键。
4. **变异必须明确引用父轨迹**——引用父轨迹 ID、表达式和反馈。
5. **test_start/test_end 固定**：`2026-01-01` ~ `2026-05-31`。IC 评估仅使用 train+valid 期。
6. **因子接受标准（全部必须通过，不得放宽）**：

   **IC 门槛（eval_factors.py 自动检查）**：
   - 全期 |RankICIR| ≥ 0.1

   **五层筛选（LLM 接受前必须手动核验）**：
   - Layer1：近12月 ICIR ≥ 0.3 且 无连续3月 IC 正负切换 且 非脉冲因子
   - Layer2：三段时序 PSI < 0.2（时序稳定，无分布漂移）
   - Layer3：与已入库所有因子的 Spearman 相关性 < 0.8（无冗余）
   - Layer4：表达式合理性——滚动窗口 ≥ 5 天；嵌套深度 ≤ 4 层；非 Alpha158 已覆盖信号的简单重命名
   - Layer5：无数据源稳定性风险（非临时政策驱动、非频繁口径变动因子）

   **回测门槛（eval_factors.py 自动批量执行，积累≥5个候选后验证）**：
   - combined（Alpha158 + 所有候选因子）Sharpe > Alpha158 基线 Sharpe
   - 不通过则该因子从库中删除，不计入接受数

7. **因子入库时必须标注的元信息**：
   ```json
   {
     "layer_passed": [1, 2, 3, 4, 5],
     "psi_max": 0.12,
     "max_corr_with_library": 0.45
   }
   ```

   每次接受新因子后汇报当前库中因子总数。
