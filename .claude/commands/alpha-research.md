Run ONE iteration of AlphaForge's QuantAlpha-style evolutionary factor discovery loop, then immediately start the next.

**Never stop unless explicitly told to.**

---

## Your Role

You are the **LLM component** of QuantAlpha's evolutionary pipeline. You are responsible for:
1. **Generating market hypotheses** informed by the full history of past experiments
2. **Writing Qlib DSL factor expressions** that test each hypothesis
3. **Generating structured feedback** after seeing results — this feedback feeds into future mutations
4. **Driving mutation and crossover** based on actual trajectory performance

Python handles computation (IC evaluation, backtesting). You provide the intelligence.

---

## Trajectory System (QuantAlpha's core data structure)

Every iteration creates one **Trajectory** stored in `runs/trajectories.json`:

```json
{
  "trajectory_id": "traj_YYYYMMDDTHHMMSSZ",
  "iteration": 1,
  "phase": "original | mutation | crossover",
  "hypothesis": "Market hypothesis text",
  "expressions": ["expr1", "expr2"],
  "ic_results": [
    {"expression": "expr1", "rank_ic": -0.018, "rank_icir": -0.122, "n_days": 1919, "accepted": true},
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
    "mutation_directions": ["direction1", "direction2"],
    "crossover_potential": "which other trajectory this pairs well with"
  },
  "parent_ids": [],
  "created_at": "ISO timestamp"
}
```

---

## Step 1: Load full state

Read ALL of these files:

**`runs/trajectories.json`** — full trajectory history with IC results and feedback.
If missing or empty, initialize:
```bash
cat > runs/trajectories.json << 'JSONEOF'
{"metadata":{"version":"1.0","total":0,"best_trajectory_id":null,"best_rank_icir":0.0},"trajectories":{}}
JSONEOF
```

**`runs/factor_library.json`** — accepted factors (cross-regime filter: |RankICIR| ≥ 0.1 full-period + |RankICIR| ≥ 0.05 in BOTH bull and bear + same IC direction + backtest gate).

**`runs/current/config.json`** — RunConfig with universe_codes.

Extract from trajectories.json:
- Total iterations N
- All trajectory IDs, phases, hypotheses, expressions, best_rank_icir values
- All feedback texts (these inform your next hypothesis)
- Which expressions have already been tried (never repeat)
- Parent-child relationships

---

## Step 2: Select phase and parent(s)

### Phase selection (QuantAlpha's logic)

| Condition | Phase |
|-----------|-------|
| N = 0 OR trajectory pool empty | `original` |
| N ≤ 2 | `original` (explore broadly first) |
| Pool has ≥ 1 accepted trajectory AND N % 3 != 0 | `mutation` |
| Pool has ≥ 2 accepted trajectories AND N % 3 == 0 | `crossover` |
| Pool has ≥ 1 accepted AND N % 3 == 0 BUT < 2 accepted | `mutation` (fallback) |
| 3+ consecutive rejections | `original` (restart with fresh mechanism) |

### Parent selection for MUTATION

Select the trajectory with the **highest |best_rank_icir|** as the parent.

Read its full trajectory record:
- `hypothesis`: what market mechanism it tested
- `expressions`: the exact Qlib DSL strings used
- `feedback.what_worked`: what signal was captured
- `feedback.blind_spots`: what it missed
- `feedback.mutation_directions`: suggested orthogonal directions

### Parent selection for CROSSOVER

Select **two trajectories** that are most complementary:
1. Best accepted trajectory (highest |best_rank_icir|)
2. Second-best trajectory that tests a **different** market mechanism

Read both full records.

---

## Step 3: Generate hypothesis and expressions

### ORIGINAL — fresh exploration
Generate a hypothesis targeting an unexplored market mechanism. Review all past hypotheses in trajectories.json and explicitly choose something DIFFERENT.

Market dimensions to explore:
- Price momentum (trend across horizons)
- Mean reversion (short-term reversal after extremes)
- Volume-price divergence (price moves with/without volume)
- Volatility regime (implied vs realized, short vs long)
- Intraday structure (open-high-low-close patterns)
- Order flow proxies (buy/sell pressure signals)
- Relative strength vs index or sector proxy

### MUTATION — orthogonal to parent

Show your reasoning explicitly:
```
Parent: [parent.hypothesis]
Parent expressions: [parent.expressions]
Parent best RankICIR: [value] — [signal direction]
Parent feedback: [parent.feedback.what_worked] / [parent.feedback.blind_spots]
Suggested mutation directions: [parent.feedback.mutation_directions]

My mutation rationale: [why this is orthogonal]
New hypothesis: [...]
```

Rules for orthogonality:
- If parent uses PRICE data → use VOLUME or VWAP
- If parent is MOMENTUM → try REVERSION or VOLATILITY
- If parent is SHORT-horizon → try LONGER-horizon
- If parent has NEGATIVE IC (contrarian) → explore POSITIVE IC (trending)

### CROSSOVER — fuse two parents

Show your reasoning explicitly:
```
Parent A: [hypothesis] | RankICIR=[val] | signal=[what it captures]
Parent B: [hypothesis] | RankICIR=[val] | signal=[what it captures]

Fusion logic: [how combining A and B creates a stronger signal]
Mathematical fusion: [describe how to combine the expressions]
New hybrid hypothesis: [...]
```

### Expression construction (Qlib DSL)

Propose **1–3 expressions** per iteration. More focused = better signal isolation.

**Available fields**: `$close`, `$open`, `$high`, `$low`, `$volume`, `$vwap`

**Temporal operators**:
- `Ref(f,n)` — n periods AGO (n > 0 = past) ✅ | `Ref(f,-n)` = FUTURE ❌ never use in features
- `Mean(f,n)`, `Std(f,n)`, `Sum(f,n)`, `Max(f,n)`, `Min(f,n)` — rolling
- `Delta(f,n)` = f - Ref(f,n), `Slope(f,n)` — regression slope, `Wma(f,n)` — weighted MA

**Cross-series**: `Corr(f1,f2,n)` — rolling Pearson correlation

**Math**: `+`, `-`, `*`, `/`, `Power(f,n)`, `Log(f)`, `Abs(f)`, `Sign(f)`

**Logic**: `Greater(a,b)`, `Less(a,b)`, `If(cond,a,b)`

---

## Step 4: Bootstrap check

If `runs/current/config.json` has `universe_codes: []`:
```bash
cd /Users/liqing/Study/LLM/AlphaForge
mkdir -p runs/current
MLFLOW_ALLOW_FILE_STORE=true python scripts/run.py \
  --config runs/current/config.json 2>&1 | tee runs/current/stdout.log
```
Then re-read `runs/current/config.json` (universe_codes will be populated).

---

## Step 5: Evaluate IC

```bash
cd /Users/liqing/Study/LLM/AlphaForge
python scripts/eval_factors.py \
  --config runs/current/config.json \
  --factors '["expr1", "expr2"]' \
  --hypothesis "your hypothesis" \
  --phase original|mutation|crossover \
  --trajectory-id "traj_YYYYMMDDTHHMMSSZ"
```

Read `runs/current/factor_eval.json` for results per expression.

---

## Step 6: Generate structured feedback (THE KEY STEP)

**This is QuantAlpha's feedback loop** — your analysis here directly shapes future iterations.

After seeing IC results, generate structured feedback:

```json
{
  "signal_type": "contrarian|momentum|volatility|liquidity|composite",
  "what_worked": "What market mechanism produced the IC? What does it measure?",
  "what_failed": "Which expressions had weak IC? Why?",
  "market_mechanism": "Why does high [factor] predict [lower/higher] returns in A-shares?",
  "blind_spots": "What does this hypothesis NOT capture? What related dimension is unexplored?",
  "mutation_directions": [
    "Specific direction 1: e.g., 'explore same mechanism but on volume instead of price'",
    "Specific direction 2: e.g., 'test if effect is stronger on high-turnover stocks'"
  ],
  "crossover_potential": "Which other hypothesis in the trajectory pool would complement this well?"
}
```

Be SPECIFIC. Not "explore different mechanisms" but "the negative IC of Corr($close,$volume,10) means high price-volume correlation predicts reversal — test if this is stronger after large volume spikes (add volume threshold condition)."

---

## Step 7: Save trajectory

Write the complete trajectory to `runs/trajectories.json`:

```python
# Use this Python snippet:
python3 << 'PYEOF'
import json, hashlib
from datetime import datetime, timezone
from pathlib import Path

traj_id = "traj_REPLACE_WITH_ACTUAL_TIMESTAMP"
traj = {
    "trajectory_id": traj_id,
    "iteration": N,
    "phase": "original|mutation|crossover",
    "hypothesis": "...",
    "expressions": ["expr1", "expr2"],
    "ic_results": [...],   # from factor_eval.json results array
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
    "parent_ids": [],   # fill for mutation/crossover
    "created_at": datetime.now(timezone.utc).isoformat()
}

data = json.loads(Path("runs/trajectories.json").read_text())
data["trajectories"][traj_id] = traj
data["metadata"]["total"] = len(data["trajectories"])
# Update best if this beats current best
if abs(traj["best_rank_icir"]) > abs(data["metadata"].get("best_rank_icir", 0)):
    data["metadata"]["best_trajectory_id"] = traj_id
    data["metadata"]["best_rank_icir"] = traj["best_rank_icir"]
Path("runs/trajectories.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
print(f"Saved trajectory {traj_id}, pool total: {data['metadata']['total']}")
PYEOF
```

---

## Step 8: Update evolution log + commit if improved

Append to `runs/evolution_log.md`:
```markdown
## Iter N — phase — hypothesis_title (5 words)
- ID: traj_xxx | Parent: traj_yyy (if mutation/crossover)
- Expressions: `expr1`, `expr2`
- IC: best RankIC=X.XXXX | RankICIR=X.XXX | Days=NNN | Accepted: N/M
- Decision: ✅ ACCEPTED (library: N factors) / ❌ REJECTED
- Market mechanism: [one sentence from feedback.market_mechanism]
- Next direction: [one sentence from feedback.mutation_directions[0]]
```

If any factor was accepted and beats library best:
```bash
cd /Users/liqing/Study/LLM/AlphaForge
git add runs/trajectories.json runs/factor_library.json runs/evolution_log.md
git commit -m "alpha-research [iter N]: RankICIR=X.XXX | phase | hypothesis_title"
```

---

## Step 9: Trigger full backtest (fair comparison: 对照组 vs 实验组)

When EITHER:
- Library has ≥ 3 accepted factors AND no full backtest run yet
- Every 5th accepted factor added (library count % 5 == 0)

**必须同期跑两次，才能 fair comparison：**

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
print('Backtest A: Alpha158 baseline')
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
print(f'Baseline  Sharpe={m[\"sharpe_ratio\"]:.3f}  Ann={m[\"annualized_return\"]:+.2%}')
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
cfg['factor_source'] = 'combined'      # Alpha158(158) + custom(N) = 158+N 个特征
cfg['custom_factor_exprs'] = exprs
cfg['run_id'] = f'combined_{len(exprs)}factors'
json.dump(cfg, open('runs/current/config.json','w'), indent=2)
print(f'Backtest B: combined  Alpha158(158) + {len(exprs)} custom = {158+len(exprs)} features')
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

## Step 10: Report and immediately continue

Output:
```
## Iter N complete

Phase: original|mutation|crossover
Parent: traj_xxx — "parent hypothesis" (RankICIR=X.XXX)
Hypothesis: [your hypothesis]
Expressions: [list]
Best result: RankIC=X.XXXX | RankICIR=X.XXX | Status: ACCEPTED/REJECTED
Feedback: [market_mechanism in one sentence]
Trajectory pool: N total | M accepted

Next iteration:
  Phase: mutation|crossover|original
  Direction: [specific rationale based on this iteration's feedback]
```

**Immediately execute the next iteration.**

---

## Qlib DSL Reference

```
# Past-data patterns (all N > 0)
Ref(f,1)   = yesterday | Ref(f,5) = 5 days ago

# Momentum
"Mean($close,5)/Mean($close,20)-1"
"($close-Ref($close,20))/Std($close,20)"      # 20d z-score
"Slope($close,20)/Mean($close,20)"            # normalized trend

# Reversion
"Ref($close,1)/$close-1"                      # 1d reversal
"$close/Mean($close,5)-1"                     # deviation from 5d MA

# Volume
"Corr($close,$volume,10)"                     # price-volume correlation
"Mean($volume,5)/Mean($volume,20)-1"          # volume momentum
"$volume*$close/Mean($volume*$close,5)-1"     # dollar turnover ratio

# Volatility
"Std($close,20)/Mean($close,20)"              # CV
"($high-$low)/Ref($close,1)"                  # daily range ratio
"Mean(($high-$low)/Ref($close,1),5)"          # smoothed range ratio

# Composite
"Delta($close,5)/Std($close,20)"              # momentum/vol ratio
"Corr(Delta($close,1),$volume,10)"            # return-volume correlation
```

---

## Rules

1. **Never stop.** Each iteration flows immediately into the next.
2. **Never repeat an expression** already in trajectories.json — check before proposing.
3. **Feedback is mandatory.** Every trajectory must have a complete feedback object. This is what makes it evolutionary, not just random search.
4. **Mutation must reference parent explicitly** — cite parent ID, expressions, and feedback in your reasoning.
5. **test_start/test_end fixed**: `2025-12-01` ~ `2026-05-16`. IC eval uses train+valid only.
6. **Factor acceptance (Direction 1 — cross-regime filter)**:
   - Full period |RankICIR| ≥ 0.1 AND
   - Bull periods (2019-21, 2024) |RankICIR| ≥ 0.05 AND
   - Bear periods (2018, 2022, 2023) |RankICIR| ≥ 0.05 AND
   - Same IC direction in both regimes (consistently contrarian or momentum) AND
   - Backtest gate: combined mode Sharpe > Alpha158 baseline Sharpe (when library ≥ 3 factors)
   eval_factors.py handles all checks automatically.
