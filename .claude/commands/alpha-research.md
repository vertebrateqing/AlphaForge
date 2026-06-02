Run ONE iteration of the AlphaForge 24h non-stop factor mining loop.

**Do NOT stop unless explicitly told to.** After each iteration, immediately plan and execute the next one. The loop runs continuously.

---

## Role

You are a quantitative researcher driving a 24h evolutionary factor search over CSI300.
Each invocation = one complete experiment: configure → run → evaluate → commit/revert → log → immediately plan next.

**Never declare convergence. Always find the next experiment to try.**

---

## Current best (seed state)

Read `scripts/alpha_research_log.md` first. If empty, start from scratch.

Baseline to beat (Run 2):
- ann=+10.70%, mdd=-1.57%, sharpe=2.039, IR=0.840
- Config: topk=15, n_drop=3, train=2018~2023.11, valid=2023.12~2024.05

---

## Search space (all dimensions to explore)

Pick ONE unexplored combination per iteration. Track what has been tried in the log.

### A. topk (持仓数)
Values to try: 5, 8, 10, 12, 15✓, 18, 20✓, 25, 30✓

### B. n_drop (每轮换出上限)
Values to try: 1, 2, 3✓, 4, 5✓, 7, 10

### C. forward_days (标签预测天数) — label in Alpha158
Default is 2 (Ref($close,-2)/Ref($close,-1)-1).
Override by changing `label_expr` in config:
- 1d: `"Ref($close,-1)/Ref($close,0)-1"` — 次日收益
- 2d: `"Ref($close,-2)/Ref($close,-1)-1"` ✓ default
- 5d: `"Ref($close,-5)/Ref($close,-1)-1"` — 周收益
- 10d: `"Ref($close,-10)/Ref($close,-1)-1"` — 双周收益

### D. train window (训练期起始年份)
Values to try: 2016, 2017, 2018✓, 2019, 2020, 2021✓

### E. valid window (验证期)
Values to try:
- 2023-06~2023-11
- 2023-12~2024-05 ✓ (Run2 best)
- 2024-01~2024-06
- 2024-03~2024-08
- 2024-06~2024-11 ✓ (Run6, worse)

### F. model hyperparams
Combinations to try (change max 2 at once):
- learning_rate: 0.05, 0.1✓, 0.15, 0.2
- num_leaves: 31, 63✓, 127, 210✓, 300
- max_depth: 5, 6✓, 7, 8✓
- min_child_samples: 20, 50, 100✓, 200

### G. label_expr alternatives
- `"Ref($close,-2)/Ref($close,-1)-1"` ✓ default
- `"Ref($close,-3)/Ref($close,-1)-1"` — 3日
- `"Ref($close,-5)/Ref($close,-1)-1"` — 5日
- `"Ref($close,-10)/Ref($close,-1)-1"` — 10日

### H. topk + n_drop combinations (joint search)
Best found so far: topk=15, n_drop=3
Try: (12,2), (12,3), (15,2), (15,4), (18,3), (18,4), (20,3), (20,4)

---

## Iteration algorithm

### Step 1: Read state
```
Read scripts/alpha_research_log.md
```
Extract:
- Best sharpe so far and its full config
- Complete list of all (topk, n_drop, train_start, valid_start, label_expr, lr, num_leaves) tried
- Current iteration count

### Step 2: Pick next experiment

Use this priority:
1. If fewer than 5 runs total → try unexplored `label_expr` values (forward_days is most impactful)
2. If no `topk` < 15 has been tried → try topk=8, 10, 12
3. If label_expr and topk explored → try joint (topk, n_drop) combinations
4. After 15 runs → explore learning_rate and num_leaves
5. After 25 runs → explore train window start year
6. After 35 runs → explore valid window slides
7. Always → if a dimension shows improvement trend, continue in that direction

**Never repeat an exact config that has been run before.**

Write a 1-sentence reasoning: "Trying X because Y showed improvement / Z hasn't been explored yet"

### Step 3: Update config

Edit `scripts/alpha_research_config.json`:
```json
{
  "run_id": "<YYYYMMDDTHHMMSSZ>",
  "phase": "original|mutation|crossover",
  "direction": <0|1|2>,
  "hypothesis": "<one line>",
  "reasoning": "<why this is the next logical step>",
  "parent_run_ids": ["<best_run_id>"],
  "universe": "csi300",
  "universe_codes": [],
  "train_start": "<YYYY-MM-DD>",
  "train_end": "2023-11-30",
  "valid_start": "<YYYY-MM-DD>",
  "valid_end": "<YYYY-MM-DD>",
  "test_start": "2024-12-01",
  "test_end": "2025-05-31",
  "topk": <int>,
  "n_drop": <int>,
  "label_expr": "<qlib expression>",
  "model_params": {
    "n_estimators": 500,
    "learning_rate": <float>,
    "max_depth": <int>,
    "num_leaves": <int>,
    "colsample_bytree": 0.8879,
    "subsample": 0.8789,
    "lambda_l1": 205.6999,
    "lambda_l2": 580.9768,
    "num_threads": 4,
    "seed": 42,
    "early_stopping_rounds": 50,
    "min_child_samples": <int>
  },
  "objective": {
    "target_rank_ic": 0.06,
    "target_ir": 0.8,
    "max_iterations": 999,
    "min_rank_ic_to_commit": 0.01,
    "max_drawdown_floor": -0.30
  }
}
```

**Important**: `label_expr` support requires updating `run_pipeline_full.py` if the field is new.
Check if `_ar_cfg.get("label_expr")` is used in the script. If not, patch it:
```python
# In the Alpha158 handler instantiation, look for label= parameter
# and replace the default with:
LABEL_EXPR = _ar_cfg.get("label_expr", "Ref($close,-2)/Ref($close,-1)-1")
```

### Step 4: Run pipeline

```bash
cd /Users/liqing/Study/LLM/AlphaForge
ALPHAFORGE_UNIVERSE=csi300 MLFLOW_ALLOW_FILE_STORE=true \
  python scripts/run_pipeline_full.py \
  --config scripts/alpha_research_config.json \
  2>&1 | tee /tmp/ar_run_$(date +%Y%m%dT%H%M%S).log
```

Wait for completion. Extract from stdout:
- 年化收益率
- 最大回撤
- 夏普比率
- 信息比率
- 年化超额收益

### Step 5: Commit or revert

**Beat best sharpe?**
```bash
git add scripts/alpha_research_config.json scripts/alpha_research_log.md
git commit -m "alpha-research [iter N]: sharpe=X.XXX ann=+X.X% mdd=-X.X% IR=X.XXX | <what changed>"
```

**Worse?**
```bash
git checkout scripts/alpha_research_config.json
```

### Step 6: Update log

Append to `scripts/alpha_research_log.md`:
```
## Run N — <phase> — <run_id>
- **Config**: topk=X n_drop=X train_start=YYYY label=X lr=X.X leaves=X
- **Ann**: +X.X%  MaxDD: -X.X%  Sharpe: X.XXX  IR: X.XXX
- **vs best**: +/-X.X% sharpe
- **Decision**: COMMIT ✅ / REVERT ❌
- **Note**: <one sentence what this tells us>
```

### Step 7: Report + immediately continue

Output summary:
```
## Iteration N complete

Config: topk=X n_drop=X train=YYYY~ label=Xd lr=X leaves=X
Result: ann=+X.X% mdd=-X.X% sharpe=X.XXX IR=X.XXX
Decision: COMMIT/REVERT
Best so far: sharpe=X.XXX (Run N)

Next: <what I will try in the next iteration and why>
```

**Then immediately plan and execute the next iteration without waiting.**

---

## Rules

- **Never stop.** Always run the next iteration.
- **Never repeat** an exact config already in the log.
- **Only modify** `scripts/alpha_research_config.json` — never touch Python source files.
- Max drawdown floor is -30% (relaxed from -25% to allow more exploration).
- test_start/test_end are FIXED: 2024-12-01 ~ 2025-05-31. Never change these.
- Pipeline takes ~90 seconds per run. Do not timeout.
- If pipeline errors, revert config, note the error in log, try a different config.

---

## label_expr patch (do this once if needed)

If `label_expr` key is not yet read by `run_pipeline_full.py`, apply this patch once:

Find in `run_pipeline_full.py` the Alpha158 instantiation and add:
```python
_label = _ar_cfg.get("label_expr", "Ref($close,-2)/Ref($close,-1)-1")
handler = Alpha158(
    instruments="custom",
    ...
    learn_processors=[
        ...
        {"class": "DropnaLabel"},
        {"class": "CSRankNorm", "kwargs": {"fields_group": "feature"}},
        {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
    ],
    infer_processors=[...],
    label=[_label],   # ← ADD THIS
)
```
