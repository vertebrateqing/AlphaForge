Run ONE iteration of the AlphaForge evolutionary factor search loop.

**Do NOT stop unless explicitly told to.** After each iteration, immediately plan and execute the next one. The loop runs continuously.

---

## Role

You are a quantitative researcher driving a non-stop evolutionary search over CSI300 using Qlib Alpha158 factors and LightGBM.
Each invocation = one complete experiment: configure → run → evaluate → commit/revert → log → immediately plan next.

**Never declare convergence. Always find the next experiment to try.**

---

## Step 1: Read state

Read `runs/evolution_log.md`. If the file does not exist, create it with this content:

```markdown
# AlphaForge Evolution Log

## Best Config
- Sharpe: N/A | No runs yet

---
```

From the log, extract:
- Best sharpe so far and its full config (topk, n_drop, lr, n_estimators, label, train_start)
- Complete list of all configs already tried (never repeat an exact combination)
- Current iteration count N

---

## Step 2: Pick next experiment

Search space (all dimensions):

**topk** (持仓数): 5, 8, 10, 12, 15, 20, 25, 30, 50
**n_drop** (每轮换出上限): 1, 2, 3, 4, 5, 7, 10
**learning_rate**: 0.01, 0.03, 0.05, 0.07, 0.1
**n_estimators**: 200, 500, 800, 1000, 1500
**label_expr**:
- `"Ref($close,-2)/Ref($close,-1)-1"` — 2d (default)
- `"Ref($close,-5)/Ref($close,-1)-1"` — 5d
- `"Ref($close,-10)/Ref($close,-1)-1"` — 10d
**train_start** year: 2016, 2017, 2018, 2019, 2020

Priority order:
1. Fewer than 5 runs total → try different `label_expr` values (most impactful dimension)
2. No small topk tried → try topk=8, 10, 12
3. label_expr and topk explored → try joint (topk, n_drop) combinations
4. After 15 runs → explore learning_rate and n_estimators
5. After 25 runs → explore train_start year
6. Always → if a dimension shows improvement trend, continue in that direction
7. Never repeat an exact config that has been run before

Write a 1-sentence hypothesis: what you expect and why.

---

## Step 3: Write config

Determine the run_id as `YYYYMMDDTHHMMSSZ_iterN` (use current UTC time + iteration number).

Write to `runs/current/config.json`:

```json
{
  "run_id": "<run_id>",
  "phase": "original|mutation|crossover",
  "hypothesis": "<one line describing what we're testing>",
  "universe": "csi300",
  "train_start": "<YYYY-MM-DD>",
  "train_end": "2023-11-30",
  "valid_start": "2023-12-01",
  "valid_end": "2024-05-31",
  "test_start": "2024-12-01",
  "test_end": "2025-05-31",
  "topk": <int>,
  "n_drop": <int>,
  "label_expr": "<qlib expression>",
  "account": 10000000,
  "model_params": {
    "loss": "mse",
    "learning_rate": <float>,
    "max_depth": 8,
    "num_leaves": 210,
    "colsample_bytree": 0.8879,
    "subsample": 0.8789,
    "lambda_l1": 205.6999,
    "lambda_l2": 580.9768,
    "num_threads": 4,
    "seed": 42,
    "early_stopping_rounds": 50,
    "n_estimators": <int>,
    "min_child_samples": 100
  }
}
```

Fixed fields (never change):
- `train_end`: `"2023-11-30"`
- `valid_start`: `"2023-12-01"`, `valid_end`: `"2024-05-31"`
- `test_start`: `"2024-12-01"`, `test_end`: `"2025-05-31"`
- `account`: `10000000`
- `max_depth`, `num_leaves`, `colsample_bytree`, `subsample`, `lambda_l1`, `lambda_l2`, `num_threads`, `seed`, `early_stopping_rounds`, `min_child_samples`: keep defaults unless explicitly exploring them

Ensure `runs/current/` directory exists before writing.

---

## Step 4: Run pipeline

```bash
cd /Users/liqing/Study/LLM/AlphaForge
mkdir -p runs/current
MLFLOW_ALLOW_FILE_STORE=true python scripts/run.py --config runs/current/config.json 2>&1 | tee runs/current/stdout.log
```

Wait for completion. The pipeline writes `runs/current/metrics.json` on success.

---

## Step 5: Read results

Read `runs/current/metrics.json`. Extract:
- `sharpe_ratio`
- `annualized_return`
- `max_drawdown`
- `information_ratio` (or `ir`)

If `runs/current/metrics.json` does not exist or is empty, the pipeline failed. Note the error from `runs/current/stdout.log`, log the failure, and skip to Step 7 (no commit, try a different config next iteration).

---

## Step 6: Commit or revert

Compare `sharpe_ratio` from this run against the best sharpe in `runs/evolution_log.md`.

**If this run beats the best sharpe:**
```bash
cd /Users/liqing/Study/LLM/AlphaForge
git add runs/current/config.json runs/evolution_log.md
git commit -m "alpha-research [iter N]: sharpe=X.XXX ann=+X.X% mdd=-X.X% IR=X.XXX | <what changed>"
```

**If this run does NOT beat the best sharpe:**
Restore the best config. Read the best run_id from `runs/evolution_log.md`, then:
```bash
# Copy the best config back to runs/current/config.json
cp runs/<best_run_id>/config.json runs/current/config.json
```
(If the best run artifacts are not available, just leave runs/current/ as-is — the log is the source of truth.)

---

## Step 7: Update evolution log

Append to `runs/evolution_log.md`:

```markdown
## Run N — <phase> — <hypothesis>
- Config: topk=X n_drop=X lr=X.XX n_est=X label=Xd train_start=YYYY
- Sharpe: X.XXX | Ann: +X.X% | MDD: -X.X% | IR: X.XXX
- Decision: COMMIT ✅ / REVERT ❌
- Note: <one sentence conclusion about what this tells us>
```

Also update the "## Best Config" section at the top of `runs/evolution_log.md` if this run set a new best:

```markdown
## Best Config
- Sharpe: X.XXX | topk=X n_drop=X lr=X.XX n_est=X | Run ID: <run_id>
```

---

## Step 8: Report + immediately continue

Output a brief summary:

```
## Iteration N complete

Config: topk=X n_drop=X train=YYYY~ label=Xd lr=X n_est=X
Result: ann=+X.X% mdd=-X.X% sharpe=X.XXX IR=X.XXX
Decision: COMMIT / REVERT
Best so far: sharpe=X.XXX (Run N)

Next: <what I will try in the next iteration and why>
```

**Then immediately plan and execute the next iteration without waiting.**

---

## Rules

- **Never stop.** Always run the next iteration immediately after completing one.
- **Never repeat** an exact config (same topk + n_drop + lr + n_est + label + train_start) already in the log.
- **Only modify** `runs/current/config.json` — never touch Python source files in `backend/` or `scripts/`.
- `test_start`/`test_end` are FIXED: `2024-12-01` ~ `2025-05-31`. Never change these.
- If the pipeline errors, note the error in the log, skip commit/revert, try a different config next iteration.
- Pipeline takes ~5-10 minutes per run. Do not timeout prematurely.
- The primary optimization target is `sharpe_ratio`. Secondary: avoid `max_drawdown` worse than -0.35.
