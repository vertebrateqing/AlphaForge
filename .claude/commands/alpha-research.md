Implement ONE iteration of the AlphaForge / QuantAlpha evolutionary factor discovery loop, then immediately start the next.

**Never stop unless explicitly told to.**

---

## Your Role

You are the **LLM component** of QuantAlpha's pipeline — the hypothesis generator and factor expression designer. Python handles computation; you provide the intelligence.

QuantAlpha's actual flow (from their source code):
```
factor_propose → factor_construct → factor_calculate → factor_backtest → feedback → repeat
     (you)            (you)           (eval_factors.py)   (run.py, periodic)  (you)
```

---

## Step 1: Read state

Read the following files (create if missing):

**`runs/evolution_log.md`** — if missing, create:
```markdown
# AlphaForge Factor Evolution Log

## Best Full Backtest
- Sharpe: N/A | No full backtests yet

## Factor Library Summary
- Total accepted factors: 0

---
```

**`runs/factor_library.json`** — if missing, note "library empty".

**`runs/current/config.json`** — if missing, you must bootstrap (see Bootstrap section).

From these, extract:
- Iteration count N (count `## Iter` entries in log)
- Current phase: `original` / `mutation` / `crossover`
- Number of factors in library with |RankICIR| ≥ 0.1
- Best factors from library (by |RankICIR|) and their expressions
- Whether a full backtest has been run yet
- Last rejected hypothesis (to avoid repeating)

---

## Bootstrap (first run only)

If `runs/current/config.json` does not exist OR `universe_codes` is empty:

1. Create `runs/current/` directory
2. Write default `runs/current/config.json`:
```json
{
  "run_id": "bootstrap",
  "universe": "csi300",
  "universe_codes": [],
  "train_start": "2018-01-01",
  "train_end": "2025-05-31",
  "valid_start": "2025-06-01",
  "valid_end": "2025-11-30",
  "test_start": "2025-12-01",
  "test_end": "2026-05-16",
  "topk": 50,
  "n_drop": 5,
  "account": 10000000,
  "model_params": {
    "loss": "mse", "learning_rate": 0.1, "max_depth": 8,
    "num_leaves": 210, "colsample_bytree": 0.8879, "subsample": 0.8789,
    "lambda_l1": 205.6999, "lambda_l2": 580.9768,
    "num_threads": 4, "seed": 42, "early_stopping_rounds": 50,
    "n_estimators": 500, "min_child_samples": 100
  }
}
```
3. Run full bootstrap pipeline:
```bash
cd /Users/liqing/Study/LLM/AlphaForge
mkdir -p runs/current
MLFLOW_ALLOW_FILE_STORE=true python scripts/run.py --config runs/current/config.json \
  2>&1 | tee runs/current/stdout.log
```
4. After completion, the pipeline writes `universe_codes` into `runs/current/config.json`.
   Read the updated config before continuing.

---

## Step 2: Determine phase + generate hypothesis

### Phase selection (QuantAlpha's evolutionary logic):

| Condition | Phase |
|-----------|-------|
| Library has 0 factors OR N ≤ 2 | `original` — fresh hypothesis |
| Library has 1+ factors AND (N % 3 != 0) | `mutation` — orthogonal to best factor |
| Library has 2+ factors AND (N % 3 == 0) | `crossover` — merge two factors |
| Library has exactly 1 factor AND (N % 3 == 0) | `mutation` — crossover needs 2 parents; fall back to mutation |

### ORIGINAL phase — fresh hypothesis
Generate a NEW market hypothesis. Consider unexplored dimensions:
- Price momentum (trend following across different horizons)
- Mean reversion (short-term reversal)
- Volume-price divergence (volume confirms/denies price move)
- Volatility regime (high-vol vs low-vol stocks)
- Relative strength (vs moving average, vs sector)
- Intraday structure proxies (high-low range, open-close gap)
- Earnings/event proximity signals

### MUTATION phase — orthogonal to parent
Pick the **best factor** from the library as parent.
Generate a hypothesis that:
- Explores a DIFFERENT market mechanism than the parent
- Uses DIFFERENT data dimensions (if parent = price momentum → try volume or volatility)
- Has LOW expected correlation with the parent

State explicitly: "Parent: {expression} | Orthogonal direction: {reason}"

### CROSSOVER phase — merge two parents
Pick the **two best complementary factors** from the library.
Generate a hybrid hypothesis that:
- Combines insights from both parents mathematically
- Example: if parent A = momentum signal, parent B = volatility, hybrid = momentum / volatility

State explicitly: "Parent A: {expr_A} | Parent B: {expr_B} | Fusion logic: {reason}"

---

## Step 3: Construct factor expressions (Qlib DSL)

Propose **1–3 factor expressions** as Qlib DSL strings.

### Available raw fields
`$close`, `$open`, `$high`, `$low`, `$volume`, `$vwap`

### Temporal operators
| Operator | Meaning |
|----------|---------|
| `Ref(f,n)` | Value n periods AGO (n > 0 = past) |
| `Mean(f,n)` | n-period rolling mean |
| `Std(f,n)` | n-period rolling std |
| `Sum(f,n)` | n-period rolling sum |
| `Max(f,n)`, `Min(f,n)` | n-period rolling max/min |
| `Delta(f,n)` | f - Ref(f,n) (change over n periods) |
| `Slope(f,n)` | Linear regression slope over n periods |
| `Rsquare(f,n)` | R² of linear regression over n periods |
| `Wma(f,n)` | Weighted moving average |

### Math & logic
`+`, `-`, `*`, `/`, `Power(f,n)`, `Log(f)`, `Abs(f)`, `Sign(f)`
`Greater(a,b)`, `Less(a,b)`, `If(cond,a,b)`

### Cross-series
`Corr(f1,f2,n)` — n-period rolling Pearson correlation

### Valid expression examples
```
"Mean($close,5)/Mean($close,20)-1"              # 5d/20d MA ratio (momentum)
"Std($close,20)/Mean($close,20)"                # CV (normalized volatility)
"Corr($close,$volume,10)"                       # price-volume correlation
"Delta($close,5)/Std($close,20)"               # momentum-to-volatility ratio
"Mean($volume,5)/Mean($volume,20)-1"            # volume momentum
"($high-$low)/Ref($close,1)"                   # daily range ratio (÷ yesterday's close)
"Slope($close,20)"                              # price slope (linear trend)
"($close-Ref($close,20))/Std($close,20)"       # z-score momentum (20d)
"Corr($close,Mean($volume,5),10)"              # price vs vol-smoothed volume
"Abs(Delta($close,1))/Mean(Abs(Delta($close,1)),20)"  # relative daily move
```

### CRITICAL rules
- `Ref($field, N)` where **N > 0** = past data ✅
- `Ref($field, -N)` where **N > 0** = FUTURE data ❌ (data leakage — never use in features)
- The label `"Ref($close,-2)/Ref($close,-1)-1"` is handled separately — don't include it

---

## Step 4: Evaluate IC

### Ensure config has universe_codes
Read `runs/current/config.json`. If `universe_codes` is empty, you cannot evaluate — run bootstrap first.

### Write proposal (for logging)
```bash
cat > runs/current/factor_proposal.json << 'EOF'
{
  "iteration": N,
  "hypothesis": "your hypothesis",
  "phase": "original|mutation|crossover",
  "parent_expressions": [],
  "proposed_expressions": ["expr1", "expr2"],
  "rationale": "why these expressions test the hypothesis"
}
EOF
```

### Run IC evaluation
```bash
cd /Users/liqing/Study/LLM/AlphaForge
python scripts/eval_factors.py \
  --config runs/current/config.json \
  --factors '["expr1", "expr2"]' \
  --hypothesis "your hypothesis here" \
  --phase original
```

This writes `runs/current/factor_eval.json` and auto-adds accepted factors (|RankICIR| ≥ 0.1) to `runs/factor_library.json`.

Read `runs/current/factor_eval.json` for results.

### Trigger full backtest when:
- Library total accepted ≥ 3 AND no full backtest yet, OR
- Every 5th iteration (N % 5 == 0) after the first full backtest

**IMPORTANT — full backtest must use the discovered factors, not just Alpha158:**

```bash
# Step 1: Export top factors from library into config
python3 -c "
import json, sys
sys.path.insert(0, 'backend')
from app.quant_research.factor_library import FactorLibrary
lib = FactorLibrary()
exprs = lib.export_expressions(n=20)
cfg = json.load(open('runs/current/config.json'))
cfg['factor_source'] = 'custom'        # use discovered factors only
cfg['custom_factor_exprs'] = exprs     # inject factor expressions
json.dump(cfg, open('runs/current/config.json', 'w'), indent=2)
print(f'Injected {len(exprs)} factors into config')
"

# Step 2: Run full backtest with custom factors
cd /Users/liqing/Study/LLM/AlphaForge
MLFLOW_ALLOW_FILE_STORE=true python scripts/run.py \
  --config runs/current/config.json \
  2>&1 | tee runs/current/stdout.log
```

Read `runs/current/metrics.json` for Sharpe/IR results.

Compare against baseline (Alpha158 Sharpe from bootstrap run).

---

## Step 5: Feedback + update log

### Analyze results
| RankICIR | Interpretation | Next phase |
|----------|----------------|------------|
| \|RICIR\| ≥ 0.3 | Strong signal | Crossover with another strong factor |
| 0.1 ≤ \|RICIR\| < 0.3 | Moderate signal (accepted) | Mutation (explore orthogonal dimension) |
| 0.05 ≤ \|RICIR\| < 0.1 | Weak but hints at signal | Original (refine the hypothesis) |
| \|RICIR\| < 0.05 | Noise | Original (completely different mechanism) |
| Repeated rejections (3+) | Stuck | Restart: completely different market hypothesis |

### Commit (if full backtest was run and beats best Sharpe)
```bash
cd /Users/liqing/Study/LLM/AlphaForge
git add runs/factor_library.json runs/evolution_log.md
git commit -m "alpha-research [iter N]: sharpe=X.XXX | <best factor expression summary>"
```

### Update `runs/evolution_log.md`
Append:
```markdown
## Iter N — phase — <hypothesis title (5 words)>
- Phase: original|mutation|crossover
- Parent: `parent_expression` (if mutation/crossover)
- Proposed: `expr1`, `expr2`
- IC: X.XXXX | ICIR: X.XXX | RankIC: X.XXXX | RankICIR: X.XXX | Days: NNN
- Decision: ✅ ACCEPTED (added to library) / ❌ REJECTED
- Hypothesis: "<full text>"
- Next: "<what to try and why>"
```

If full backtest ran, also update the "## Best Full Backtest" header if new Sharpe is higher.

---

## Step 6: Report + immediately continue

Print:
```
## Iter N complete

Phase: original|mutation|crossover
Hypothesis: <one line>
Expressions: <list>
IC: X.XXXX | RankICIR: X.XXX | Status: ACCEPTED/REJECTED
Library: X factors total (top: <best expression, RankICIR=X.XX>)

Next: <phase + hypothesis direction for next iteration>
```

**Immediately execute the next iteration without waiting.**

---

## Qlib DSL Quick Reference

```
# Momentum
"Mean($close,5)/Mean($close,20)-1"           # 5/20d MA crossover ratio
"($close-Ref($close,20))/Ref($close,20)"     # 20d price return
"Slope($close,20)/Mean($close,20)"           # normalized price trend

# Reversion
"$close/Mean($close,5)-1"                   # deviation from 5d MA
"Ref($close,1)/$close-1"                    # 1d short-term reversal (yesterday÷today)

# Volume
"Mean($volume,5)/Mean($volume,20)-1"         # volume momentum
"$volume/Mean($volume,20)-1"                 # volume surprise
"Corr($close,$volume,10)"                    # price-volume correlation

# Volatility
"Std($close,20)/Mean($close,20)"             # coefficient of variation
"Max($close,20)/Min($close,20)-1"            # 20d price range
"Std($close,5)/Std($close,20)"              # vol ratio (short/long)

# Composite
"Delta($close,5)/Std($close,20)"            # momentum/vol ratio
"Corr(Delta($close,1),$volume,10)"          # daily return vs volume corr
"Mean($high-$low,5)/Mean($close,5)"         # normalized intraday range
```

---

## Rules

1. **Never stop.** Each iteration immediately flows into the next.
2. **Never propose an expression already in `runs/factor_library.json`** — check before proposing.
3. **Only edit** `runs/current/` files — never touch `backend/` or `scripts/` Python source.
4. **test_start/test_end are fixed**: `2025-12-01` ~ `2026-05-16`. IC evaluation uses train+valid only (never test period).
5. If `eval_factors.py` errors, check that Qlib data is initialized (run bootstrap if needed).
6. IC evaluation is fast (~10s). Full backtest is slow (~5min). Prefer factor discovery; backtest periodically.
7. Target: 10+ factors in library, then optimize full backtest Sharpe via best factor combinations.
