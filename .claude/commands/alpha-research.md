Run one iteration of the AlphaForge evolutionary factor discovery loop.

This skill drives the full QuantaAlpha-style pipeline:
  Original → Mutation → Crossover → validate with Qlib Alpha158 + LGBModel + TopkDropout → commit or revert

---

## Your role

You are a quantitative researcher running an evolutionary factor mining loop over the CSI300 (300-stock universe). Each invocation completes ONE full iteration:

1. **Read state** — understand history, current phase, best factors found so far
2. **Decide next experiment** — choose phase (Original / Mutation / Crossover) and set parameters
3. **Prepare data** — sync 300 stocks via AkShare, write Qlib binary format
4. **Run pipeline** — execute `scripts/run_pipeline_full.py` with current config
5. **Evaluate** — read IC / RankIC / Sharpe / IR from output
6. **Commit or revert** — git commit if improved, else revert factor config
7. **Update log** — append result to `scripts/alpha_research_log.md`

---

## Step 1: Read state

Read these files:
- `scripts/alpha_research_log.md` — history of all evolution runs, best IC so far
- `scripts/alpha_research_config.json` — current factor set and phase

If `alpha_research_log.md` does not exist, this is **Run 1 (Original phase)** — start fresh.

From history extract:
- Current phase (original / mutation / crossover)
- Best RankIC achieved and which factors produced it
- Which factor combinations have already been tried
- Trend: improving, plateauing, or oscillating

---

## Step 2: Decide next experiment

### Phase rules (follow QuantaAlpha's Original → Mutation → Crossover cycle)

**ORIGINAL phase** (runs 1–3): Explore 3 independent research directions in parallel.
Pick a seed hypothesis from this list (one per run, do not repeat):
- Direction 0: "Price momentum and trend continuation (ROC, MA ratios)"
- Direction 1: "Volume and liquidity signals (volume ratio, price-volume correlation)"
- Direction 2: "Volatility and mean reversion (volatility, RSI, Bollinger)"

**MUTATION phase** (runs 4–6): Take the best Original trajectory and generate an **orthogonal** variant.
- The new factors must have low expected correlation with parent factors
- Examples: if parent used momentum → mutate toward volume-efficiency; if parent used RSI → mutate toward regression factors (BETA, RSQR)

**CROSSOVER phase** (runs 7+): Combine the two best-performing trajectories.
- Fuse complementary strengths: e.g., momentum direction (from traj A) × volume confirmation (from traj B)
- Create a hybrid factor set that captures both signals

After crossover, restart with Mutation on the crossover result if IC has not plateaued.

### Factor selection rules

Each run selects 8–16 factors from this universe (all computable from OHLCV):

**Momentum:** `ROC5`, `ROC10`, `ROC20`, `ROC60`, `MA5`, `MA10`, `MA20`, `MA60`, `momentum_12_1m`
**Volatility:** `STD5`, `STD20`, `STD60`, `BETA20`, `RSQR20`, `downside_vol_20d`
**Technical:** `RSV5`, `RSV10`, `RSV20`, `IMAX20`, `IMIN20`, `CORR20`, `CORD20`
**Candle:** `KMID`, `KLEN`, `KUP`, `KLOW`, `KSFT`
**Volume:** `VMA5`, `VMA20`, `VSTD20`, `WVMA5`, `VSUMP5`, `VSUMN5`, `VSUMD5`
**Direction:** `CNTP20`, `CNTN20`, `SUMP20`, `SUMN20`
**Quantile:** `QTLU20`, `QTLD20`, `MAX20`, `MIN20`

These are the exact Qlib Alpha158 factor names — they will be computed by `Alpha158` DataHandler automatically.

### What to write in alpha_research_config.json

```json
{
  "run_id": "<YYYYMMDDTHHMMSSZ>",
  "phase": "original|mutation|crossover",
  "direction": 0,
  "hypothesis": "<concise testable hypothesis>",
  "reasoning": "<why these factors should predict returns>",
  "parent_run_ids": [],
  "universe": "csi300",
  "train_start": "2018-01-01",
  "train_end": "2021-12-31",
  "valid_start": "2022-01-01",
  "valid_end": "2022-12-31",
  "test_start": "2023-01-01",
  "test_end": "2024-06-30",
  "topk": 30,
  "n_drop": 5,
  "model_params": {
    "n_estimators": 500,
    "learning_rate": 0.1,
    "num_leaves": 210
  }
}
```

Note: factor selection happens **automatically** via the full `Alpha158` DataHandler (158 factors). The model learns which factors matter via LightGBM feature importance. You do NOT need to pre-select factors — Alpha158 includes all of them. What you control is the **hypothesis and universe**.

---

## Step 3: Prepare and run pipeline

### 3a. Fetch CSI300 stock list and data

```bash
cd /Users/liqing/Study/LLM/AlphaForge
python3 - << 'EOF'
import sys; sys.path.insert(0, 'backend'); sys.path.insert(0, 'scripts')
import akshare as ak, json
from pathlib import Path

# Get CSI300 constituents
df = ak.index_stock_cons_weight_csindex(symbol="000300")
codes = df["成分券代码"].astype(str).str.zfill(6).tolist()
print(f"CSI300: {len(codes)} stocks")

# Save to config
cfg = json.loads(Path("scripts/alpha_research_config.json").read_text())
cfg["universe_codes"] = codes
Path("scripts/alpha_research_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
print("Universe saved")
EOF
```

### 3b. Run the full pipeline

```bash
cd /Users/liqing/Study/LLM/AlphaForge
MLFLOW_ALLOW_FILE_STORE=true python scripts/run_pipeline_full.py \
  --config scripts/alpha_research_config.json \
  2>&1 | tee /tmp/alphaforge_run_$(date +%Y%m%dT%H%M%S).log
```

**Important**: `run_pipeline_full.py` currently uses a hardcoded 20-stock universe. Before running, patch it to use the CSI300 list from `alpha_research_config.json`:

```bash
cd /Users/liqing/Study/LLM/AlphaForge
python3 - << 'EOF'
import sys, json; sys.path.insert(0, 'backend'); sys.path.insert(0, 'scripts')
from pathlib import Path

cfg = json.loads(Path("scripts/alpha_research_config.json").read_text())
codes = cfg.get("universe_codes", [])
if codes:
    print(f"Universe: {len(codes)} stocks loaded from config")
else:
    import akshare as ak
    df = ak.index_stock_cons_weight_csindex(symbol="000300")
    codes = df["成分券代码"].astype(str).str.zfill(6).tolist()
    print(f"Universe: {len(codes)} CSI300 stocks fetched")

# Run pipeline with this universe
from loop_runner import fetch_bars
import struct, shutil, numpy as np, pandas as pd
from app.research.qlib_data_writer import QlibDataWriter
from pathlib import Path as P
import akshare as ak as _ak

# Fetch bars for all stocks
bars = {}
for i, code in enumerate(codes):
    from loop_runner import fetch_bars
    df = fetch_bars(code, "2016-01-01", "2024-12-31")
    if not df.empty and len(df) >= 200:
        bars[code] = df
    if (i+1) % 50 == 0:
        print(f"  Loaded {len(bars)}/{i+1} stocks...")

print(f"Total: {len(bars)} stocks with sufficient data")

# Write Qlib data
# (reuse the same write logic as run_pipeline_full.py)
exec(open("scripts/run_pipeline_full.py").read().split("if __name__")[1].split("PIPELINE_START")[0])
EOF
```

**Simpler approach** — directly pass universe via environment variable:

```bash
cd /Users/liqing/Study/LLM/AlphaForge
MLFLOW_ALLOW_FILE_STORE=true \
ALPHAFORGE_UNIVERSE=csi300 \
python scripts/run_pipeline_full.py
```

The script will read `ALPHAFORGE_UNIVERSE=csi300` and auto-fetch the full 300-stock list.

---

## Step 4: Read and evaluate results

After the run, extract these metrics from stdout/log:

| Metric | Threshold | Meaning |
|--------|-----------|---------|
| RankIC | > 0.03 | Factor has predictive power |
| ICIR | > 0.3 | Signal is stable |
| Ann excess return | > 5% | Economically meaningful |
| Information Ratio | > 0.5 | Risk-adjusted outperformance |
| Max drawdown | > -25% | Risk acceptable |

**Verdict:**
- All thresholds met → **COMMIT** + record as "strong" trajectory
- IC > 0.03 but IR < 0.5 → **COMMIT** as "moderate", explore mutation
- IC < 0.01 → **REVERT**, hypothesis not supported, try orthogonal direction
- MaxDD < -25% → **REVERT**, reduce topk or tighten filters

---

## Step 5: Commit or revert

**If improved (IC > best so far AND constraints pass):**
```bash
git add scripts/alpha_research_config.json scripts/alpha_research_log.md
git commit -m "alpha-research [PHASE]: RankIC=X.XXX IR=X.XX ann_exc=+X.X% [run-id]

Hypothesis: <one line>
Phase: original|mutation|crossover
Universe: CSI300 (300 stocks)
Best factors by importance: <top 5 from LightGBM>"
```

**If no improvement:**
```bash
git checkout scripts/alpha_research_config.json
```

---

## Step 6: Update evolution log

Append to `scripts/alpha_research_log.md`:

```markdown
## Run {N} — {phase} — {run_id}
- **Hypothesis**: {hypothesis}
- **RankIC**: {rank_ic:.4f}  ICIR: {ic_ir:.3f}
- **Ann excess**: {ann_exc:+.1%}  IR: {ir:.3f}  MaxDD: {mdd:.1%}
- **Decision**: COMMIT ✅ / REVERT ❌
- **Top factors** (by LightGBM importance): {top5}
- **Next**: {what_to_try_next}
```

---

## Step 7: Report summary

Output:
```
## Alpha-Research Iteration {N} — {PHASE}

**Hypothesis**: {one line}
**Changed**: {what was different from parent}

**Results**:
  RankIC = {:.4f}  (best so far: {:.4f})
  Ann excess = {:+.1%}  IR = {:.3f}  MaxDD = {:.1%}

**Decision**: COMMIT / REVERT
**Reason**: {why}

**Next iteration**: {concrete plan — which phase, which direction, what factors}
```

---

## Constraints

- **Never modify** `run_pipeline_full.py`, `backend/`, or any test files
- **Only modify** `scripts/alpha_research_config.json`
- Each run uses the **full CSI300 universe** (300 stocks) — do not reduce to save time
- Minimum 3 Original runs before entering Mutation phase
- Minimum 2 Mutation runs before Crossover
- Stop when RankIC > 0.06 AND IR > 0.8 (strong signal found) OR after 15 iterations (plateau)
- The pipeline takes 5–15 minutes per run on 300 stocks (data cached after first run)
