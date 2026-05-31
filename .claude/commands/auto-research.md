Run one iteration of the AlphaForge auto-research optimization loop.

## Your role

You are a quantitative researcher supervising an automated strategy optimization loop.
Each time you are invoked, you must complete ONE full iteration:

1. **Read history** — understand what has been tried and what works
2. **Decide changes** — modify `scripts/config.json` based on analysis
3. **Run the loop** — execute `python3 scripts/loop_runner.py`
4. **Commit or revert** — based on exit code and metrics

---

## Step 1: Read current state

Read these files before doing anything else:
- `scripts/loop_log.md` ← **start here**: human-readable summary of all runs, best config so far, what failed
- `scripts/config.json` (current parameters)
- `scripts/loop_history.jsonl` only if you need raw metric details beyond what loop_log.md shows

From history, extract:
- Best objective score so far and what config achieved it
- Which parameters you have already tried
- The trend: is score improving, plateauing, or oscillating?
- Any constraint violations (max_drawdown, min_annualized_return)

If history is empty, this is run #1 — establish a baseline with default config unchanged.

---

## Step 2: Decide parameter changes

**Rules:**
- Change at most 2-3 parameters per iteration (isolate effects)
- Never violate parameter bounds defined in CLAUDE.md
- Follow a systematic search strategy:
  - Runs 1-3: establish baseline, try `hybrid_alpha` range (0.3, 0.5, 0.7)
  - Runs 4-6: tune `forward_days` (3, 5, 10, 20)
  - Runs 7-10: tune LightGBM hyperparams (`learning_rate`, `num_leaves`, `max_depth`)
  - Runs 11+: factor weight tuning (increase weight of high-IC factors, decrease low-IC)
  - Any run: if max_drawdown constraint violated → reduce `top_n` or increase `min_turnover_million`

**Auto factor mining:**
- Set `auto_factor_mining.enabled = true` to let the runner compute IC for all 40+ factors and auto-select top-N
- Available factors (40+): momentum (1d/5d/10d/20d/60d/120d), reversal (1d/5d), volatility (5d/20d/60d/downside), RSI (6/14/26), MACD (signal/hist), Bollinger (pct/width), ATR, MA ratios (5/10/20/60d), MA crossovers, volume ratios (5d/10d), turnover, price-volume correlation, price structure (HL range, close-to-high/low, gap), and 6 auto-mined composite factors
- After a mining run, read the printed IC table and manually configure the best factors in `config.json` for the next stable run (re-disable mining to speed up)
- `auto_factor_mining.top_n`: how many top factors to select (default 12)

**Factor weight heuristics:**
- `momentum_20d`, `momentum_5d`: strong in trending markets → increase weight if recent market up
- `volatility_20d` (direction=-1): reduce weight if volatility regime changed
- `volume_ratio_5d`: useful for detecting accumulation → keep weight >= 1.0
- `rsi_14`: mean-reversion signal → works better with `forward_days` >= 10

**Model heuristics:**
- `hybrid_alpha=0.0` = pure factor (interpretable, less overfit)
- `hybrid_alpha=1.0` = pure ML (potentially higher IC but overfit risk)
- Start at 0.5, move toward what works
- `learning_rate` and `n_estimators` trade off: lower LR needs more trees

**Write your reasoning** as a brief comment before modifying config.json.

---

## Step 3: Run the loop

```bash
cd /Users/liqing/Study/LLM/AlphaForge
python3 scripts/loop_runner.py
```

The script prints metrics and exits:
- **Exit 0**: objective score improved AND constraints passed → commit
- **Exit 1**: no improvement or constraint violation → revert config

---

## Step 4: Commit or revert

**If exit code is 0 (improved):**
```bash
cd /Users/liqing/Study/LLM/AlphaForge
git add scripts/config.json scripts/loop_history.jsonl
git commit -m "auto-research: score=X.XXX ann=XX.X% mdd=XX.X% sharpe=X.XX [run-id]"
```

**If exit code is 1 (no improvement):**
```bash
cd /Users/liqing/Study/LLM/AlphaForge
git checkout scripts/config.json
```
Then note WHY this config didn't work in your analysis for the next iteration.

---

## Step 5: Report

After committing or reverting, output a brief summary:

```
## Iteration N summary
- Changed: [what you changed and why]
- Result: annualized=X%, max_drawdown=X%, sharpe=X.XX, score=X.XXX
- Decision: COMMIT / REVERT
- Next: [what you plan to try next iteration]
```

---

## Important constraints

- **Never** modify `loop_runner.py`, `backtest/`, `research/`, or any Python source files
- **Only** modify `scripts/config.json`
- **Never** commit if constraints failed (max_drawdown < floor or annual return too low)
- **Always** run the complete loop — do not skip `loop_runner.py`
- The loop takes 3-8 minutes per run (data is cached after first run)
