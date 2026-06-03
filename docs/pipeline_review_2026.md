# Code Review Report — 2026-06-03

Reviewer: independent code review of AlphaForge at commit `c42363a`.
Files reviewed: `.claude/commands/alpha-research.md`, `backend/app/quant_research/factor_mining.py`, `backend/app/quant_research/factor_library.py`, `scripts/eval_factors.py`, `backend/app/quant_research/config.py`, `backend/app/quant_research/data.py`, `backend/app/quant_research/pipeline.py`, `backend/app/quant_research/report.py`, `scripts/run.py`.
Reference: `QuantaAlpha/configs/backtest.yaml` and source tree.

---

## Critical Bugs (will cause runtime errors or wrong results)

### CB-1 — Skill claims pipeline writes `universe_codes` back to `runs/current/config.json` — it does not

**File**: `.claude/commands/alpha-research.md`, line 86
**Also**: `backend/app/quant_research/pipeline.py`, line 93

The Bootstrap section states:

> "After completion, the pipeline writes `universe_codes` into `runs/current/config.json`."

This is false. `pipeline.run()` calls `config.to_json(str(output_dir / "config.json"))` where `output_dir = _RUNS_DIR / run_id` (e.g., `runs/20240101T120000Z/config.json`). The input file `runs/current/config.json` is **never updated**.

**Consequence**: After bootstrap, `runs/current/config.json` still has `"universe_codes": []`. On the next iteration, `eval_factors.py` line 55 detects the empty list and calls `sys.exit(1)`. The entire evolutionary loop is dead after the first iteration.

**Fix**: In `pipeline.run()`, after populating `config.universe_codes` at line 489, also write back to the original input path. The cleanest approach is to pass the input config path into `run()` and write to it explicitly, or have `scripts/run.py` write the updated config back after `run()` returns.

```python
# scripts/run.py — after run(cfg):
cfg.to_json(args.config)   # write universe_codes back to the input file
```

---

### CB-2 — Skill reads `runs/current/metrics.json` but pipeline writes to `runs/{run_id}/metrics.json`

**File**: `.claude/commands/alpha-research.md`, line 222
**Also**: `backend/app/quant_research/pipeline.py`, line 450

The skill instructs:

> "Read `runs/current/metrics.json` for Sharpe/IR results."

But `pipeline.py` writes:

```python
(output_dir / "metrics.json").write_text(...)   # output_dir = runs/{run_id}/
```

`runs/current/metrics.json` is never created. After triggering a full backtest, the skill will either read a stale file from a previous run or fail with a FileNotFoundError, causing it to log incorrect Sharpe values and make wrong evolution decisions.

**Fix**: Either (a) have `pipeline.run()` also write a copy to `runs/current/metrics.json`, or (b) correct the skill to parse the run_id from the metrics dict and read `runs/{run_id}/metrics.json`. Option (a) is simpler.

```python
# pipeline.py — at the end of run():
(Path("runs/current") / "metrics.json").write_text(
    json.dumps(public_metrics, indent=2), encoding="utf-8"
)
```

---

### CB-3 — ICIR explodes to ~500,000,000 when only one valid trading day is available

**File**: `backend/app/quant_research/factor_mining.py`, lines 147–154

```python
ic_std  = float(np.std(ics))                         # population std, ddof=0
icir    = round(ic_mean / (ic_std  + 1e-10), 4)
```

`np.std` of a single-element list is `0.0` (there is no spread). The denominator becomes `0.0 + 1e-10 = 1e-10`, so `icir = ic_mean / 1e-10`. For `ic_mean = 0.05`, `icir = 500,000,000`. A factor evaluated over a single cross-section would trivially pass the `|RankICIR| >= 0.3` threshold and be added to the library.

This is most likely to occur during early bootstrap when the Qlib data only covers a few trading days, or when the expression is valid only on a small date range.

**Fix**: Enforce a minimum number of dates before computing ICIR, and use sample std (`ddof=1`):

```python
MIN_IC_DATES = 20   # require at least 20 cross-sections
if len(ics) < MIN_IC_DATES:
    return {"ic": 0.0, "icir": 0.0, "rank_ic": 0.0, "rank_icir": 0.0,
            "n_days": len(ics), "error": f"too few valid dates ({len(ics)} < {MIN_IC_DATES})"}

ic_std  = float(np.std(ics, ddof=1))    # sample std
icir    = round(ic_mean / (ic_std + 1e-10), 4)
```

---

## Logic Errors (wrong behavior but no crash)

### LE-1 — Three DSL examples in the skill use `Ref(f, -N)` (future data) as factor inputs

**File**: `.claude/commands/alpha-research.md`

The skill correctly states: "`Ref($field, -N)` where N > 0 = FUTURE data — never use in features." Yet three examples in the same document violate this rule:

| Line | Expression | Problem |
|------|-----------|---------|
| 165 | `($high-$low)/Ref($close,-1)` | Divides by tomorrow's close |
| 287 | `($close-Ref($close,-20))/Ref($close,-20)` | Both operands use close 20 days in the future |
| 289 | `Ref($close,-1)/$close-1` | Numerator is tomorrow's close |

These are presented as valid examples that an LLM should emulate. If the LLM generates factors based on these templates, it will create leaky features that produce artificially high IC during evaluation (IC is computed against the forward-return label, and a leaky factor will trivially correlate with it).

**Fix**: Replace with correct past-looking equivalents:

- Line 165: `($high-$low)/Ref($close,1)` (yesterday's close as normalizer)
- Line 287: `($close-Ref($close,20))/Ref($close,20)` (standard 20d return)
- Line 289: `Ref($close,1)/$close-1` (1d short-term reversal, using past close)

---

### LE-2 — Phase selection table has an undefined case: N=3, library has exactly 1 factor

**File**: `.claude/commands/alpha-research.md`, lines 93–99

The three conditions are:

| Condition | Phase |
|-----------|-------|
| Library has 0 factors OR N ≤ 2 | `original` |
| Library has 1+ factors AND (N % 3 != 0) | `mutation` |
| Library has 2+ factors AND (N % 3 == 0) | `crossover` |

For `N=3`, `library_size=1`:
- Condition 1: `library_size=1 ≠ 0` and `N=3 > 2` → False
- Condition 2: `library_size=1 ≥ 1` but `N % 3 == 0` (not !=0) → False
- Condition 3: `library_size=1 < 2` → False

No phase is assigned. The LLM must self-recover, which it may or may not do correctly.

**Fix**: Add a fallback row to the table:

> If `N % 3 == 0` AND library has fewer than 2 factors → fall back to `mutation` (or `original`).

---

### LE-3 — P0 filter in `pipeline.py` skips `min_price` and `min_avg_volume_m` when all boolean flags are False

**File**: `backend/app/quant_research/pipeline.py`, lines 139–149

```python
if config.filter_st or config.filter_suspended or config.filter_new_listing:
    bars_dict, excl = filter_tradeable_universe(
        bars_dict,
        filter_st=config.filter_st,
        filter_suspended=config.filter_suspended,
        filter_new_listing=config.filter_new_listing,
        min_price=config.min_price,
        min_avg_volume_m=config.min_avg_volume_m,
    )
```

`filter_tradeable_universe` applies five filters: ST, suspension, new-listing, min price, and min volume. The outer `if` condition only checks the three boolean flags. If a user sets all three to `False` (e.g., for debugging), `filter_tradeable_universe` is never called, and penny stocks and illiquid stocks pass through unchecked.

**Fix**: Always call the filter, regardless of the boolean flags:

```python
bars_dict, excl = filter_tradeable_universe(
    bars_dict,
    filter_st=config.filter_st,
    filter_suspended=config.filter_suspended,
    filter_new_listing=config.filter_new_listing,
    min_price=config.min_price,
    min_avg_volume_m=config.min_avg_volume_m,
)
total_excl = sum(len(v) for v in excl.values())
if total_excl:
    _log(f"  P0 过滤: 剩余 {len(bars_dict)} 只（排除 {total_excl} 只）")
```

---

### LE-4 — Report simulates holdings with `config.topk` but backtest may use a larger `effective_topk`

**File**: `backend/app/quant_research/report.py`, line 60
**Also**: `backend/app/quant_research/pipeline.py`, lines 327–333

`pipeline.py` computes:

```python
min_topk_for_cap = int(np.ceil(1.0 / config.max_single_position))
if effective_topk < min_topk_for_cap:
    effective_topk = min_topk_for_cap
```

Then passes `effective_topk` to `qlib_backtest`. But `build_report` calls:

```python
monthly_holdings = _simulate_holdings(pred, config.topk, config.n_drop)
```

using the original `config.topk`. When P1 increases `topk` (e.g., `config.topk=10`, `max_single_position=0.05` → `effective_topk=20`), the report's holdings simulation diverges from the actual backtest. The "月度持仓变化" section will show 10 stocks while the actual strategy held 20.

With the default `config.topk=50` and `max_single_position=0.05`, `min_topk_for_cap=20 < 50`, so no adjustment occurs and the bug is latent. It activates when `topk` is set below 20.

**Fix**: Pass `effective_topk` to `build_report` and thread it into `_simulate_holdings`.

---

## Integration Issues

### II-1 — `feature_df.columns = ["factor", "label"]` assumes exactly 2 columns with no guard

**File**: `backend/app/quant_research/factor_mining.py`, line 114

```python
feature_df.columns = ["factor", "label"]
```

`D.features(instruments, [expression, label_expr], ...)` normally returns 2 columns. However, if `expression` is syntactically invalid, Qlib may raise an exception before this line (handled by the outer `try/except`). If Qlib returns a DataFrame with 0 or 1 columns for some edge-case expression, this line raises `ValueError: Length mismatch`. This is caught by the outer `try/except` and stored as `result["error"]`, so the system degrades gracefully — but the error message will be the cryptic pandas `ValueError` rather than a helpful "expression returned wrong number of columns."

**Fix**: Add a guard:

```python
if feature_df.shape[1] != 2:
    raise ValueError(
        f"D.features returned {feature_df.shape[1]} columns, expected 2. "
        f"Expression may be invalid: {expression[:60]}"
    )
feature_df.columns = ["factor", "label"]
```

---

### II-2 — Parameter `min_valid_days` is actually a minimum cross-sectional stock count

**File**: `backend/app/quant_research/factor_mining.py`, lines 31, 121, 129

The parameter is named `min_valid_days` (suggesting a minimum number of trading days), but it is used as a minimum number of stocks in the cross-section on any given date:

```python
if len(group) < min_valid_days:   # len(group) = number of stocks on that date
    continue
```

This naming mismatch will confuse callers. Someone who passes `min_valid_days=252` thinking "require at least one year of data" would instead require 252 stocks per cross-section, which would silently drop most dates for a small universe.

**Fix**: Rename to `min_cross_section_size` throughout the function signature and docstring.

---

## Minor Issues / Improvements

### MI-1 — `close_cost=0.0010` applies post-2023 stamp duty rate to the full 2018–2026 backtest period

**File**: `backend/app/quant_research/pipeline.py`, line 322

The comment correctly notes that stamp duty was reduced from 0.10% to 0.05% on 2023-08-28. AlphaForge uses `close_cost=0.0010` (0.10% = 0.05% stamp duty + 0.05% commission), which is accurate post-2023. QuantaAlpha's reference config uses `0.0015` (the pre-2023 rate). Since the backtest period starts in 2025-12-01 (test period), the post-2023 rate is correct for the test period. However, the model is trained on data through 2025-05-31, during which the actual cost was 0.10% (post-2023). The current value is therefore correct for both training and test periods given the date configuration. This is fine as-is, but the comment could be clearer.

---

### MI-2 — Corrupted `factor_library.json` is silently discarded

**File**: `backend/app/quant_research/factor_library.py`, lines 100–104

```python
try:
    return json.loads(self.path.read_text(encoding="utf-8"))
except Exception:
    pass   # returns empty structure
```

A corrupt or truncated JSON file (e.g., from a crash mid-write) silently initializes an empty library. All previously discovered factors are lost without any warning. The next `library.add()` call will overwrite the corrupted file with a fresh empty one.

**Fix**: At minimum, log a warning:

```python
except Exception as exc:
    logger.warning(
        "factor_library.json at %s is corrupted (%s) — starting empty. "
        "Back up the file before continuing.", self.path, exc
    )
```

---

### MI-3 — `config.py` `from_json()` opens a file without a `with` statement

**File**: `backend/app/quant_research/config.py`, line 101

```python
data: dict[str, Any] = json.loads(open(path, encoding="utf-8").read())
```

The file handle is not explicitly closed. CPython's reference counting will close it promptly, but this is not guaranteed on other Python implementations and is flagged by linters.

**Fix**:
```python
with open(path, encoding="utf-8") as fh:
    data: dict[str, Any] = json.load(fh)
```

---

### MI-4 — ICIR uses population standard deviation (`ddof=0`) instead of sample std (`ddof=1`)

**File**: `backend/app/quant_research/factor_mining.py`, lines 148, 150

```python
ic_std  = float(np.std(ics))           # ddof=0 (population)
ric_std  = float(np.std(rank_ics))     # ddof=0 (population)
```

The standard ICIR formula uses the sample standard deviation. For the train+valid window (roughly 1500+ trading days), the difference between `ddof=0` and `ddof=1` is negligible (`< 0.1%`). This only matters at very small `n_days`, which is already addressed by CB-3 above.

**Fix** (combine with CB-3): use `np.std(ics, ddof=1)`.

---

### MI-5 — Missing `feature_fraction_bynode` hyperparameter vs QuantaAlpha reference

**File**: `backend/app/quant_research/config.py`, lines 52–66

QuantaAlpha's `configs/backtest.yaml` includes `feature_fraction_bynode: 0.8` in the model params. AlphaForge's `RunConfig.model_params` does not include this parameter. This is a minor hyperparameter gap that may slightly affect model performance but will not cause a runtime error (LightGBM ignores unknown parameters gracefully, or Qlib's `LGBModel` may pass it through).

---

### MI-6 — `eval_factors.py` does not handle invalid JSON in `--factors` argument

**File**: `scripts/eval_factors.py`, line 49

```python
expressions: list[str] = json.loads(args.factors)
```

If the `--factors` value is not valid JSON, `json.JSONDecodeError` propagates as an unhandled exception with a confusing traceback. The skill's bash command uses single-quoted JSON, which is safe, but a user calling this manually could hit this easily.

**Fix**:
```python
try:
    expressions: list[str] = json.loads(args.factors)
except json.JSONDecodeError as exc:
    print(f"ERROR: --factors must be a valid JSON array. Got: {args.factors!r}", file=sys.stderr)
    print(f"  {exc}", file=sys.stderr)
    sys.exit(1)
```

---

### MI-7 — VWAP approximation ignores the `amount` column that is already fetched

**File**: `backend/app/quant_research/data.py`, lines 108, 329–331

`fetch_bars` fetches and caches the `amount` column (yuan turnover per day) from AkShare. A better VWAP approximation is `amount / volume` (yuan turnover / shares traded = volume-weighted average price). The current `(O+H+L+C)/4` is a simple average that ignores intraday volume distribution.

The `amount` column is dropped before writing to Qlib binary (`FIELDS` list does not include it). This is a missed opportunity but not a correctness bug.

---

## Confirmed Correct

The following components were examined and found to be correct:

1. **`config.py` date validation** — `_validate()` correctly enforces `train_end < valid_start <= valid_end < test_start` using strict string comparison. The default dates (`2025-05-31`, `2025-06-01`, `2025-11-30`, `2025-12-01`) pass cleanly.

2. **`factor_mining.py` IC calculation** — The cross-sectional IC loop is correct: `groupby(level="datetime")`, per-date Pearson and Spearman correlation, `np.isfinite()` mask applied after groupby. The `dropna()` on the MultiIndex DataFrame correctly drops rows where either factor or label is NaN. The `n_days` counter counts dates with valid cross-sections, not calendar days.

3. **`eval_factors.py` sys.path setup** — `sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))` correctly resolves to `/AlphaForge/backend`, making `from app.quant_research.*` imports work.

4. **`run.py` sys.path setup** — Same pattern, same correct result.

5. **`factor_library.py` `get_best()`** — Correctly sorts by `abs(getattr(e, metric, 0.0))` in descending order. `FactorEntry(**v)` reconstruction from dict works because `asdict()` produces a flat dict of JSON-serializable types (including `float | None` which serializes as `null`).

6. **`factor_library.py` deduplication** — Uses MD5 of `expression.strip()` as the key. `find_by_expression()` also computes the MD5, so duplicate detection is consistent and O(1).

7. **P1 position cap math** — `int(np.ceil(1.0 / 0.05)) = int(np.ceil(20.0)) = 20`. Correct: with equal-weight allocation across 20 stocks, each stock is 5% = `max_single_position`. The comparison `if effective_topk < min_topk_for_cap` is correct.

8. **`data.py` `to_qlib_sym()`** — Correctly handles both 6-digit codes and already-prefixed symbols (`SH`/`SZ`). Shanghai stocks start with `6` or `9`; Shenzhen with everything else.

9. **`data.py` P0 suspension filter** — `(recent["volume"].fillna(0) == 0).all()` correctly detects all-zero volume in the last N days. `fillna(0)` ensures NaN (missing data) is treated as suspended.

10. **`data.py` P0 new-listing filter** — `len(df) < new_listing_days` counts trading days (rows), not calendar days. Correct for A-share 60-trading-day lockout.

11. **`data.py` `_write_bin()`** — Binary format encoding is correct: first `float32` is the start index (calendar offset), followed by `n_days - first` values. `np.nan_to_num(arr, nan=0.0)` after detecting `first` correctly converts NaN gaps to zero while preserving the start index.

12. **`pipeline.py` data warmup** — `DATA_START = "2016-01-01"` provides ~2 years of warmup before `train_start = "2018-01-01"`. Alpha158 uses up to 240-day lookback windows, so this is sufficient.

13. **`pipeline.py` label expression** — `"Ref($close,-2)/Ref($close,-1)-1"` is the next-day return (close[t+2]/close[t+1]-1), which aligns with `deal_price="open"` T+1 execution. This matches QuantaAlpha's `configs/backtest.yaml` exactly.

14. **`pipeline.py` Sharpe ratio formula** — Computed as `ann_ret / ret_vol` (strategy return over strategy volatility), not as excess return over risk-free rate. This is consistent with QuantaAlpha's approach and clearly labeled in the code.

15. **Date consistency** — All three components (config defaults, skill bootstrap JSON, eval_factors.py IC period) use the same date windows: train `2018-01-01 ~ 2025-05-31`, valid `2025-06-01 ~ 2025-11-30`, test `2025-12-01 ~ 2026-05-31`. IC evaluation correctly uses `train_start ~ valid_end` (never touching the test period).

16. **`factor_library.py` `float | None` annotation** — `from __future__ import annotations` at the top of the file makes all annotations lazy strings, so `float | None` works on Python 3.9+ and is correct on the target Python 3.10.

17. **`RankICIR >= 0.3` threshold** — Reasonable minimum bar for a viable signal. QuantaAlpha's published results (IC=0.1501, RankIC=0.1465) with typical IC std of ~0.05–0.10 yield ICIR/RankICIR of ~1.5–3.0, well above 0.3. The threshold is not too strict (won't reject good factors) and not too loose (filters pure noise).

---

## Summary Table

| ID | Severity | File | Line | Issue |
|----|----------|------|------|-------|
| CB-1 | Critical | `alpha-research.md` | 86 | Skill claims pipeline writes `universe_codes` to `runs/current/config.json` — false; loop breaks after bootstrap |
| CB-2 | Critical | `alpha-research.md` | 222 | Skill reads `runs/current/metrics.json` — file never written there |
| CB-3 | Critical | `factor_mining.py` | 147–154 | Single-day IC → std=0 → ICIR=500M; any factor passes threshold |
| LE-1 | High | `alpha-research.md` | 165, 287, 289 | Three DSL examples use `Ref(f,-N)` (future leakage) as factor inputs |
| LE-2 | Medium | `alpha-research.md` | 93–99 | Phase table undefined for N=3, library_size=1 |
| LE-3 | Medium | `pipeline.py` | 139 | P0 guard skips `min_price`/`min_avg_volume_m` when all bool flags are False |
| LE-4 | Medium | `report.py` | 60 | Holdings report uses `config.topk`; backtest may use larger `effective_topk` |
| II-1 | Low | `factor_mining.py` | 114 | No guard before `feature_df.columns = [...]`; error message is opaque |
| II-2 | Low | `factor_mining.py` | 31 | `min_valid_days` is actually a minimum cross-section stock count |
| MI-1 | Info | `pipeline.py` | 322 | `close_cost` comment could be clearer (correct value, misleading comment) |
| MI-2 | Low | `factor_library.py` | 102–104 | Corrupted JSON silently replaced; no warning logged |
| MI-3 | Trivial | `config.py` | 101 | `open()` without `with` statement |
| MI-4 | Low | `factor_mining.py` | 148, 150 | Population std (`ddof=0`) instead of sample std; inflates ICIR for small N |
| MI-5 | Trivial | `config.py` | 52–66 | Missing `feature_fraction_bynode=0.8` vs QuantaAlpha reference |
| MI-6 | Low | `eval_factors.py` | 49 | Unhandled `json.JSONDecodeError` for invalid `--factors` input |
| MI-7 | Trivial | `data.py` | 108, 331 | VWAP uses (O+H+L+C)/4; `amount/volume` would be more accurate |
