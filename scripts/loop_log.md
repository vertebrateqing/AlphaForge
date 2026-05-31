# AlphaForge Auto-Research Loop Log

Each row = one iteration. Revert rows show what NOT to try again.

## What works best so far

- **Score**: 1.4700
- **Run**: 20260531T162220Z
- **ann_ret**: +63.2%
- **max_dd**: -21.8%
- **sharpe**: 1.590
- **config**: model=lightgbm α=0.5 fwd=5d top_n=10
- **factors**: {"momentum_20d": {"weight": 2.0, "direction": 1}, "momentum_5d": {"weight": 1.0, "direction": 1}, "rsi_14": {"weight": 1.5, "direction": 1}, "volatility_20d": {"weight": 1.5, "direction": -1}, "volume_ratio_5d": {"weight": 1.5, "direction": 1}, "bollinger_pct": {"weight": 1.0, "direction": 1}, "price_to_ma20": {"weight": 1.0, "direction": 1}, "high_low_range_5d": {"weight": 0.5, "direction": -1}}

## All runs

| run_id | ann_ret | max_dd | sharpe | score | config | decision | note |
|--------|---------|--------|--------|-------|--------|----------|------|
| 20260531T162220Z | +63.2% | -21.8% | 1.590 | 1.4700 | lightgbm α=0.5 fwd=5d | ✅ COMMIT | ok |
