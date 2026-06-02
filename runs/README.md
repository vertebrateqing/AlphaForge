# runs/

Pipeline run artifacts. Each run creates a subdirectory:

```
runs/{run_id}/
├── config.json     # RunConfig snapshot
├── stdout.log      # Full pipeline output
├── metrics.json    # { annualized_return, sharpe_ratio, ... }
└── report.md       # Monthly breakdown + holdings snapshot
```

`evolution_log.md` — maintained by the Claude alpha-research skill, tracks all iterations.
