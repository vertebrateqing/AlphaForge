# SPEC — Factor Validation System

**Module**: `backend/app/validation/`  
**Goal**: Quantitatively validate factor and model selection effectiveness via IC analysis, quintile (layered) backtesting, and benchmark comparison.

**Status**: Draft  
**Owner**: Research Agent  
**Last Updated**: 2026-05-31

---

## 1. Goal

Validate that a factor or ML model actually predicts future returns **before** committing it to live selection. Three complementary methods:

1. **IC Analysis**: Statistical test — does the factor correlate with forward returns across time?
2. **Quintile Backtest**: Economic test — does ranking by the factor produce monotonically increasing group returns?
3. **Benchmark Comparison**: Practical test — does the top-group strategy beat the CSI300/CSI500 index?

**Non-Goals**:
- Full transaction-cost simulation (handled by BacktestEngine).
- Walk-forward optimisation (handled by ModelTrainer).

---

## 2. Interface Contract

### 2.1 Public Classes

#### `ICAnalyzer`

```python
class ICAnalyzer:
    """Compute rolling Information Coefficient for a factor or model."""

    def compute(
        self,
        factor_values: pd.Series,     # index = date, values = factor score
        forward_returns: pd.Series,   # index = date, values = N-day fwd return
        method: Literal["pearson", "spearman"] = "spearman",
    ) -> ICReport:
        """Compute IC time series and summary statistics.

        Returns:
            ICReport with ic_series, ic_mean, ic_std, icir,
            positive_ratio, t_stat, p_value.
        """
```

#### `QuintileBacktester`

```python
class QuintileBacktester:
    """Layered backtest: split universe into N groups by score, track returns."""

    def run(
        self,
        scores: pd.DataFrame,        # columns=symbols, index=dates
        returns: pd.DataFrame,        # columns=symbols, index=dates (fwd returns)
        n_groups: int = 5,
        rebalance_freq: Literal["daily", "weekly", "monthly"] = "monthly",
        benchmark_returns: pd.Series | None = None,  # CSI300 daily returns
    ) -> QuintileResult:
        """Run layered backtest.

        For each rebalance date:
          1. Rank stocks by score into n_groups groups.
          2. Hold each group equal-weighted until next rebalance.
          3. Record group cumulative return.

        Returns:
            QuintileResult with per-group NAV curves, spread (G1-GN),
            and monotonicity score.
        """
```

#### `BenchmarkComparator`

```python
class BenchmarkComparator:
    """Compare strategy returns against a market benchmark."""

    def compare(
        self,
        strategy_returns: pd.Series,   # daily returns of top group
        benchmark_returns: pd.Series,  # daily returns of benchmark index
    ) -> BenchmarkReport:
        """Compute excess return, tracking error, information ratio, beta, alpha.

        Returns:
            BenchmarkReport with annualized metrics and daily excess return series.
        """
```

#### `FactorValidator`

```python
class FactorValidator:
    """Orchestrates all three validation methods for a factor or experiment."""

    async def validate(
        self,
        factor_name: str | None,       # for factor mode
        experiment_id: str | None,     # for ML model mode
        universe: list[str],
        start_date: str,
        end_date: str,
        forward_days: int = 5,
        benchmark: Literal["csi300", "csi500", "equal_weight"] = "equal_weight",
    ) -> ValidationReport:
        """Run full validation suite and return combined report."""
```

### 2.2 Data Transfer Objects

```python
class ICReport(BaseModel):
    factor_name: str
    method: str                    # "pearson" or "spearman"
    ic_series: list[dict]          # [{date, ic}]
    ic_mean: float
    ic_std: float
    icir: float                    # ic_mean / ic_std
    positive_ratio: float          # fraction of dates where IC > 0
    t_stat: float                  # t-test statistic
    p_value: float                 # two-tailed p-value
    verdict: Literal["strong", "moderate", "weak", "invalid"]

class GroupStats(BaseModel):
    group: int                     # 1 = top, N = bottom
    annualized_return: float
    sharpe_ratio: float
    max_drawdown: float
    nav_series: list[dict]         # [{date, nav}]

class QuintileResult(BaseModel):
    factor_name: str
    n_groups: int
    groups: list[GroupStats]
    spread_return: float           # group1 - groupN annualized
    long_short_sharpe: float       # Sharpe of (group1 - groupN) portfolio
    monotonicity_score: float      # Spearman corr(rank, return): 1=perfect
    verdict: Literal["strong", "moderate", "weak", "invalid"]

class BenchmarkReport(BaseModel):
    annualized_excess_return: float
    tracking_error: float
    information_ratio: float       # excess_return / tracking_error
    beta: float
    alpha: float                   # Jensen's alpha
    excess_return_series: list[dict]   # [{date, excess}]
    verdict: Literal["strong", "moderate", "weak", "invalid"]

class ValidationReport(BaseModel):
    factor_name: str | None
    experiment_id: str | None
    universe: list[str]
    start_date: str
    end_date: str
    forward_days: int
    ic_report: ICReport
    quintile_result: QuintileResult
    benchmark_report: BenchmarkReport
    overall_verdict: Literal["strong", "moderate", "weak", "invalid"]
    created_at: datetime
```

---

## 3. Data Model

### 3.1 MongoDB Collection: `validation_reports`

```json
{
  "_id": ObjectId,
  "report_id": "uuid-v4",
  "factor_name": "momentum_20d",
  "experiment_id": null,
  "universe": ["600519", "000001", ...],
  "start_date": "2022-01-01",
  "end_date": "2024-12-31",
  "forward_days": 5,
  "ic_report": {
    "ic_mean": 0.048,
    "icir": 0.41,
    "positive_ratio": 0.62,
    "verdict": "moderate"
  },
  "quintile_result": {
    "spread_return": 0.23,
    "monotonicity_score": 0.92,
    "verdict": "strong"
  },
  "benchmark_report": {
    "annualized_excess_return": 0.087,
    "information_ratio": 0.61,
    "verdict": "moderate"
  },
  "overall_verdict": "moderate",
  "created_at": ISODate
}
```

---

## 4. Behavior

### 4.1 IC Verdict Thresholds

| Metric | strong | moderate | weak | invalid |
|--------|--------|----------|------|---------|
| \|IC mean\| | > 0.05 | 0.03–0.05 | 0.01–0.03 | < 0.01 |
| ICIR | > 0.5 | 0.3–0.5 | 0.1–0.3 | < 0.1 |
| Positive ratio | > 0.6 | 0.55–0.6 | 0.5–0.55 | < 0.5 |
| p-value | < 0.01 | 0.01–0.05 | 0.05–0.1 | > 0.1 |

Overall IC verdict = weakest of the four sub-verdicts.

### 4.2 Quintile Verdict Thresholds

| Metric | strong | moderate | weak | invalid |
|--------|--------|----------|------|---------|
| Spread return (annualized) | > 20% | 10–20% | 5–10% | < 5% |
| Long-short Sharpe | > 1.0 | 0.5–1.0 | 0.2–0.5 | < 0.2 |
| Monotonicity score | > 0.9 | 0.7–0.9 | 0.4–0.7 | < 0.4 |

### 4.3 Overall Verdict

```
overall = min(ic_verdict, quintile_verdict, benchmark_verdict)
```

where verdict severity order: strong > moderate > weak > invalid.

### 4.4 Cross-sectional IC Computation

For a universe of M stocks on date t:
```
IC_t = spearmanr(
    [factor_value(s, t) for s in universe],
    [forward_return(s, t, t+N) for s in universe]
)
```
Requires at least 10 stocks with valid data on date t; otherwise skip date.

### 4.5 Quintile Rebalancing

- **Monthly**: rebalance on first trading day of each month.
- **Weekly**: rebalance on first trading day of each week.
- **Daily**: rebalance every day (high turnover, theoretical only).
- Groups are 0-commission by default (this is the "ideal" layer test).
- Transaction-cost-aware version uses BacktestEngine (separate flow).

---

## 5. API Endpoints

```
POST /api/v1/validation/run
  Body: { factor_name?, experiment_id?, universe, start_date, end_date,
          forward_days, benchmark }
  Response: { report_id, status: "pending" }   # async task

GET  /api/v1/validation/{report_id}
  Response: ValidationReport (full)

GET  /api/v1/validation/
  Response: list[ValidationReport summary]    # recent reports

POST /api/v1/validation/compare
  Body: { report_ids: [id1, id2, ...] }
  Response: { reports: [...], ranking: [...] }  # sorted by overall_verdict
```

---

## 6. Frontend

New tab in **Research.vue**: **"因子验证"**

```
[Submit Form]
  Factor: [dropdown]  or  Experiment: [dropdown]
  Universe: CSI300 / CSI500 / custom symbols
  Date range: [start] ~ [end]
  Forward days: [5]
  [开始验证] button

[Results Panel]  (shown after completion)
  ┌──────────────────────────────────────────┐
  │  IC分析     ICIR: 0.41  正IC占比: 62%    │
  │  [IC时序折线图]                            │
  ├──────────────────────────────────────────┤
  │  分层回测   单调性: 0.92  多空Sharpe: 0.8 │
  │  [5组累计净值曲线（不同颜色）]              │
  │  [柱状图：各组年化收益]                    │
  ├──────────────────────────────────────────┤
  │  基准对比   超额收益: +8.7%  IR: 0.61    │
  │  [超额收益累计曲线 vs 基准]               │
  └──────────────────────────────────────────┘
  综合评级：⭐⭐⭐ moderate
```

---

## 7. Test Strategy

### Unit Tests (`tests/unit/validation/`)

| Test | Description |
|------|-------------|
| `test_ic_analyzer.py` | IC computation with synthetic factor/return series; t-stat; verdict thresholds |
| `test_quintile_backtester.py` | 5-group split; monotonicity score; spread return |
| `test_benchmark_comparator.py` | Alpha/beta calculation; information ratio |
| `test_factor_validator.py` | Full orchestration with mocked sub-components |

### E2E Tests (`tests/e2e/`)

| Test | Description |
|------|-------------|
| `test_validation_api.py` | POST /validation/run → task; GET /validation/{id} → report |

### Coverage Targets
- ICAnalyzer: ≥ 90%
- QuintileBacktester: ≥ 85%
- BenchmarkComparator: ≥ 85%
