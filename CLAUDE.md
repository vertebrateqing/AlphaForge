# AlphaForge

A股AI量化自动交易系统 —— 基于 Spec-Driven 与 Test-Driven 方法论构建。

## Project Overview

AlphaForge 是一个面向个人投资者的A股量化交易平台，覆盖"数据获取 → AI因子研究 → 策略回测 → 策略组合 → 实盘交易 → 可视化监控"全链路。系统以 Microsoft Qlib 为研究底座、RQAlpha 为回测引擎、vn.py 为实盘执行层，支持多策略并行运行与资金分配。

## Architecture

```
Frontend (Vue 3 + TypeScript + ECharts)
    ↕ REST + WebSocket
Backend API (FastAPI)
    ↕
┌──────────┬──────────┬──────────┬──────────┬──────────┐
│ Research │ Backtest │ Strategy │ Portfolio│ Live     │
│ (Qlib)   │ (RQAlpha)│ (自研)   │ (自研)   │ (vn.py)  │
└──────────┴──────────┴──────────┴──────────┴──────────┘
    ↕
Data Layer (AkShare + MongoDB + PostgreSQL + Redis)
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Research | Microsoft Qlib, PyTorch, XGBoost, LightGBM |
| Backtest | RQAlpha |
| Live Trading | vn.py (QMT/Ptrade via 预留接口) |
| Data | AkShare (free), Tushare (upgrade path), MongoDB, PostgreSQL, Redis |
| Backend | FastAPI, Celery, SQLAlchemy, Pydantic |
| Frontend | Vue 3, TypeScript, Pinia, ECharts, TradingView Charting Library |
| DevOps | Docker, Docker Compose, pytest, ruff, mypy |

## Development Methodology

### Spec-Driven Development (SDD)

Every feature, module, or API must begin with a written specification before any implementation code is written.

- **Location**: Place specs in `docs/specs/<module-name>/SPEC-<feature>.md`
- **Content**: Each spec must define:
  1. **Goal**: What problem this feature solves
  2. **Interface Contract**: Public APIs, function signatures, request/response schemas
  3. **Data Model**: Database tables, collections, or data structures
  4. **Behavior**: State transitions, error cases, edge cases
  5. **Dependencies**: Other modules or external services required
  6. **Test Strategy**: What tests must pass (unit, integration, e2e)
- **Gate**: No implementation PR is accepted without a reviewed spec. If a spec changes mid-implementation, update the spec document first.

### Test-Driven Development (TDD)

All production code is written to make a failing test pass.

- **Rule**: Red → Green → Refactor. Write the test first, watch it fail, write minimal code to pass, then refactor.
- **Coverage Target**: Backend logic ≥ 80%, critical paths (risk, trading execution) ≥ 90%
- **Test Categories**:
  - **Unit Tests**: `backend/tests/unit/` — single function/class, mocked dependencies
  - **Integration Tests**: `backend/tests/integration/` — module interactions, test database
  - **E2E Tests**: `backend/tests/e2e/` — full request flows via API client
- **Naming**: Test files mirror source structure. `app/services/strategy.py` → `tests/unit/services/test_strategy.py`
- **CI Gate**: All tests must pass before merge.

### Workflow

1. Write/update spec in `docs/specs/`
2. Write failing tests based on the spec
3. Implement code to pass tests
4. Refactor with tests green
5. Update design docs if architectural decisions changed

## Code Standards

- **Python**: PEP 8, type hints required on all public functions, `mypy --strict` for core modules
- **API Design**: RESTful with clear resource naming; WebSocket for real-time data push
- **Error Handling**: Use structured error responses (`{ "code": "ERROR_CODE", "message": "...", "detail": {...} }`)
- **Logging**: Structured JSON logging; never log sensitive data (account IDs, API tokens)
- **Security**: Input validation via Pydantic, no raw SQL, secrets in environment variables only

## Key Decisions

- **Qlib over pure Backtrader**: Enables AI/ML-driven factor research and AutoML pipelines. RQAlpha handles A-share-specific backtesting rules.
- **vn.py as execution layer only**: Not using vn.py's backtest engine to avoid coupling research and execution. vn.py handles broker adapters (QMT/Ptrade).
- **MongoDB for timeseries**: Market data is append-heavy and schema-flexible; MongoDB fits better than relational tables. PostgreSQL stores user config, strategy metadata, and trade records.
- **Celery for async tasks**: Backtests and model training are CPU/long-running; offload to Celery workers with Redis broker.

## Module Owners (TBD during dev)

| Module | Path | Notes |
|--------|------|-------|
| Data | `backend/app/data/` | AkShare adapters, data pipeline, cleaners |
| Research | `backend/app/research/` | Qlib integration, factor store, model training |
| Backtest | `backend/app/backtest/` | RQAlpha runner, result storage, performance metrics |
| Strategy | `backend/app/strategy/` | Strategy registry, parameter configs, signal generation |
| Portfolio | `backend/app/portfolio/` | Multi-strategy allocation, rebalancing, risk aggregation |
| Trading | `backend/app/trading/` | vn.py integration, paper trading, order management |
| Risk | `backend/app/risk/` | Position limits, stop-loss, blacklist, drawdown guards |
| API | `backend/app/api/` | FastAPI routers, auth, WebSocket endpoints |
| Frontend | `frontend/src/` | Vue 3 SPA, dashboard, chart components |

## Getting Started

1. Copy `.env.example` to `.env` and configure
2. `docker-compose up -d` to start infrastructure (MongoDB, PostgreSQL, Redis)
3. `cd backend && pip install -r requirements.txt`
4. `pytest` to verify setup
5. `cd frontend && npm install && npm run dev`

## Notes for Claude

- Always check `docs/specs/` before implementing any feature.
- Always write tests before or alongside implementation.
- Prefer explicit over implicit; prefer composition over inheritance.
- When in doubt, consult the spec. If the spec is silent, update it.

## Auto-Research Loop

The project includes a self-optimizing research loop in `scripts/`:

- `scripts/config.json` — **single source of truth** for all tunable parameters
- `scripts/loop_runner.py` — one complete iteration: data → train → backtest → metrics
- `scripts/loop_history.jsonl` — append-only record of every run

### Running the loop

```bash
# Single run
cd /Users/liqing/Study/LLM/AlphaForge
python3 scripts/loop_runner.py
# Exit 0 = improved (Claude commits), Exit 1 = not improved (Claude reverts config.json)

# Supervised loop (Claude drives)
/auto-research
```

### All tunable parameters (in config.json)

**`data`**
- `forward_days` (int, 1-20): prediction horizon in trading days

**`factors`** — each factor has:
- `weight` (float, 0.0-5.0): relative importance in factor score
- `direction` (+1/-1): whether higher value is better

Available factor names (40+, all computable from OHLCV):
- **Momentum**: `momentum_1d/5d/10d/20d/60d/120d`
- **Reversal**: `reversal_1d`, `reversal_5d`
- **Volatility**: `volatility_5d/20d/60d`, `downside_vol_20d`
- **RSI**: `rsi_6`, `rsi_14`, `rsi_26`
- **MACD**: `macd_signal`, `macd_hist`
- **Bollinger**: `bollinger_pct`, `bollinger_width`
- **ATR**: `atr_14`
- **MA ratios**: `price_to_ma5/10/20/60`, `ma5_to_ma20`, `ma20_to_ma60`
- **Volume**: `volume_ratio_5d/10d`, `turnover_proxy`, `volume_momentum`, `price_volume_corr`
- **Structure**: `high_low_range_5d/20d`, `close_to_high_20d`, `close_to_low_20d`, `gap_up`
- **Auto-mined composites**: `auto_log_momentum_20d`, `auto_rank_rsi_14`, `auto_mom_vol_ratio`, `auto_vol_trend`, `auto_price_accel`, `auto_volume_surprise`

**`auto_factor_mining`** (optional block in config.json):
- `enabled` (bool): when true, Step 2.5 computes IC for all factors and overwrites `factors` with top-N
- `top_n` (int, 8-20): how many factors to auto-select

**`model`**
- `type` ("lightgbm" | "xgboost"): model architecture
- `hybrid_alpha` (float, 0.0-1.0): weight of ML score vs factor score (0=pure factor, 1=pure ML)
- `hyperparams.n_estimators` (int, 50-500)
- `hyperparams.learning_rate` (float, 0.01-0.3)
- `hyperparams.max_depth` (int, 3-10)
- `hyperparams.num_leaves` (int, 15-127)
- `hyperparams.colsample_bytree` (float, 0.5-1.0)
- `hyperparams.subsample` (float, 0.5-1.0)
- `hyperparams.min_child_samples` (int, 5-50)

**`selection`**
- `top_n` (int, 5-20): number of stocks to select
- `weight_scheme` ("equal" | "score_proportional")
- `filter.min_price`, `filter.min_turnover_million`, `filter.max_recent_return_5d`

**`backtest`**
- `start_date`, `end_date`: backtest window
- `commission_rate` (float): transaction cost
- `slippage` (float): price impact

**`objective`**
- `score_formula`: Python expression using `sharpe_ratio`, `annualized_return`, `max_drawdown`
- `constraints.max_drawdown_floor`: minimum acceptable drawdown (e.g. -0.25)
- `constraints.min_annualized_return`: minimum acceptable annual return
