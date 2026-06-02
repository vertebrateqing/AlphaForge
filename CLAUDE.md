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

The project includes a self-optimizing evolutionary research loop built on Qlib:

- `runs/current/config.json` — active run configuration (written before each run)
- `runs/{run_id}/` — artifacts for each completed run: `config.json`, `metrics.json`, `report.md`, `stdout.log`
- `runs/evolution_log.md` — human-readable record of every run and the current best config

### Running the loop

```bash
# Single run
cd /Users/liqing/Study/LLM/AlphaForge
MLFLOW_ALLOW_FILE_STORE=true python scripts/run.py --config runs/current/config.json

# Supervised evolutionary loop (Claude drives)
/alpha-research
```

### RunConfig fields (runs/current/config.json)

| Field | Type | Description |
|-------|------|-------------|
| `run_id` | string | `YYYYMMDDTHHMMSSZ_iterN` |
| `phase` | string | `original`, `mutation`, or `crossover` |
| `hypothesis` | string | One-line description of what is being tested |
| `universe` | string | `csi300` |
| `train_start` | date | Training window start (e.g. `"2018-01-01"`) |
| `train_end` | date | Fixed: `"2023-11-30"` |
| `valid_start` | date | Fixed: `"2023-12-01"` |
| `valid_end` | date | Fixed: `"2024-05-31"` |
| `test_start` | date | Fixed: `"2024-12-01"` |
| `test_end` | date | Fixed: `"2025-05-31"` |
| `topk` | int | Number of stocks to hold (5–50) |
| `n_drop` | int | Max stocks replaced per rebalance (1–10) |
| `label_expr` | string | Qlib label expression (prediction target) |
| `account` | int | Initial capital (default 10,000,000) |
| `model_params` | object | LightGBM hyperparameters |

### Tunable search dimensions

- **topk**: 5, 8, 10, 12, 15, 20, 25, 30, 50
- **n_drop**: 1, 2, 3, 4, 5, 7, 10
- **learning_rate**: 0.01, 0.03, 0.05, 0.07, 0.1
- **n_estimators**: 200, 500, 800, 1000, 1500
- **label_expr**: 2d / 5d / 10d forward return
- **train_start**: 2016, 2017, 2018, 2019, 2020

### Factors

All factors are Qlib Alpha158 (158 price/volume features). No manual factor engineering required — the pipeline uses Alpha158 directly.

### Model

Qlib `LGBModel` (LightGBM). Strategy: `TopkDropoutStrategy` with T+1 rules, `deal_price="open"`.
