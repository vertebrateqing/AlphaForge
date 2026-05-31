# AlphaForge — Implementation Progress

> This document tracks the implementation progress of AlphaForge.
> Each phase is broken down into tasks with status: `pending`, `in_progress`, `completed`.

## Current Phase

Phase 0: Foundation

## Agent Assignments

| Agent | Responsibility | Status |
|-------|---------------|--------|
| Backend Agent | Backend project scaffold, Docker Compose, config system, FastAPI base | `in_progress` |
| Frontend Agent | Vue 3 project scaffold, base pages, routing, state management | `in_progress` |
| Research Agent | AI strategy research, Qlib best practices, strategy prototypes | `in_progress` |
| QA Agent | Code review, test coverage, spec compliance, final acceptance | `pending` |

---

## Phase 0: Foundation

- [ ] Backend Python project scaffold (FastAPI, pytest, ruff, mypy)
- [ ] Frontend Vue 3 project scaffold (Vite, TypeScript, Pinia)
- [ ] Docker Compose orchestration (MongoDB, PostgreSQL, Redis, API, Worker)
- [ ] `.env.example` and config loading module
- [ ] CI pipeline (GitHub Actions)
- [ ] Progress document initialized

## Phase 1: Data Layer

- [ ] Spec: `docs/specs/data/SPEC-data-pipeline.md`
- [ ] AkShare adapter (daily bars, instrument list, finance data)
- [ ] Data cleaning pipeline (adj factor, ST flag, suspend flag)
- [ ] MongoDB connection and repository pattern
- [ ] Local Parquet cache
- [ ] Daily after-hours data sync Celery task
- [ ] API: `GET /api/v1/market/bars/{symbol}`, `GET /api/v1/market/instruments`

## Phase 2: Backtest Engine

- [ ] Spec: `docs/specs/backtest/SPEC-backtest-engine.md`
- [ ] RQAlpha integration wrapper
- [ ] Base strategy interface
- [ ] Dual MA example strategy
- [ ] Backtest result analyzer (Sharpe, Max Drawdown, Win Rate)
- [ ] Backtest result persistence (MongoDB)
- [ ] Celery async backtest task
- [ ] Frontend: backtest config page, result viewer

## Phase 3: Strategy System

- [ ] Spec: `docs/specs/strategy/SPEC-strategy-system.md`
- [ ] Strategy registry (dynamic loading)
- [ ] Strategy parameter schema and validation
- [ ] Strategy CRUD API
- [ ] Parameter grid search optimizer
- [ ] Example strategies: RSI Reversal, Momentum Breakout
- [ ] Frontend: strategy list, editor, parameter optimizer

## Phase 4: Portfolio & Combination

- [ ] Spec: `docs/specs/portfolio/SPEC-portfolio-system.md`
- [ ] Portfolio config model (weights, params, rebalance freq)
- [ ] Capital allocation algorithms (equal weight, risk parity)
- [ ] Multi-strategy signal aggregation
- [ ] Portfolio backtest engine
- [ ] Portfolio parameter combination optimizer
- [ ] Frontend: portfolio builder, weight config, report

## Phase 5: Research & AI

- [ ] Spec: `docs/specs/research/SPEC-research-engine.md`
- [ ] Qlib data adapter (MongoDB -> Qlib format)
- [ ] Factor registration and computation framework
- [ ] Built-in price/volume and financial factors
- [ ] Model training pipeline (XGBoost/LightGBM)
- [ ] Experiment tracker
- [ ] Frontend: factor list, training task, experiment records

## Phase 6: Paper Trading

- [ ] Spec: `docs/specs/trading/SPEC-paper-trading.md`
- [ ] Paper exchange simulation engine
- [ ] Order management system (state machine)
- [ ] Position tracking and real-time NAV
- [ ] Risk engine v1 (position limits, blacklist, stop-loss)
- [ ] Scheduled task: signal scan -> risk check -> paper order
- [ ] WebSocket real-time push
- [ ] Frontend: trading panel, positions, real-time P&L

## Phase 7: Live Trading Foundation

- [ ] Spec: `docs/specs/trading/SPEC-live-trading.md`
- [ ] vn.py gateway wrapper
- [ ] QMT/Ptrade adapter placeholder
- [ ] Paper/live switching config
- [ ] Exception handling and reconnect logic
- [ ] Detailed trade logging

## Phase 8: Frontend Polish

- [ ] K-line + buy/sell markers (TradingView Chart)
- [ ] Return curve, drawdown chart, monthly return heatmap
- [ ] Trade flow and P&L analysis
- [ ] Strategy performance comparison radar chart
- [ ] Responsive layout and dark mode
- [ ] System settings page
