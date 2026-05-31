# AlphaForge — Development Roadmap

## Phase 0: Foundation (Week 1)
**Goal**: 项目脚手架、开发环境、CI/CD基础

- [ ] 完善 `CLAUDE.md`, `DESIGN.md`, 各模块 `SPEC.md`
- [ ] 初始化 `backend/` Python项目结构 (FastAPI, pytest, ruff, mypy)
- [ ] 初始化 `frontend/` Vue 3项目 (Vite, TypeScript, Pinia)
- [ ] Docker Compose编排 (MongoDB, PostgreSQL, Redis)
- [ ] 编写GitHub Actions CI (lint, type-check, test)
- [ ] 编写 `.env.example` 和配置加载模块

**Deliverable**: `docker-compose up` 一键启动完整开发环境

---

## Phase 1: Data Layer (Week 2)
**Goal**: A股数据获取、清洗、存储管道

- [ ] **Spec**: `docs/specs/data/SPEC-data-pipeline.md`
- [ ] AkShare适配器封装 (日线、股票列表、财务数据)
- [ ] 数据清洗管道 (复权、停牌标记、ST标记)
- [ ] MongoDB连接层与Repository模式
- [ ] 本地Parquet缓存机制
- [ ] 每日盘后数据同步Celery Task
- [ ] API: `GET /api/v1/market/bars/{symbol}`, `GET /api/v1/market/instruments`

**Deliverable**: 可通过API查询任意A股历史K线数据

---

## Phase 2: Backtest Engine (Week 3-4)
**Goal**: 单策略回测能力

- [ ] **Spec**: `docs/specs/backtest/SPEC-backtest-engine.md`
- [ ] RQAlpha集成封装 (运行器、配置注入)
- [ ] 策略接口定义 (`BaseStrategy`)
- [ ] 内置示例策略：双均线 (Dual MA)
- [ ] 回测结果分析器 (Sharpe, Max Drawdown, Win Rate, 收益曲线)
- [ ] 回测结果持久化 (MongoDB)
- [ ] Celery异步回测任务
- [ ] 前端：回测配置页面、结果展示页面（收益曲线+指标卡片）

**Deliverable**: 用户可在前端配置双均线参数、运行回测、查看结果

---

## Phase 3: Strategy System (Week 5)
**Goal**: 策略注册、管理、参数优化

- [ ] **Spec**: `docs/specs/strategy/SPEC-strategy-system.md`
- [ ] 策略注册中心 (动态加载Python策略类)
- [ ] 策略参数Schema定义与验证
- [ ] 策略CRUD API
- [ ] 参数网格搜索优化器
- [ ] 新增示例策略：RSI反转、动量突破
- [ ] 前端：策略列表、策略编辑器、参数优化页面

**Deliverable**: 可注册多策略、优化参数、对比不同参数回测结果

---

## Phase 4: Portfolio & Combination (Week 6-7)
**Goal**: 多策略组合、资金分配、组合回测

- [ ] **Spec**: `docs/specs/portfolio/SPEC-portfolio-system.md`
- [ ] 组合配置模型 (策略权重、参数、再平衡频率)
- [ ] 资金分配算法 (等权重、风险平价)
- [ ] 多策略信号聚合与冲突解决
- [ ] 组合回测引擎 (各策略独立回测 + 组合级绩效)
- [ ] 组合参数组合优化 (遍历最优整体配置)
- [ ] 前端：组合构建器、权重配置、组合回测报告

**Deliverable**: 可创建多策略组合、分配资金、运行组合级回测

---

## Phase 5: Research & AI (Week 8-9)
**Goal**: Qlib集成、因子研究、模型训练

- [ ] **Spec**: `docs/specs/research/SPEC-research-engine.md`
- [ ] Qlib数据适配器 (MongoDB → Qlib格式)
- [ ] 因子注册与计算框架
- [ ] 内置价量因子 + 财务因子
- [ ] 模型训练管道 (XGBoost/LightGBM)
- [ ] 实验追踪 (超参数、指标、模型文件)
- [ ] 前端：因子列表、训练任务提交、实验记录对比

**Deliverable**: 可在Research页面训练AI模型，生成预测信号

---

## Phase 6: Paper Trading (Week 10)
**Goal**: 模拟盘交易

- [ ] **Spec**: `docs/specs/trading/SPEC-paper-trading.md`
- [ ] Paper Exchange模拟成交引擎
- [ ] 订单管理系统 (生命周期状态机)
- [ ] 持仓跟踪与实时净值计算
- [ ] 风控引擎 v1 (仓位限制、黑名单、止损)
- [ ] 定时任务：策略信号扫描 → 风控检查 → 模拟下单
- [ ] WebSocket实时推送 (持仓、订单、净值)
- [ ] 前端：交易面板、持仓明细、实时盈亏

**Deliverable**: 组合可在模拟盘自动运行，前端实时展示

---

## Phase 7: Live Trading Foundation (Week 11)
**Goal**: 实盘接口预留、vn.py集成

- [ ] **Spec**: `docs/specs/trading/SPEC-live-trading.md`
- [ ] vn.py网关封装 (抽象交易接口)
- [ ] QMT/Ptrade适配器预留 (待用户开通后接入)
- [ ] 实盘/模拟盘切换配置
- [ ] 异常处理与断线重连机制
- [ ] 交易日志详细记录

**Deliverable**: 系统具备实盘交易能力，等待券商接口开通即可激活

---

## Phase 8: Frontend Polish (Week 12)
**Goal**: 完善可视化、用户体验

- [ ] K线图 + 买卖点标注 (TradingView Chart)
- [ ] 收益曲线、回撤图、月度收益热力图
- [ ] 交易流水与盈亏分析
- [ ] 策略绩效对比雷达图
- [ ] 响应式布局与深色模式
- [ ] 系统设置页面 (数据源、风控阈值、接口配置)

**Deliverable**: 完整、美观、交互流畅的前端面板

---

## Phase 9: Advanced Features (Future)
- [ ] RD-Agent 自动因子挖掘管道
- [ ] 深度学习模型 (LSTM, Transformer时序预测)
- [ ] 更多资金分配算法 (Black-Litterman, 均值方差优化)
- [ ] 多账户支持
- [ ] 交易报表导出 (PDF/Excel)
- [ ] 通知系统 (飞书/钉钉/企业微信机器人)

---

## Milestones Summary

| Phase | Milestone | Est. Duration |
|-------|-----------|---------------|
| 0 | 开发环境就绪 | 1 week |
| 1 | 数据API可用 | 1 week |
| 2 | 单策略回测跑通 | 2 weeks |
| 3 | 策略系统完善 | 1 week |
| 4 | 组合回测可用 | 2 weeks |
| 5 | AI研究能力 | 2 weeks |
| 6 | 模拟盘运行 | 1 week |
| 7 | 实盘接口就绪 | 1 week |
| 8 | 前端完善 | 1 week |
| **Total** | **MVP完整系统** | **~12 weeks** |
