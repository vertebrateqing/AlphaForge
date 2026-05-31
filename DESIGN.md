# AlphaForge — Design Document

## 1. Context

AlphaForge 是一个面向个人投资者的A股量化自动交易系统。用户具备机器学习背景，希望系统支持AI因子自动挖掘（未来接入 RD-Agent），并覆盖回测、多策略组合、实盘交易和前端可视化全链路。初期使用完全免费数据源（AkShare），实盘接口预留（目标 QMT/Ptrade，最低门槛约10万元）。

## 2. Goals

- **G1**: 支持A股历史数据获取、清洗与持久化存储
- **G2**: 支持基于 Qlib 的AI因子研究与模型训练
- **G3**: 支持基于 RQAlpha 的策略回测与绩效分析
- **G4**: 支持多策略并行运行、参数优化与资金分配
- **G5**: 支持模拟盘与实盘交易（预留 QMT/Ptrade 接口）
- **G6**: 提供前端可视化面板（收益曲线、K线、持仓、策略配置等）
- **G7**: 具备完善的风控体系（止损、仓位限制、黑名单）

## 3. Non-Goals

- 不支持美股、港股、加密货币等其他市场
- 不追求高频交易（目标为中低频策略，分钟级/日级）
- 不替代券商交易软件（通过接口对接，而非直接连交易所）
- 不提供社交/跟单功能

## 4. System Architecture

### 4.1 分层架构

```
┌──────────────────────────────────────────────────────────────┐
│ Presentation Layer                                            │
│ Vue 3 SPA — Dashboard, Charts, Strategy Config, Trade Log    │
├──────────────────────────────────────────────────────────────┤
│ API Gateway Layer                                             │
│ FastAPI — RESTful API + WebSocket for real-time push         │
│ Auth (JWT), Rate Limiting, Request Validation (Pydantic)     │
├──────────────────────────────────────────────────────────────┤
│ Service Layer                                                 │
│ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐         │
│ │ Research │ │ Backtest │ │ Portfolio│ │ Trading  │         │
│ │ Service  │ │ Service  │ │ Service  │ │ Service  │         │
│ └──────────┘ └──────────┘ └──────────┘ └──────────┘         │
│ ┌──────────┐ ┌──────────┐ ┌──────────┐                      │
│ │ Strategy │ │ Risk     │ │ Data     │                      │
│ │ Service  │ │ Service  │ │ Service  │                      │
│ └──────────┘ └──────────┘ └──────────┘                      │
├──────────────────────────────────────────────────────────────┤
│ Engine Layer                                                  │
│ Qlib (Research) │ RQAlpha (Backtest) │ vn.py (Execution)    │
├──────────────────────────────────────────────────────────────┤
│ Infrastructure Layer                                          │
│ Celery (Task Queue) │ Redis (Cache/Broker) │ Event Bus       │
├──────────────────────────────────────────────────────────────┤
│ Data Layer                                                    │
│ AkShare/Tushare │ MongoDB │ PostgreSQL │ Local File Cache   │
└──────────────────────────────────────────────────────────────┘
```

### 4.2 数据流

**Backtest Flow:**
```
User Config → API → Strategy Service → Data Service (fetch/cached)
                                    ↓
                              Backtest Service → RQAlpha Engine
                                    ↓
                              Result Store (MongoDB)
                                    ↓
                              API Response / WebSocket Push
```

**Live Trading Flow:**
```
Strategy Signal → Portfolio Service (allocation)
                        ↓
                Risk Service (checks)
                        ↓
                Trading Service → vn.py → QMT/Ptrade
                        ↓
                Order Status → PostgreSQL → WebSocket → Frontend
```

## 5. Module Design

### 5.1 Data Module (`backend/app/data/`)

**Responsibility**: A股数据获取、清洗、标准化、存储。

**Adapters**:
- `akshare_adapter.py`: AkShare免费数据源封装（日线、分钟线、财务数据、股票列表）
- `tushare_adapter.py`: Tushare Pro接口预留（未来升级）
- `cache_manager.py`: 本地文件缓存（Parquet格式），减少重复请求

**Data Pipeline**:
1. `fetch_daily_bars(symbols, start, end)` → 原始数据
2. `clean(data)` → 处理停牌、ST、涨跌停标记、复权
3. `normalize(data)` → 统一列名、日期格式、symbol格式
4. `store(data, target)` → 写入MongoDB或本地缓存

**Database Schema (MongoDB)**:
- Collection: `daily_bars` — `{symbol, date, open, high, low, close, volume, amount, adj_factor, is_st, is_suspend}`
- Collection: `minute_bars` — 同上 + `{time}`
- Collection: `instruments` — `{symbol, name, list_date, delist_date, exchange, industry}`
- Collection: `finance` — `{symbol, date, ...财务指标}`

### 5.2 Research Module (`backend/app/research/`)

**Responsibility**: 因子挖掘、特征工程、AI模型训练。

**Components**:
- `qlib_integration.py`: Qlib数据提供者适配器，将MongoDB数据转为Qlib格式
- `factor_store.py`: 因子注册、计算、存储。支持自定义因子和Qlib内置因子
- `model_trainer.py`: 训练任务封装。支持XGBoost、LightGBM、LSTM、Transformer
- `experiment_tracker.py`: 实验记录（超参数、指标、模型文件路径）

**Factor Types**:
- 价量因子：均线、MACD、RSI、布林带
- 财务因子：PE、PB、ROE、营收增长率
- 自定义因子：用户通过Python函数注册

**Future**: RD-Agent 自动因子挖掘管道（Phase 4）

### 5.3 Backtest Module (`backend/app/backtest/`)

**Responsibility**: 策略历史回测执行与结果分析。

**Components**:
- `rqalpha_runner.py`: RQAlpha回测引擎封装，处理A股规则（T+1、涨跌停）
- `strategy_loader.py`: 加载用户策略文件（Python类）
- `result_analyzer.py`: 回测结果分析（收益曲线、Sharpe、Max Drawdown、Win Rate）
- `report_generator.py`: 生成回测报告（JSON + 图表数据）

**RQAlpha Integration**:
- AlphaForge策略类继承RQAlpha的 `Strategy` 基类
- 通过配置注入初始资金、手续费率、滑点模型
- 回测结果序列化到MongoDB `backtest_results` collection

### 5.4 Strategy Module (`backend/app/strategy/`)

**Responsibility**: 策略生命周期管理（注册、配置、启停、信号生成）。

**Components**:
- `registry.py`: 策略注册中心。支持规则型策略（Python类）和AI型策略（模型+推理逻辑）
- `config_schema.py`: 策略参数Pydantic模型（均线周期、仓位比例等）
- `signal_generator.py`: 根据策略逻辑生成买卖信号
- `parameter_optimizer.py`: 参数网格搜索、遗传算法优化

**Strategy Interface**:
```python
class BaseStrategy(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def on_bar(self, context, bar) -> Signal | None: ...

    @abstractmethod
    def get_params(self) -> dict: ...
```

### 5.5 Portfolio Module (`backend/app/portfolio/`)

**Responsibility**: 多策略资金管理、组合构建、再平衡。

**Components**:
- `allocator.py`: 资金分配算法（等权重、风险平价、目标波动率）
- `combiner.py`: 多策略信号聚合（冲突解决、优先级）
- `rebalancer.py`: 定期再平衡触发器
- `optimizer.py`: 组合参数优化（遍历各策略参数组合，寻找最优整体表现）

**Portfolio Config**:
```json
{
  "name": "保守组合",
  "strategies": [
    {"strategy_id": "dual_ma", "weight": 0.4, "params": {"fast": 5, "slow": 20}},
    {"strategy_id": "rsi_reversal", "weight": 0.3, "params": {"period": 14, "threshold": 30}},
    {"strategy_id": "ai_factor", "weight": 0.3, "params": {"model_id": "model_001"}}
  ],
  "rebalance_freq": "1d",
  "max_drawdown_limit": 0.15
}
```

### 5.6 Trading Module (`backend/app/trading/`)

**Responsibility**: 交易执行、订单管理、账户同步。

**Modes**:
- **Paper Trading**: 模拟成交，基于当前价格+滑点模型
- **Live Trading**: 通过vn.py对接QMT/Ptrade

**Components**:
- `vnpy_gateway.py`: vn.py网关封装
- `order_manager.py`: 订单生命周期（创建、提交、部分成交、全成交、撤单）
- `position_tracker.py`: 实时持仓跟踪
- `paper_exchange.py`: 模拟交易所（用于Paper Trading）

**Order State Machine**:
```
CREATED → SUBMITTED → PARTIAL_FILLED → FILLED
                    → REJECTED
                    → CANCELLED
```

### 5.7 Risk Module (`backend/app/risk/`)

**Responsibility**: 交易前/中/后风控。

**Rules**:
- **Position Limit**: 单票仓位不超过总资金的X%
- **Stop Loss**: 单笔亏损超过Y%自动止损
- **Drawdown Guard**: 组合回撤超过Z%暂停开仓
- **Blacklist**: 禁止交易ST、停牌、用户自定义黑名单
- **Daily Loss Limit**: 单日亏损超过限额停止交易

**Execution**: Risk Service在Trading Service下单前执行检查，不通过则拒绝并记录。

### 5.8 API Module (`backend/app/api/`)

**Responsibility**: HTTP API和WebSocket接口。

**REST Endpoints** (v1):
- `POST /api/v1/auth/login` — JWT登录
- `GET /api/v1/market/bars/{symbol}` — 获取K线数据
- `POST /api/v1/backtest/run` — 提交回测任务（返回task_id）
- `GET /api/v1/backtest/results/{task_id}` — 获取回测结果
- `GET /api/v1/strategies` — 策略列表
- `POST /api/v1/strategies` — 注册新策略
- `GET /api/v1/portfolios` — 组合列表
- `POST /api/v1/portfolios` — 创建组合
- `POST /api/v1/portfolios/{id}/backtest` — 组合回测
- `POST /api/v1/trading/orders` — 下单（Paper/Live）
- `GET /api/v1/trading/positions` — 当前持仓
- `GET /api/v1/trading/orders` — 订单历史
- `GET /api/v1/research/factors` — 因子列表
- `POST /api/v1/research/train` — 提交模型训练任务

**WebSocket Events**:
- `market.tick` — 实时行情推送（模拟盘/实盘）
- `trade.fill` — 成交回报
- `portfolio.update` — 组合净值更新
- `task.progress` — 回测/训练任务进度

## 6. Database Design

### 6.1 PostgreSQL (关系型数据)

**users**: `{id, username, password_hash, created_at}`

**strategies**: `{id, name, type, code_path, params_schema, description, created_at, updated_at}`

**portfolios**: `{id, name, config_json, status, created_at, updated_at}`

**orders**: `{id, portfolio_id, symbol, side, quantity, price, order_type, status, filled_qty, avg_price, external_id, created_at, updated_at}`

**positions**: `{id, portfolio_id, symbol, quantity, avg_cost, market_price, unrealized_pnl, updated_at}`

**trades**: `{id, order_id, symbol, side, quantity, price, amount, trade_time}`

**backtest_runs**: `{id, portfolio_id, strategy_id, status, params, start_date, end_date, metrics_json, result_path, created_at, completed_at}`

### 6.2 MongoDB (时序/文档数据)

**daily_bars**: Timeseries collection on `(symbol, date)`

**minute_bars**: Timeseries collection on `(symbol, datetime)`

**backtest_results**: `{run_id, daily_returns, positions_history, trades_history, metrics, created_at}`

**research_experiments**: `{experiment_id, model_type, hyperparams, metrics, model_path, created_at}`

## 7. Frontend Design

### 7.1 Page Structure

- `/dashboard` — 总览面板（账户净值、今日盈亏、持仓概览）
- `/market` — 行情浏览（股票搜索、K线图、技术指标叠加）
- `/backtest` — 回测中心（策略选择、参数配置、回测运行、结果查看）
- `/portfolio` — 组合管理（创建组合、策略权重配置、组合回测、组合启停）
- `/research` — 研究中心（因子列表、模型训练任务、实验记录）
- `/trading` — 交易面板（持仓明细、订单列表、下单、交易日志）
- `/settings` — 系统设置（数据源配置、风控参数、账户接口配置）

### 7.2 Component Library

- 基于 Element Plus / Ant Design Vue
- 图表：ECharts（收益曲线、净值曲线）、TradingView Lightweight Charts（K线图）
- 状态管理：Pinia
- API客户端：Axios + 自动生成的OpenAPI客户端

## 8. Task Scheduling

使用 Celery + Redis 处理异步任务：

- **Backtest Task**: 长时CPU密集型，单任务单worker
- **Model Training Task**: GPU可选，支持训练进度上报
- **Data Sync Task**: 每日盘后自动拉取数据并更新
- **Portfolio Rebalance Task**: 按配置频率触发组合再平衡

## 9. Deployment

**Development**: Docker Compose (`docker-compose.yml`)
- `api`: FastAPI服务
- `worker`: Celery worker
- `mongodb`: MongoDB 6.0+
- `postgres`: PostgreSQL 15+
- `redis`: Redis 7+
- `frontend`: Nginx serving built SPA

**Production**: 单机Docker Compose即可满足个人量化需求。未来可扩展为K8s。

## 10. Security Considerations

- API认证：JWT with refresh token
- 密码：bcrypt哈希
- 交易接口凭证：存储于环境变量或加密配置，绝不入代码库
- 通信：生产环境强制HTTPS/WSS
- 风控：所有下单经过Risk Service，不绕过
