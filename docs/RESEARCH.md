# AlphaForge Research Report — A-Share AI Quantitative Strategies (2025-2026)

**Date**: 2026-05-31  
**Scope**: A-share AI quant strategy landscape, Qlib integration patterns, example strategy designs  
**Sources**: All web sources cited as markdown links.

---

## 1. A-Share AI Quant Strategy Landscape

### 1.1 Model Selection: XGBoost / LightGBM vs Neural Networks

For A-share stock selection and ranking in 2025, **tree-based gradient boosting models remain the dominant workhorse**, with deep learning serving best as a supplementary component in hybrid architectures.

#### LightGBM — Primary Recommendation

- A 2025 study on LightGBM in the Chinese stock market found **monthly out-of-sample R² of 2.13%** (vs. OLS's 0.95%), with strategy returns of **2.63% monthly and Sharpe ratio 1.77** [Application of LightGBM in the Chinese stock market](https://dl.acm.org/doi/full/10.1145/3727353.3727490).
- **Liquidity and volatility features are the most predictive** in A-shares — abnormal turnover rates, trading volume, and price volatility dominate [Regime-Aware LightGBM for Stock Market Forecasting](https://www.mdpi.com/2079-9292/15/6/1334).
- LightGBM advantages over XGBoost: faster training, lower memory, histogram-based splits, and **+18% Sharpe ratio improvement** in head-to-head A-share benchmarks [XGBoost vs LightGBM: 2026 Comparison](https://www.bohrium.com/en/blog/tutorials/xgboost-vs-lightgbm/).

#### XGBoost — Risk-Return Balanced Use Case

- **Optimal Weight XGBoost (OW-XGBoost)** uses multi-objective optimization to simultaneously balance returns, Sharpe ratio, max drawdown, and excess return [Predicting Chinese stock market using XGBoost](https://pmc.ncbi.nlm.nih.gov/articles/PMC10936758/).
- Best when **drawdown control is critical** rather than raw return maximization.
- A 2025 ACM study confirmed XGBoost-based multi-factor stock selection models are effective for rotational trading in A-shares [XGBoost-Based Multi-Factor Stock Selection Model](https://dl.acm.org/doi/fullHtml/10.1145/3606843.3606862).

#### Neural Networks (LSTM, Transformer) — Supplementary Role

- Deep learning models do **not consistently outperform** tree-based methods on tabular financial datasets in Qlib benchmarks [Qlib Benchmarks](https://github.com/microsoft/qlib/tree/main/examples/benchmarks).
- Best used in **hybrid architectures**:
  - **AttCLX**: ARIMA + Attention-CNN + LSTM + XGBoost ensemble
  - **LSTM-XGBoost**: LSTM captures temporal dependencies, XGBoost handles feature selection
- Standalone LSTM achieved only **17.11% return** vs. SVM's **138.68%** in a 2025 A-share multi-objective study [A-Share Quantitative Investment Strategy](https://dl.acm.org/doi/10.1145/3745238.3745386).

**2025 Recommended Model Tiering:**

| Tier | Model | Best For |
|------|-------|----------|
| 1 (Primary) | LightGBM | A-share return prediction, monthly rebalancing |
| 2 (Secondary) | XGBoost (OW variant) | Risk-return balanced portfolios |
| 3 (Supplementary) | LSTM/Transformer | Temporal dependency capture in hybrid ensembles |

### 1.2 Typical Feature Sets (Factors)

A-share quant models typically use **50-360 factors** across these categories:

#### Price-Volume (Technical) Factors
- Moving averages (5, 10, 20, 60-day)
- MACD, RSI, Bollinger Bands
- Momentum indicators (momentum line, average deviation)
- Turnover rate, abnormal volume
- Volatility measures (ATR, standard deviation)

#### Financial (Fundamental) Factors
- Valuation: P/E, P/B, P/S, EV/EBITDA
- Profitability: ROE, ROA, gross margin, net margin
- Growth: revenue growth, earnings growth, EPS growth
- Quality: earnings quality, investment quality
- Size: market capitalization, total assets

#### Market Microstructure Factors
- Bid-ask spread
- Liquidity measures
- Short-term reversal signals
- Price momentum across multiple horizons

**Key Finding**: In A-shares, **market microstructure factors (liquidity, volatility, turnover) dominate** over fundamental factors, unlike developed markets where fundamentals may be more important [Application of LightGBM in the Chinese stock market](https://dl.acm.org/doi/full/10.1145/3727353.3727490).

### 1.3 Label Construction

Label design is critical and must account for A-share T+1 settlement:

#### Common Label Types

| Label Type | Formula | Use Case |
|-----------|---------|----------|
| Next-day return | r_{t+1} = (P_{t+1} - P_t) / P_t | High-frequency, noisy |
| Weekly return | r_{t+2:t+6} | Swing trading, less noisy |
| Monthly return | r_{t+5:t+20} | Position models |
| Quantile classification | 5-class: plummet/fall/flat/rise/surge | Classification models |

#### A-Specific Considerations

- **T+1 settlement**: Qlib's Alpha158 uses `Ref($close, -2) / Ref($close, -1) - 1` as label to reflect buy-at-T+1, sell-at-T+2 [Qlib Documentation](https://qlib.readthedocs.io/en/v0.8.1/component/data.html).
- **Use qfq (前复权) prices** to avoid discontinuities from corporate actions [Hybrid CNN-LSTM-GNN Neural Network](https://www.mdpi.com/1099-4300/27/8/881).
- **Meta-labeling**: Two-stage approach (primary model predicts direction, secondary model filters false positives) reduces false positives by ~30% [Labeling financial data for Machine Learning](https://www.sefidian.com/2021/06/26/labeling-financial-data-for-machine-learning/).

### 1.4 RD-Agent for Automatic Factor Mining

**RD-Agent(Q)** (R&D-Agent for Quantitative Finance) is Microsoft's **data-centric multi-agent framework** accepted at NeurIPS 2025 [R&D-Agent-Quant: A Multi-Agent Framework](https://arxiv.org/abs/2505.15155).

#### Core Architecture
Five functional modules in a closed iterative loop:

| Module | Phase | Function |
|--------|-------|----------|
| Specification | Research | Generates goal-aligned prompts |
| Synthesis | Research | Grows knowledge forest, generates hypotheses |
| Implementation | Development | Co-STEER agent for code generation |
| Validation | Development | Executes real-market backtests |
| Analysis | Feedback | Multi-armed bandit scheduler for adaptive direction |

#### Performance
- **~2x higher annualized returns** than classical factor libraries (Alpha158, Alpha360)
- **70% fewer factors** required
- **Under $10 per optimization cycle**
- Outperforms SOTA deep time-series models with smaller resource budgets [Automated Quant Research with AI Agents](https://saulius.io/blog/automated-quant-research-ai-agents-rd-agent)

#### Open Source
- GitHub: [https://github.com/microsoft/RD-Agent](https://github.com/microsoft/RD-Agent)
- General-purpose framework with quantitative finance specialization (RD-Agent(Q))

**Other 2025 Factor Mining Frameworks:**

| Framework | Institution | Key Feature | Venue |
|-----------|-------------|-------------|-------|
| RD-Agent(Q) | Microsoft Research | Factor-model joint optimization | NeurIPS 2025 |
| AlphaAgent | Tang et al. | Regularized exploration | KDD 2025 |
| FactorMiner | QuantaAlpha/Tsinghua | Self-evolving agent with memory | 2026 |
| QuantaAlpha | QuantaAlpha | LLM + evolutionary strategies | 2026 |

### 1.5 Common Pitfalls in A-Share AI Quant

#### Overfitting (Data-Snooping Bias)
- A-shares have high retail participation and policy-driven volatility, making historical patterns less repeatable
- **Mitigation**: Simpler models, walk-forward validation (100 expanding-window folds), Combinatorial Purged Cross-Validation (CPCV), regularization [Backtesting Pitfalls: Avoiding Overfitting](https://ai-stock-predictions.com/en/blog/backtesting-pitfalls-overfitting-ai-strategies)

#### Lookahead Bias
- Using information not available at decision time (e.g., revised earnings, future prices in indicators)
- **Mitigation**: Strict point-in-time data, walk-forward analysis, purged cross-validation with 10-day purge windows [Understanding Look-Ahead Bias](https://www.marketcalls.in/python/understanding-look-ahead-bias-and-how-to-avoid-it-in-trading-strategies.html)

#### Survivorship Bias
- Excluding delisted, ST/*ST, and suspended stocks inflates backtest performance
- A-share delistings increased significantly post-2020 with stricter CSRC rules
- **Mitigation**: Include all historical constituents, ST/*ST stocks, and proper delisting records [Survivorship Bias In Trading](https://www.quantifiedstrategies.com/survivorship-bias-backtesting/)

#### Additional A-Specific Pitfalls

| Pitfall | A-Share Impact | Mitigation |
|---------|---------------|------------|
| Transaction costs | Stamp duty (0.1% sell), commission, slippage | Include full cost model in backtest |
| Limit up/down | 10% daily limit (5% for ST) | Use limit_threshold in Qlib backtest |
| Short-selling constraints | Limited short availability | Design long-only or long-biased strategies |
| Quant crowding | 20-30% of volume is quant | Monitor alpha decay, diversify signals |
| Policy/sector rotation | Government-driven sector moves | Add sector features, regime detection |

---

## 2. Qlib Best Practices for A-Share

### 2.1 Qlib Configuration for A-Share Data

Qlib provides built-in China A-share support via `REG_CN`:

```python
from qlib.constant import REG_CN
import qlib

qlib.init(
    provider_uri='~/.qlib/qlib_data/cn_data',
    region=REG_CN  # Sets T+1, 100-unit trading, 10% limit rules
)
```

#### Key A-Share Settings

| Setting | China A-Share (REG_CN) | US Stock (REG_US) |
|---------|----------------------|-------------------|
| Trade Unit | 100 shares | 1 share |
| Limit Threshold | 0.099 (9.9% ≈ 10%) | None |
| Settlement | T+1 | T+0 |

[Qlib Panoramic Assessment](http://tianpan.co/forum/t/microsoft-qlib-a-panoramic-assessment-for-quantitative-trading-infrastructure/167)

### 2.2 Data Provider Setup with AkShare

Since Qlib's official data download is currently disabled, **AkShare** is the recommended free data source:

```bash
pip install pyqlib akshare pandas tqdm numpy
```

#### Data Format Conversion

| AkShare Original | Qlib Required |
|-----------------|---------------|
| 日期 / date | date |
| 开盘 / open | open |
| 收盘 / close | close |
| 最高 / high | high |
| 最低 / low | low |
| 成交量 / volume | volume |

#### Complete Workflow

```python
import akshare as ak
import pandas as pd

# Fetch data
fund_hist = ak.fund_etf_hist_em(
    symbol="510300",
    period="daily",
    start_date="20200101",
    end_date="20251231",
    adjust="hfq"  # Post-adjusted
)

# Rename to Qlib format
fund_hist.rename(columns={
    '日期': 'date', '开盘': 'open', '收盘': 'close',
    '最高': 'high', '最低': 'low', '成交量': 'volume'
}, inplace=True)

# Convert to Qlib binary
# python scripts/dump_bin.py dump_all --csv_path ~/etf_data \
#   --qlib_dir ~/.qlib/qlib_data/cn_data --date_field_name date \
#   --include_fields open,close,high,low,volume
```

[量化投资新手必看：如何用qlib+akshare快速搭建本地股票数据库](https://blog.csdn.net/weixin_29055137/article/details/159452545)

### 2.3 Recommended Workflow: Data → Features → Models → Backtest

```
1. Data Preparation
   └── AkShare fetch → CSV → Qlib binary format (dump_bin.py)

2. Feature Engineering
   └── Alpha158 (158 handcrafted factors) or Alpha360 (360 comprehensive factors)
   └── Custom factors via DataHandler

3. Model Training
   └── LightGBM / XGBoost / LSTM / Transformer
   └── Walk-forward validation with purged cross-validation

4. Backtest
   └── Signal generation → Portfolio construction → Performance analysis
```

### 2.4 Out-of-the-Box Alpha and Risk Models

#### Alpha Models (Prediction)

| Model | Type | Module Path | Notes |
|-------|------|-------------|-------|
| LightGBM | Tree | `qlib.contrib.model.gbdt` | Fast, best Sharpe for A-share |
| XGBoost | Tree | `qlib.contrib.model.gbdt` | Comparable accuracy |
| CatBoost | Tree | `qlib.contrib.model.gbdt` | Native categorical handling |
| LSTM | Deep Learning | `qlib.contrib.model.pytorch` | Temporal dependencies |
| ALSTM | Deep Learning | `qlib.contrib.model.pytorch` | Attention-based LSTM |
| Transformer | Deep Learning | `qlib.contrib.model.pytorch` | Self-attention |
| TCN | Deep Learning | `qlib.contrib.model.pytorch` | Temporal convolutional |
| TRA | Specialized | `qlib.contrib.model.pytorch` | Temporal Routing Adaptor (highest IR) |
| GATs | Graph | `qlib.contrib.model.pytorch` | Graph Attention Networks |
| TFT | Deep Learning | `qlib.contrib.model.pytorch` | Temporal Fusion Transformer |

[Qlib Benchmarks README](https://github.com/microsoft/qlib/tree/main/examples/benchmarks)

#### Risk Models and Portfolio Optimizers

Qlib provides portfolio strategy components:

| Component | Purpose |
|-----------|---------|
| `TopkDropoutStrategy` | Select top-k stocks, replace bottom with new top |
| `EnhancedIndexingStrategy` | Track index with alpha overlay |
| `WeightStrategyBase` | Custom weight allocation |
| Risk models | Built into portfolio optimization for covariance estimation |

[Portfolio Strategy Documentation](https://qlib.readthedocs.io/en/v0.8.1/component/strategy.html)

### 2.5 Handling A-Share-Specific Rules

#### T+1 Settlement
- Qlib's label uses `Ref($close, -2) / Ref($close, -1) - 1` to reflect T+1 execution
- Backtest uses `shift=1` for T+1 execution lag
- Creates negative overnight returns (~14 bps discount estimated) [T+1 trading mechanism causes negative overnight return](https://www.sciencedirect.com/science/article/abs/pii/S0264999319307023)

#### Limit Up/Down (涨停/跌停)
```python
exchange_kwargs = {
    "freq": "day",
    "limit_threshold": None,  # Uses C.limit_threshold (0.099 for China)
    "deal_price": None,
    "open_cost": 0.0005,      # 0.05% opening cost
    "close_cost": 0.0015,     # 0.15% closing cost (includes stamp duty)
    "min_cost": 5,            # Minimum commission
    "trade_unit": 100,        # 100 shares per lot
}
```

#### Backtest Configuration Example
```python
from qlib.contrib.evaluate import long_short_backtest

result = long_short_backtest(
    pred=predictions,
    topk=50,
    shift=1,              # T+1 execution
    trade_unit=100,       # China lot size
    limit_threshold=0.1,  # 10% limit up/down
    open_cost=0.0005,
    close_cost=0.0015,
    min_cost=5
)
```

---

## 3. Example Strategy Designs

### 3.1 Dual Moving Average (Rule-Based Baseline)

**Signal Logic**: Buy when fast MA crosses above slow MA; sell when fast crosses below.

**Required Data**: Daily OHLCV bars.

**Parameters**:
- `fast_period`: 5 (default) or 10
- `slow_period`: 20 (default) or 60
- `position_pct`: 0.3 (max position per stock)

**Expected Behavior in A-Share Context**:
- Works best in trending markets; underperforms in sideways/range-bound markets
- Must respect T+1: signal generated on day T, execute on day T+1
- Limit up/down may prevent execution at desired price
- Simple, interpretable baseline for comparison with ML strategies

### 3.2 XGBoost Alpha (ML-Based, Using Qlib)

**Signal Logic**: Train XGBoost on Alpha158/360 factors to predict next-period returns; rank stocks by predicted return; go long top decile.

**Required Data/Factors**:
- Alpha158 or Alpha360 factor set
- Historical returns as labels
- Qlib DataHandler for feature engineering

**Parameters**:
- `model_type`: "xgboost" or "lightgbm"
- `factor_set`: "alpha158" or "alpha360"
- `prediction_horizon`: 5 days (weekly) or 20 days (monthly)
- `top_k`: 50 (number of stocks to hold)
- `rebalance_freq`: "1d" or "1w"

**Expected Behavior in A-Share Context**:
- Requires significant historical data (5+ years) for robust training
- Walk-forward validation essential to avoid overfitting
- LightGBM typically outperforms XGBoost on A-share microstructure features
- Alpha360 preferred for stability despite lower raw IC

### 3.3 Multi-Factor Rank (Price/Volume + Financial)

**Signal Logic**: Composite rank score combining technical and fundamental factors; select top-ranked stocks.

**Required Data/Factors**:
- Price-Volume: momentum, turnover, volatility, RSI
- Financial: P/E, P/B, ROE, revenue growth
- Sector/industry classification for neutralization

**Parameters**:
- `momentum_weight`: 0.25
- `value_weight`: 0.25
- `quality_weight`: 0.25
- `liquidity_weight`: 0.25
- `rebalance_freq`: "1w" or "2w"
- `universe`: CSI300 or CSI500 constituents

**Expected Behavior in A-Share Context**:
- MSCI research shows momentum and growth factors outperform in A-shares long-term
- Value factors (P/E, P/B) have been less effective in recent years due to structural market changes
- Sector neutralization recommended to avoid concentration risk
- Rebalancing every 15 days with 63-day historical window is empirically optimal [Empirical Research on Multi-Factor Alpha Strategy](https://www.ewadirect.com/proceedings/aemps/article/view/8737/pdf)

---

## 4. Key Research Findings Summary

### Most Surprising / Important Findings

1. **LightGBM dominates A-share prediction**: Despite the hype around deep learning, LightGBM achieves the best risk-adjusted returns (Sharpe 1.77) on A-shares, primarily because it handles market microstructure features (liquidity, volatility) better than neural networks.

2. **RD-Agent achieves 2x returns with 70% fewer factors**: Microsoft's automated factor mining framework represents a paradigm shift — under $10 per optimization cycle, it outperforms classical factor libraries. This validates AlphaForge's roadmap to integrate RD-Agent in Phase 9.

3. **Alpha360 > Alpha158 for portfolio construction**: Despite lower raw IC, Alpha360's greater stability (lower IC std) leads to better realized portfolio returns. This suggests factor stability matters more than raw predictive power.

4. **T+1 creates systematic negative overnight returns**: Academic research documents ~14 bps overnight discount in A-shares due to T+1, which must be accounted for in label construction and backtest configuration.

5. **Survivorship bias is severe in A-shares**: Post-2020 CSRC delisting rules mean many backtests that exclude ST/*ST stocks and delisted companies significantly overstate performance.

---

## Sources

- [Predicting Chinese stock market using XGBoost multi-objective optimization](https://pmc.ncbi.nlm.nih.gov/articles/PMC10936758/)
- [Application of LightGBM in the Chinese stock market](https://dl.acm.org/doi/full/10.1145/3727353.3727490)
- [Regime-Aware LightGBM for Stock Market Forecasting](https://www.mdpi.com/2079-9292/15/6/1334)
- [XGBoost vs LightGBM: 2026 Comparison](https://www.bohrium.com/en/blog/tutorials/xgboost-vs-lightgbm/)
- [XGBoost-Based Multi-Factor Stock Selection Model](https://dl.acm.org/doi/fullHtml/10.1145/3606843.3606862)
- [A-Share Quantitative Investment Strategy for Multiple Objectives](https://dl.acm.org/doi/10.1145/3745238.3745386)
- [R&D-Agent-Quant: A Multi-Agent Framework](https://arxiv.org/abs/2505.15155)
- [Automated Quant Research with AI Agents](https://saulius.io/blog/automated-quant-research-ai-agents-rd-agent)
- [Qlib Benchmarks](https://github.com/microsoft/qlib/tree/main/examples/benchmarks)
- [Qlib Documentation — Data Layer](https://qlib.readthedocs.io/en/latest/component/data.html)
- [Qlib Portfolio Strategy Documentation](https://qlib.readthedocs.io/en/v0.8.1/component/strategy.html)
- [量化投资新手必看：如何用qlib+akshare快速搭建本地股票数据库](https://blog.csdn.net/weixin_29055137/article/details/159452545)
- [Qlib保姆级实战：从AKShare数据清洗到LightGBM量化策略全流程](https://blog.csdn.net/qq_45684508/article/details/157939064)
- [T+1 trading mechanism causes negative overnight return](https://www.sciencedirect.com/science/article/abs/pii/S0264999319307023)
- [The overnight return puzzle and the T+1 trading rule](https://www.sciencedirect.com/science/article/abs/pii/S1386418120300033)
- [Hybrid CNN-LSTM-GNN Neural Network for A-Share Stock Prediction](https://www.mdpi.com/1099-4300/27/8/881)
- [The Label Horizon Paradox](https://arxiv.org/html/2602.03395v3)
- [Labeling financial data for Machine Learning](https://www.sefidian.com/2021/06/26/labeling-financial-data-for-machine-learning/)
- [Backtesting Pitfalls: Avoiding Overfitting](https://ai-stock-predictions.com/en/blog/backtesting-pitfalls-overfitting-ai-strategies)
- [Understanding Look-Ahead Bias](https://www.marketcalls.in/python/understanding-look-ahead-bias-and-how-to-avoid-it-in-trading-strategies.html)
- [Survivorship Bias In Trading](https://www.quantifiedstrategies.com/survivorship-bias-backtesting/)
- [MSCI China A-Share Factor Investing](https://www.msci.com/downloads/web/msci-com/research-and-insights/paper/are-you-really-capturing-the-right-factors-unlocking-deeper-insights-in-china-a-share-factor-investing/Enhancing%20factor%20strategies%20China%20A%20share%20market%20final.pdf)
- [Empirical Research on Multi-Factor Alpha Strategy in the A-Share Market](https://www.ewadirect.com/proceedings/aemps/article/view/8737/pdf)
- [Stockformer: A price-volume factor stock selection model](https://www.sciencedirect.com/science/article/abs/pii/S0957417425004257)
- [Multi-factor Selection and Stock Picking Strategy Based on Random Forest](https://lseee.net/index.php/te/article/download/1603/TE013162.pdf)
- [Building a Multi-Factor Stock Ranking System in Python](https://www.linkedin.com/posts/tomar-amit_quantitativefinance-algorithmictrading-python-activity-7451058897639092224-zB67)
