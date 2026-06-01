# AlphaForge Alpha-Research 进化日志

进化流程：Original → Mutation → Crossover
股票池：沪深300（300只）
因子库：Qlib Alpha158（158个价量因子）

## 运行历史

## Run 1 — original — 20260602T000000Z_run1
- **Hypothesis**: 价格相对强弱+量价结构：RSV高且成交量萎缩的股票往往是弱势，RSV低且放量的股票是资金介入信号
- **RankIC**: N/A (Alpha158全自动)  ICIR: N/A
- **Ann excess**: +11.84%  IR: 0.740  MaxDD: -1.77%  Sharpe: 1.726  Ann: +9.06%
- **Decision**: COMMIT ✅
- **Top factors**: Alpha158全因子，LightGBM自动学习
- **Next**: Direction 1 — 成交量/流动性方向，尝试缩小topk提升集中度
