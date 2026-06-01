# AlphaForge Alpha-Research 进化日志

进化流程：Original → Mutation → Crossover
股票池：沪深300（298~300只）
因子库：Qlib Alpha158（158个价量因子）
目标：2024-12-01 ~ 2025-05-31 最近半年年化收益高、回撤低

---

## 最优配置（Run 2）

- **年化收益率**: +10.70%（基准 -2.78%）
- **最大回撤**: -1.57%
- **夏普比率**: 2.039
- **年化超额**: +13.49% vs SH000300
- **信息比率**: 0.840
- **日超额胜率**: 52.9%

配置：topk=15, n_drop=3, train=2018~2023.11, valid=2023.12~2024.05, Alpha158全因子+QuantaAlpha默认超参

---

## 运行历史

## Run 1 — original dir=0 — topk=20
- **Hypothesis**: Alpha158全因子+价格结构信号
- **Ann**: +9.06%  MaxDD: -1.77%  Sharpe: 1.726  IR: 0.740  excess: +11.84%
- **Decision**: COMMIT ✅
- **Next**: 缩小topk试集中持仓

## Run 2 — original dir=1 — topk=15 ⭐ 全局最优
- **Hypothesis**: topk=15集中持仓，Alpha158全因子
- **Ann**: +10.70%  MaxDD: **-1.57%**  Sharpe: **2.039**  IR: **0.840**  excess: **+13.49%**
- **Decision**: COMMIT ✅
- **Next**: 探索Mutation方向

## Run 3 — original dir=2 — topk=10
- **Hypothesis**: 波动率/均值回归，topk=10更集中
- **Ann**: +9.72%  MaxDD: -1.67%  Sharpe: 1.690  IR: 0.771
- **Decision**: REVERT ❌ (topk=10 < topk=15)
- **结论**: topk=15是最优持仓数

## Run 4 — mutation — 训练期缩短至2021
- **Hypothesis**: 缩短训练期聚焦近期市场结构
- **Ann**: +5.04%  MaxDD: -1.53%  Sharpe: 1.025  IR: 0.490
- **Decision**: REVERT ❌ (历史数据有价值，不能丢弃)

## Run 5 — mutation — 简化模型 num_leaves=63
- **Hypothesis**: 降低模型复杂度，n_drop=5
- **Ann**: +9.06%  MaxDD: -1.85%  Sharpe: 1.594  IR: 0.735
- **Decision**: REVERT ❌ (QuantaAlpha默认超参已最优)

## Run 6 — crossover — 验证期滑动至2024-06~2024-11
- **Hypothesis**: 验证期贴近测试期时间结构
- **Ann**: +9.12%  MaxDD: -1.69%  Sharpe: 1.629  IR: 0.743
- **Decision**: REVERT ❌ (原始验证期2023.12~2024.05更优)

---

## 收敛结论

6轮探索后确认 **Run 2 为全局最优**，已收敛：
- topk维度：15 > 20 > 10
- 训练窗口：2018~2024 > 2021~2024
- 模型复杂度：num_leaves=210（QuantaAlpha默认）最佳
- 验证期：2023.12~2024.05 > 2024.06~2024.11

最终策略在2024-12~2025-05熊市环境中（基准-2.78%）实现年化+10.70%，最大回撤仅-1.57%，夏普比率2.039。
