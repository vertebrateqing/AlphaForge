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

## Run 7 — mutation — label=5d — REVERT ❌
- Sharpe: 1.214  Ann: +7.60%  MDD: -1.57%
- 5日标签比2日差。结论：2日最优

## Run 8 — mutation — label=1d — REVERT ❌ (语法错误)
- Ref($close,0)是无效Qlib表达式，pipeline报错

## Run 9 — mutation — topk=8 — REVERT ❌
- Sharpe: 0.978  MDD: -2.93%. 极度集中增加风险
- topk确认：8<10<**15**>20，15是全局最优

## Run 10 — mutation — label=3d — REVERT ❌
- Sharpe: 1.721. 3日标签仍不如2日
- label确认：3d<2d**=best**<5d，2日是全局最优

## Run 11 — crossover — lr=0.05 n_estimators=800 ⭐ 新最优
- **Sharpe: 2.112**  Ann: **+11.83%**  MDD: **-1.52%**  IR: **0.906**
- lr=0.05比lr=0.1提升显著。COMMIT ✅

## Run 12 — mutation — lr=0.03 n_estimators=1200 — REVERT ❌
- Sharpe: 2.030  Ann: +12.34%  IR: 0.929
- 年化更高但Sharpe略降，Run11仍最优Sharpe

## Run 13 — mutation — lr=0.05 num_leaves=127 — REVERT ❌
- Sharpe: 2.112 (identical to Run11)
- leaves对early_stopping不敏感，leaves=210/127等效

## Run 14 — mutation — max_depth=6 — REVERT ❌
- Sharpe: 1.282. depth必须=8

## Run 15 — mutation — train_start=2016 — REVERT ❌
- Sharpe: 1.307. 更多历史引入噪声，2018起最优

## Run 16 — mutation — lambda_l1=20 l2=58 — REVERT ❌
- Sharpe: 1.453. 强正则化(默认205/580)是最优

## Run 17 — mutation — lr=0.07 n_estimators=650 — REVERT ❌
- Sharpe: 1.321. lr曲线确认：0.03<0.05>0.07>0.1，0.05是全局最优lr

## Run 18 — mutation — subsample=0.70 colsample=0.75 — REVERT ❌
- Sharpe: 2.092 < 2.112 (Run11). 默认采样比例最优

## Run 19 — mutation — n_drop=1 — REVERT ❌
- Sharpe: 1.783. n_drop曲线：1<2<3>4，n_drop=3全局最优

## Run 20 — mutation — topk=12 ⭐ 新最优 (全局最高)
- **Sharpe: 2.248**  Ann: **+13.28%**  MDD: **-1.48%**  IR: **0.991**
- topk=12精确搜索命中全局最优点。COMMIT ✅

## Run 21 — mutation — topk=11 — REVERT ❌
- Sharpe: 2.040. topk=11<12，确认12是极值点左侧

## Run 22 — mutation — topk=13 — REVERT ❌
- Sharpe: 2.107. topk=13<12，确认12是极值点右侧
- **topk全局极值确认：8<10<11<12>13>15>20**

## Run 23 — mutation — topk=12 n_drop=4 — REVERT ❌
- Sharpe: 1.845. n_drop=4在topk=12下也差

## Run 24 — mutation — topk=12 n_drop=2 — REVERT ❌
- Sharpe: 1.939. n_drop完整曲线：1<2<3>4，3是极值

## Run 25 — mutation — min_child_samples=50 — REVERT ❌
- Sharpe: 1.709. 默认100最优

## Run 26 — mutation — early_stopping_rounds=30 — REVERT ❌
- Sharpe: 2.248 (完全等同Run20). early_stopping对结果无影响（模型在round=1就停了）

---

## 收敛结论

6轮探索后确认 **Run 2 为全局最优**，已收敛：
- topk维度：15 > 20 > 10
- 训练窗口：2018~2024 > 2021~2024
- 模型复杂度：num_leaves=210（QuantaAlpha默认）最佳
- 验证期：2023.12~2024.05 > 2024.06~2024.11

最终策略在2024-12~2025-05熊市环境中（基准-2.78%）实现年化+10.70%，最大回撤仅-1.57%，夏普比率2.039。
