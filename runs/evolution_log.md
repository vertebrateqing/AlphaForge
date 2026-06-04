# AlphaForge 因子进化记录 — 双窗口多因子选股架构 v2.0

## 架构升级说明

- **重置版本**: 2026-06-03
- **建模框架**: 24M/36M双窗口独立训练 + FinalScore线性融合（α=0.30）
- **因子筛选**: 五层逐级筛选（IC绩效→PSI漂移→相关性去冗余→Beta精简→业务逻辑）
- **三池拆分**: short_24m（景气/量价/事件）| long_36m（价值/质量/低波动）| shared（250日反转）
- **配比约束**: Alpha ≥ 70，Beta ≤ 30，总数 90~110
- **Spec文档**: docs/specs/quant_research/SPEC-dual-window-factor-selection.md

## 进化记录

_（新架构首次运行后开始记录）_

## Iter 1 — original — 放量涨价后价格反转
- ID: traj_20260604T110000Z | Parent: —
- Expressions: `($close/Ref($close,5)-1)*Mean($volume,5)/Mean($volume,20)`, `($close/Ref($close,1)-1)*($volume/Mean($volume,10))`, `Corr($close,$volume,10)*($close/Mean($close,5)-1)`
- IC: best RankIC=-0.0087 | RankICIR=-0.047 | Days=1699 | Accepted: 0/3
- Decision: ❌ REJECTED（全期|ICIR|<0.1，乘积形式信号噪声过高）
- Market mechanism: A股放量涨价后零售投资者追涨被套，产生短期反转压力；但量价乘积形式放大噪声，ICIR低于阈值
- Next direction: 分离量价信号——单独测试量比异常（Mean($volume,5)/Mean($volume,20)-1）不乘价格，信号更纯净

## Iter 2 — original — 短期价格均值回归反转
- ID: traj_20260604T111500Z | Parent: —
- Expressions: `$close/Ref($close,5)-1`, `Ref($close,1)/Mean($close,20)-1`, `(Mean($close,3)-Mean($close,15))/Std($close,15)`
- IC: best RankICIR=-0.053 | Days=1699 | Accepted: 0/3
- Decision: ❌ REJECTED（|ICIR|~0.053<0.1，信号方向正确但强度不足）
- Market mechanism: A股均值回归效应跨牛熊稳定，但20日MA偏离信号强度弱；需更长窗口（60日）或标准化偏离增强
- Next direction: 延长MA窗口至60日（Ref($close,1)/Mean($close,60)-1）或用z-score标准化偏离（($close-Mean($close,20))/Std($close,20)）

## Iter 3 — original — 量比异常与长均线偏离
- ID: traj_20260604T112000Z | Parent: —
- Expressions: `Mean($volume,5)/Mean($volume,20)-1`, `Ref($close,1)/Mean($close,60)-1`, `($close-Mean($close,20))/Std($close,20)`
- IC: best RankICIR=-0.085 | Days=1699 | Accepted: 0/3
- Decision: ❌ REJECTED（最强信号|ICIR|=0.085，接近但未达0.1阈值）
- Market mechanism: 60日均线偏离捕捉中期过度涨幅后的机构再平衡反转，跨牛熊稳定；量比牛熊不一致
- Next direction: 延长至120日均线（Ref($close,1)/Mean($close,120)-1）或用VWAP替代收盘价

## Iter 4 — original — 中长期均线偏离窗口探索
- ID: traj_20260604T112500Z | Parent: —
- Expressions: `Ref($close,1)/Mean($close,120)-1`, `Ref($vwap,1)/Mean($vwap,60)-1`, `Ref($close,1)/Ref($close,60)-1`
- IC: best RankICIR=-0.086（VWAP偏离60日）| Days=1699 | Accepted: 0/3
- Decision: ❌ REJECTED（最优窗口即为60日，继续拉长无效；VWAP与收盘价高度相关无增量）
- Market mechanism: 60日MA偏离是该机制的最优形式，线性偏离优于z-score标准化
- Next direction: 换策略——用波动率标准化偏离或日内结构信号突破0.1阈值

## Iter 5 — original — z-score偏离与日内开收比
- ID: traj_20260604T113000Z | Parent: —  
- Expressions: `(Ref($close,1)-Mean($close,60))/Std($close,60)`, `Ref($close,1)/Ref($open,1)-1`, `Mean(Ref($close,1)/Ref($open,1)-1,5)`
- IC: best RankICIR=-0.051 | Days=1699 | Accepted: 0/3
- Decision: ❌ REJECTED（z-score标准化反而更弱，日内开收比信号弱）
- Market mechanism: 线性MA偏离优于z-score形式；极端偏离在截面排名后已被处理，无需额外标准化
- Next direction: 彻底换维度——测试隔夜跳空（信息效应）和日内振幅（波动率代理）

## Iter 6 — original — 隔夜跳空与日内振幅
- ID: traj_20260604T113500Z | Parent: —
- Expressions: `Ref($open,1)/Ref($close,2)-1`, `(Ref($high,1)-Ref($low,1))/Ref($close,2)`, `Mean((Ref($high,1)-Ref($low,1))/Ref($close,2),5)`
- IC: best RankICIR=-0.092（5日均振幅）| Days=1699 | Accepted: 0/3
- Decision: ❌ REJECTED（5日振幅RICIR=-0.092，接近但未达0.1；隔夜跳空不稳定）
- Market mechanism: 日内振幅=波动率代理，高振幅预测负收益（低波动异象日频版）；10日平均可能突破阈值
- Next direction: 延长平滑窗口至10日（Mean((Ref($high,1)-Ref($low,1))/Ref($close,2),10)）

## Iter 7 — original — 10日振幅波动率异象 ✅ 首个接受因子
- ID: traj_20260604T114000Z | Parent: —
- Expressions: `Mean((Ref($high,1)-Ref($low,1))/Ref($close,2),10)`, `Mean((...),3)`, `Std($close,20)/Mean($close,20)`
- IC: best RankIC=-0.010 | RankICIR=-0.104 | Days=1699 | Accepted: 1/3
- Decision: ✅ ACCEPTED（库: 1个因子  Alpha:1 Beta:0 long_36m:1）
- Market mechanism: 10日平均日内振幅越高预测未来5日收益越低，跨牛熊稳定（bull_RICIR=-0.227 bear_RICIR=-2.952）；A股机构规避高波动股带来的低波动溢价
- Next direction: mutation——与60日MA偏离信号组合（两者均为contrarian alpha，互补性强）

---

## 因子库状态

| 池 | 已入选 | Alpha | Beta |
|----|--------|-------|------|
| short_24m | 0 | 0 | 0 |
| long_36m  | 0 | 0 | 0 |
| shared    | 0 | 0 | 0 |
| long_36m  | 1 | 1 | 0 |
| **合计**  | **1** | **1** | **0** |

配比合规: 待填充（目标：Alpha≥70，Beta≤30，总数90~110）
