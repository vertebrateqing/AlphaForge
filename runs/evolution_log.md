# AlphaForge 因子进化记录

## 架构说明

- **建模框架**: Alpha158(158特征) + 发现因子，单窗口 combined，walk-forward 月度重训
- **测试期**: 2026-01-01 ~ 2026-05-31
- **接受标准**: 全期 |RankICIR| ≥ 0.1 + 牛熊各 ≥ 0.05 + 方向一致 + 五层筛选
- **Spec**: docs/specs/quant_research/SPEC-dual-window-factor-selection.md

## 进化记录

_（首次运行后开始记录）_

## Iter 1 — original — 短期价格动量反转
- ID: traj_20260604T140000Z
- 表达式: `Ref($close,1)/Ref($close,6)-1`, `Mean($close,5)/Mean($close,20)-1`, `Slope($close,10)/Mean($close,10)`
- IC: best RankICIR=-0.051 | Days=1699 | 接受: 0/3
- 决策: ❌ 拒绝（RICIR<0.1，短期价格反转信号上限约-0.05）
- 市场机制: A股散户追涨使短期强势股承压，但信号已被市场充分定价，Alpha衰减
- 下一方向: 量价背离信号——价涨量缩比价涨量增反转更强（Ref($close,1)/Ref($close,6) / 量比）

## Iter 2 — original — 量价背离反转信号
- ID: traj_20260604T141500Z
- 表达式: `(价格动量/量比)`, `Corr($close,$volume,10)`, `(10日动量-量价相关)`
- IC: best RankICIR=-0.187（Corr量价相关） | Days=1699 | 接受: 0/3
- 决策: ❌ 拒绝（IC强但Layer4失败：Corr($close,$volume,10)是Alpha158 CORR10重命名，复合信号亦是Alpha158分量线性组合）
- 市场机制: 量价高相关=机构主导方向性成交，预测均值回归；但已被Alpha158覆盖
- 下一方向: 测试量价相关的变化率 Delta(Corr($close,$volume,10),5)——Alpha158无此形式，是真正的增量信号

## Iter 3 — original — 量价相关强度与变化率
- ID: traj_20260604T143000Z
- 表达式: `Delta(Corr,5)`, `Corr20-Corr5`, `Mean(Abs(Corr($close,$volume,5)),10)`
- IC: best RankICIR=-0.125（绝对值相关强度）| 接受: 0/3
- 决策: ❌ 拒绝（IC通过五层筛选，但回测ΔSharpe=0.000——LightGBM已从Alpha158 CORR族中隐式覆盖）
- 市场机制: Alpha158 CORR因子族完整覆盖量价相关空间，任何变体在combined模式下均无增量
- 下一方向: 完全跳出量价相关——探索K线形态不对称性($close-$low)/($high-$low)或连续涨跌天数Sum(Sign,10)

## Iter 4 — original — K线位置与涨跌天数
- ID: traj_20260604T145000Z
- 表达式: `($close-$low)/($high-$low)`, `Mean(K线位置,5)`, `Sum(Sign,10)`
- IC: best RankICIR=+0.019 | 接受: 0/3
- 决策: ❌ 拒绝（IC极弱<0.02，Alpha158 K线族已覆盖，无增量）
- 市场机制: 日内K线位置对A股未来5日收益几乎无预测力
- 下一方向: VWAP偏离信号——$close/$vwap-1，Alpha158无此形式，捕捉尾盘强弱

## Iter 5 — original — VWAP偏离均值回归
- ID: traj_20260604T150000Z
- 表达式: `$close/$vwap-1`, `Mean($close/$vwap-1,5)`, `$vwap/Mean($vwap,20)-1`
- IC: best RankICIR=-0.057（VWAP均线偏离）| 接受: 0/3
- 决策: ❌ 拒绝（VWAP与收盘价高度相关，无法提供超出Alpha158的增量）
- 市场机制: A股尾盘集合竞价使收盘价向VWAP靠拢，两者差异极小，VWAP替代无效
- 下一方向: 高低价极值距离——$close/Max($high,20)-1（距高点回撤），Alpha158的MAX/MIN用$close，用$high/$low是新维度

## Iter 6 — original — 高低极值距离与价格区间
- ID: traj_20260604T151500Z
- 表达式: `$close/Max($high,20)-1`, `Min($low,20)/$close-1`, `(Max-Min)/MA20`
- IC: best RankICIR=-0.062（价格区间宽度）| 接受: 0/3
- 决策: ❌ 拒绝（价格区间宽度与日内振幅异象同族但更弱，距高低点信号为正IC=动量非反转）
- 市场机制: 价格区间宽度是日内振幅的低频版本，信号同向但强度减半
- 下一方向: 振幅短长期比值（振幅动量）——短期振幅/长期振幅，Alpha158无此形式

## Iter 7 — original — 振幅动量与变异系数
- ID: traj_20260604T153000Z
- 表达式: `短振幅/长振幅`, `振幅CV`, `Delta(振幅5日,10)`
- IC: best RankICIR=-0.075 | 接受: 0/3
- 决策: ❌ 拒绝（振幅时序变化牛熊不稳定）
- 下一方向: 振幅×均线偏离交叉信号

## Iter 8 — original — 振幅×价格偏离交叉
- ID: traj_20260604T154500Z
- 表达式: `振幅10日×60日均线偏离`, `振幅10日×20日均线偏离`, `Corr(振幅,日收益,20)`
- IC: best RankICIR=-0.106（Corr）| 接受: 0/3
- 决策: ❌ 拒绝（IC通过五层，但回测ΔSharpe=0.000——LightGBM从Alpha158分量隐式学习了乘积关系）
- 市场机制: 关键发现——任何Alpha158子集的线性/乘积组合在LightGBM combined模式下均无增量
- 下一方向: 条件加权动量Sum(Greater(上涨,0)×涨幅,10)——仅计算上涨日的累积涨幅，Alpha158无此条件形式
- ID: traj_20260604T153000Z
- 表达式: `短振幅/长振幅`, `振幅CV`, `Delta(振幅5日,10)`
- IC: best RankICIR=-0.075（振幅CV）| 接受: 0/3
- 决策: ❌ 拒绝（振幅的时序变化牛熊不稳定，振幅水平才是有效维度）
- 市场机制: 振幅水平（均值）是截面排名效应，振幅时序变化在不同regime方向相反
- 下一方向: 振幅×价格偏离的交叉信号（双重超买），或直接测试振幅信号在组合变体

## 因子库状态

| 总计 | 最优 RankICIR |
|------|--------------|
| 0 | — |

## Iter 11 — original — 隔夜跳空与K线实体
- ID: traj_20260604T170000Z
- 表达式: `$open/Ref($close,1)-1`, `Mean($open/Ref($close,1)-1,10)`, `($close-$open)/($high-$low+0.001)`
- IC: best RankICIR=+0.024 | 接受: 0/3
- 决策: ❌ 拒绝（隔夜跳空牛熊方向相反，K线实体极弱）
- 市场机制: 隔夜跳空在A股牛熊市含义相反，无法产生稳定信号
- 下一方向: 成交量峰值比Max($volume,20)/Mean($volume,20)——异常放量事件代理

## Iter 12 — original — 成交量峰值与加权均线
- ID: traj_20260604T171500Z
- 表达式: `Max($volume,20)/Mean($volume,20)`, `Max($volume,10)/Mean($volume,10)`, `Wma($volume,10)/Mean($volume,10)-1`
- IC: best RankICIR=-0.116（20日峰值比）| 接受: 0/3
- 回测: 基线Sharpe=+1.226  实验Sharpe=+1.226  ΔSharpe=+0.000（IC通过但无增量）
- 决策: ❌ 拒绝（IC通过五层，回测ΔSharpe=0——LightGBM通过Alpha158量分位数族隐式覆盖）
- 市场机制: 成交量峰值比在IC有效，但被Alpha158 QTLU/QTLD系列覆盖，combined模式下无增量
- 下一方向: 成交量斜率Slope($volume,20)——量的趋势方向，Alpha158用$close做BETA，量的斜率未覆盖

## Iter 13 — original — 成交量斜率趋势方向
- ID: traj_20260604T173000Z
- 表达式: `Slope($volume,20)/Mean`, `Slope($volume,10)/Mean`, `Slope($vwap,20)/Mean`
- IC: best RankICIR=-0.059（VWAP斜率）| 接受: 0/3
- 决策: ❌ 拒绝（量斜率牛熊不稳定，VWAP斜率仅-0.059）
- 市场机制: 量斜率在牛熊市含义相反，无法产生稳定信号
- 下一方向: 长周期量能比Mean($volume,60)/Mean($volume,120)-1，Alpha158量窗口最长20日

## Iter 14 — original — 长周期量能趋势
- ID: traj_20260604T174500Z
- 表达式: `Mean($volume,60)/Mean($volume,120)-1`, `$close/Max($high,252)-1`, `Std($close,60)/Mean($close,60)`
- IC: best RankICIR=-0.110（60日量比）| 接受: 0/3
- 回测: 基线Sharpe=+1.226  Ann=+16.88%  MDD=-4.86%  实验完全相同  ΔSharpe=+0.000
- 决策: ❌ 拒绝（IC五层通过，但LightGBM通过短周期量能特征递推隐式覆盖了长周期）
- 市场机制: 树模型多步分裂可学习任意时间尺度统计量，纯价量因子空间系统性被覆盖
- 下一方向: A股特有结构——Sum(Greater($close/Ref($close,1)-1,0.095),20)涨停触发频率代理

## 因子库状态（更新）

| 总计 | 最优 RankICIR | 备注 |
|------|--------------|------|
| 0 | — | 14次探索均因回测ΔSharpe=0被拒 |
