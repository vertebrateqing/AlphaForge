# AlphaForge Factor Evolution Log

## Best Full Backtest
- Sharpe: N/A

## Factor Library Summary
- Total accepted factors: 0

---

## Iter 01 — original — 成交量质量：单日成交额相对近期均值的异常程度，捕捉资金涌入/撤出信号
- ID: traj_20260603T052020Z | Expressions: `$volume*$close/Mean($volume*$close,10)-1`, `Log($volume*$close/Mean($volume*$close,20)+1)`
- Best RankIC=-0.0049 | RankICIR=-0.034 | ❌ REJECTED
- Library: 0 factors total
- Mechanism: A股散户集中买入后往往出现短期反转，成交额异常高预示情绪过热


## Iter 02 — original — 开盘跳空方向：今日开盘相对昨日收盘的缺口，测试跳空延续vs回补效应
- ID: traj_20260603T052034Z | Expressions: `$open/Ref($close,1)-1`, `Sign($open/Ref($close,1)-1)*Power(Abs($open/R`
- Best RankIC=+0.0062 | RankICIR=+0.044 | ❌ REJECTED
- Library: 0 factors total
- Mechanism: A股隔夜信息差导致开盘跳空，散户追涨/追跌后往往在当日内回补


## Iter 03 — original — 短期赢率：近N日上涨天数占比，衡量持续上涨的一致性
- ID: traj_20260603T052048Z | Expressions: `Sum(Greater($close-Ref($close,1),0),10)/10`, `Sum(Greater($close-Ref($close,1),0),5)/5`
- Best RankIC=-0.0229 | RankICIR=-0.108 | ✅ ACCEPTED
- Library: 1 factors total
- Mechanism: 持续上涨的股票短期动量较强，但过高赢率可能触发获利了结


## Iter 04 — original — 价格加速度：短期斜率与长期斜率的比值，判断趋势是否在加速
- ID: traj_20260603T052101Z | Expressions: `Slope($close,5)/(Slope($close,20)+0.0001)`, `(Mean($close,3)-Mean($close,10))/(Mean($close`
- Best RankIC=-0.0052 | RankICIR=-0.049 | ❌ REJECTED
- Library: 1 factors total
- Mechanism: 趋势加速（短期斜率>长期斜率）往往预示动量延续；减速则预示反转


## Iter 05 — original — 上影线/下影线比：日内高点和低点的分布，反映多空博弈格局
- ID: traj_20260603T052115Z | Expressions: `($high-$close)/($high-$low+0.001)`, `($close-$low)/($high-$low+0.001)`
- Best RankIC=-0.0043 | RankICIR=-0.027 | ❌ REJECTED
- Library: 1 factors total
- Mechanism: 长上影线（收盘接近低点）表示卖压大；长下影线表示支撑强，后者可能预示反弹


## Iter 06 — original — VWAP背离：收盘价相对成交量加权均价的偏差，机构vs散户定价差异
- ID: traj_20260603T052129Z | Expressions: `$close/$vwap-1`, `Mean($close,3)/Mean($vwap,3)-1`
- Best RankIC=-0.0095 | RankICIR=-0.051 | ❌ REJECTED
- Library: 1 factors total
- Mechanism: 收盘高于VWAP说明尾盘买盘强；持续高于VWAP可能是机构托盘或散户追高


## Iter 07 — original — 成交量一致性：成交量方向与价格方向是否一致，量价配合度
- ID: traj_20260603T052143Z | Expressions: `Sign($close-Ref($close,1))*Sign($volume-Ref($`, `Mean(Sign($close-Ref($close,1))*Sign($volume-`
- Best RankIC=-0.0127 | RankICIR=-0.110 | ✅ ACCEPTED
- Library: 2 factors total
- Mechanism: 量价同向（涨时放量跌时缩量）是健康趋势；量价背离是趋势转折的早期信号


## Iter 08 — original — 波动率趋势：当前波动率相对历史均值的变化方向
- ID: traj_20260603T052156Z | Expressions: `Slope(Std($close,5),10)/Mean(Std($close,5),20`, `Std($close,5)/Std($close,20)-1`
- Best RankIC=-0.0029 | RankICIR=-0.023 | ❌ REJECTED
- Library: 2 factors total
- Mechanism: 波动率上升预示不确定性增加，机构往往在波动率低位买入高位卖出


## Iter 09 — original — 价格相对高低区间位置（%B）：收盘在N日高低区间内的相对位置
- ID: traj_20260603T052210Z | Expressions: `($close-Min($close,20))/(Max($close,20)-Min($`, `($close-Min($close,10))/(Max($close,10)-Min($`
- Best RankIC=-0.0080 | RankICIR=-0.043 | ❌ REJECTED
- Library: 2 factors total
- Mechanism: 接近20日高点（%B接近1）往往面临阻力；接近低点往往获得支撑，均值回归效应


## Iter 10 — original — 日内振幅的趋势：近期日内波幅是否在扩大，反映市场情绪变化
- ID: traj_20260603T052224Z | Expressions: `Mean(($high-$low)/Ref($close,1),3)/Mean(($hig`, `Slope(($high-$low)/Ref($close,1),10)`
- Best RankIC=-0.0029 | RankICIR=-0.022 | ❌ REJECTED
- Library: 2 factors total
- Mechanism: 日内振幅持续扩大往往伴随资金博弈加剧，短期内容易出现方向性选择


## Iter 11 — original — 尾盘力量：最后1小时的价格变动方向，机构尾盘操作信号
- ID: traj_20260603T052238Z | Expressions: `$close/$vwap-1`, `2*$close-$high-$low`
- Best RankIC=-0.0045 | RankICIR=-0.025 | ❌ REJECTED
- Library: 2 factors total
- Mechanism: CCI类指标，2C-H-L>0表示收盘偏向高位，尾盘买盘较强


## Iter 12 — original — 换手率代理：成交量与价格乘积的N日变化率，捕捉资金活跃度
- ID: traj_20260603T052252Z | Expressions: `Slope($volume,5)/(Mean($volume,20)+1)`, `(Mean($volume,5)-Mean($volume,20))/Std($volum`
- Best RankIC=-0.0050 | RankICIR=-0.040 | ❌ REJECTED
- Library: 2 factors total
- Mechanism: 成交量突然增加（换手率飙升）往往是主力进出场信号，需配合价格方向判断意图


## Iter 13 — mutation — MUTATION-波动率方向性：区分波动率扩大时价格向上vs向下，捕捉定向信号
- ID: traj_20260603T052306Z | Expressions: `Sign($close-Ref($close,1))*Std($close,5)/Mean`, `If(Greater($close,Mean($close,5)),Std($close,`
- Best RankIC=-0.0013 | RankICIR=-0.007 | ❌ REJECTED
- Library: 2 factors total
- Mechanism: 向上突破时的高波动率与向下突破时含义不同，方向性波动率分离两类情况


## Iter 14 — mutation — MUTATION-量价背离强度：量价不一致的程度和持续性
- ID: traj_20260603T052318Z | Expressions: `Mean(($close-Ref($close,1))*($volume-Ref($vol`, `Corr(Sign($close-Ref($close,1)),Sign($volume-`
- Best RankIC=-0.0126 | RankICIR=-0.108 | ✅ ACCEPTED
- Library: 3 factors total
- Mechanism: 量价背离天数越多，累积的不平衡压力越大，最终方向性修复的幅度也越大


## Iter 15 — mutation — MUTATION-日内结构持续性：连续多日日内结构方向的一致性
- ID: traj_20260603T052332Z | Expressions: `Mean(($close-$open)/($high-$low+0.001),5)`, `Sum(Greater($close,$open),5)/5`
- Best RankIC=-0.0157 | RankICIR=-0.070 | ❌ REJECTED
- Library: 3 factors total
- Mechanism: 连续多日阳线（收盘高于开盘）表示持续买压，但也可能是超买信号


## Iter 16 — mutation — MUTATION-成交额异常与价格方向的交叉：量增时价格的涨跌情况
- ID: traj_20260603T052346Z | Expressions: `If(Greater($volume*$close,Mean($volume*$close`, `Sign($close-Ref($close,1))*Log($volume*$close`
- Best RankIC=-0.0033 | RankICIR=-0.022 | ❌ REJECTED
- Library: 3 factors total
- Mechanism: 量增价涨是真正的需求增加；量增价跌是供给过剩或主力出货


## Iter 17 — mutation — MUTATION-%B极值信号：处于极端位置（高于0.9或低于0.1）时的信号
- ID: traj_20260603T052359Z | Expressions: `Power($close-Min($close,20),2)/(Power(Max($cl`, `Abs(($close-Min($close,20))/(Max($close,20)-M`
- Best RankIC=-0.0053 | RankICIR=-0.027 | ❌ REJECTED
- Library: 3 factors total
- Mechanism: 极端价格位置的非线性效应：越接近极端，均值回归压力越大


## Iter 18 — mutation — MUTATION-开盘缺口回补：跳空后当日收盘是否回补缺口
- ID: traj_20260603T052413Z | Expressions: `If(Greater($open,Ref($close,1)),Min($open-Ref`, `($close-$open)/Abs($open-Ref($close,1)+0.001)`
- Best RankIC=+0.0006 | RankICIR=+0.005 | ❌ REJECTED
- Library: 3 factors total
- Mechanism: 跳空后当日价格走势反映了市场对缺口的真实看法：回补说明动力不足


## Iter 19 — mutation — MUTATION-赢率与波动率的比率：风险调整后的趋势持续性
- ID: traj_20260603T052426Z | Expressions: `Sum(Greater($close-Ref($close,1),0),10)/10/St`, `Sum(Greater($close-Ref($close,1),0),5)/5/(Std`
- Best RankIC=-0.0200 | RankICIR=-0.102 | ✅ ACCEPTED
- Library: 4 factors total
- Mechanism: 高赢率本身不够，必须是在低波动率环境下的高赢率才代表真正强势


## Iter 20 — mutation — MUTATION-换手率加速度：成交量变化率的变化，二阶导数信号
- ID: traj_20260603T052440Z | Expressions: `Delta(Mean($volume,3)/Mean($volume,20),5)/(Me`, `Slope(Log($volume/Mean($volume,20)+1),5)`
- Best RankIC=-0.0031 | RankICIR=-0.025 | ❌ REJECTED
- Library: 4 factors total
- Mechanism: 成交量加速增加往往早于价格突破，提前捕捉资金进入节奏


## Iter 21 — crossover — CROSSOVER-波动率×量价：高波动率下的量价背离，双重确认的反转信号
- ID: traj_20260603T052454Z | Expressions: `Std($close,5)/Mean($close,5)*Corr($close,$vol`, `(($high-$low)/Ref($close,1))*Sign(Mean($close`
- Best RankIC=-0.0230 | RankICIR=-0.147 | ✅ ACCEPTED
- Library: 5 factors total
- Mechanism: 波动率高的同时量价背离，双重信号叠加的反转信号比单一信号更可靠


## 🏁 全量回测结果
- 因子数: 0 → 5 accepted
- Sharpe=-0.610 | Ann=-6.84% | MDD=-6.83% | IR=-2.202
- 基线(Alpha158): Sharpe=-0.77, Ann=-6.16%


## Iter 22 — crossover — CROSSOVER-尾盘力量×成交量：尾盘方向得到成交量支持的真实买卖意愿
- ID: traj_20260603T052543Z | Expressions: `(2*$close-$high-$low)*$volume/Mean($volume,10`, `(2*$close-$high-$low)/($high-$low+0.001)*Log(`
- Best RankIC=-0.0038 | RankICIR=-0.021 | ❌ REJECTED
- Library: 5 factors total
- Mechanism: 尾盘力量（量能支持）代表机构的真实意图，比单纯的尾盘价格更可信


## Iter 23 — crossover — CROSSOVER-赢率×成交额异常：持续上涨时成交额放大的质量验证
- ID: traj_20260603T052557Z | Expressions: `Sum(Greater($close-Ref($close,1),0),5)/5*($vo`, `Mean(Sign($close-Ref($close,1)),5)*Mean($volu`
- Best RankIC=-0.0030 | RankICIR=-0.028 | ❌ REJECTED
- Library: 5 factors total
- Mechanism: 量增配合的持续上涨（质量动量）vs无量空涨，前者更可持续


## Iter 24 — crossover — CROSSOVER-振幅×换手率：成交活跃度与价格波动的联合衡量
- ID: traj_20260603T052610Z | Expressions: `($high-$low)/Ref($close,1)*$volume/Mean($volu`, `Mean(($high-$low)*$volume/Mean($volume,20),3)`
- Best RankIC=-0.0179 | RankICIR=-0.103 | ✅ ACCEPTED
- Library: 6 factors total
- Mechanism: 高活跃度（大振幅+高换手）往往是主力活跃的信号，方向不确定但确认资金关注


## Iter 25 — crossover — CROSSOVER-%B×成交量一致性：价格位置与量价健康度的融合
- ID: traj_20260603T052624Z | Expressions: `($close-Min($close,20))/(Max($close,20)-Min($`, `(1-($close-Min($close,10))/(Max($close,10)-Mi`
- Best RankIC=-0.0110 | RankICIR=-0.085 | ❌ REJECTED
- Library: 6 factors total
- Mechanism: 价格处于低位且量价健康（量价配合好）是最佳买点；高位且量价背离是卖出信号


## Iter 26 — original — 相对强弱：近期N日收益减去全市场中位数，截面相对表现
- ID: traj_20260603T052637Z | Expressions: `$close/Ref($close,10)-1`, `$close/Ref($close,5)-1`
- Best RankIC=-0.0145 | RankICIR=-0.073 | ❌ REJECTED
- Library: 6 factors total
- Mechanism: 相对收益（超额收益）代表个股的超额表现，更直接地测量alpha能力


## Iter 27 — original — 价格动量的非线性：动量的绝对值vs符号分开处理
- ID: traj_20260603T052651Z | Expressions: `Abs($close/Ref($close,10)-1)`, `Power(Abs($close/Ref($close,20)-1),0.5)*Sign(`
- Best RankIC=-0.0107 | RankICIR=-0.065 | ❌ REJECTED
- Library: 6 factors total
- Mechanism: 动量信号的非线性变换可能比线性更能捕捉市场的实际反应，大幅涨跌与小幅波动不应等权


## Iter 28 — mutation — MUTATION-多周期量价背离聚合：3/5/10日量价背离的一致性
- ID: traj_20260603T052704Z | Expressions: `Mean(Corr($close,$volume,3),1)*Mean(Corr($clo`, `(Corr($close,$volume,3)+Corr($close,$volume,5`
- Best RankIC=-0.0140 | RankICIR=-0.104 | ✅ ACCEPTED
- Library: 7 factors total
- Mechanism: 多周期量价关系的一致性比单一周期更稳健，三个周期同向时信号更强


## Iter 29 — mutation — MUTATION-开盘缺口累积：近N日缺口方向的累积
- ID: traj_20260603T052718Z | Expressions: `Mean($open/Ref($close,1)-1,5)`, `Sum(Sign($open/Ref($close,1)-1),10)`
- Best RankIC=+0.0046 | RankICIR=+0.043 | ❌ REJECTED
- Library: 7 factors total
- Mechanism: 持续同向的开盘缺口反映市场情绪的持续性，可作为趋势确认或超买超卖信号


## Iter 30 — crossover — CROSSOVER-成交量一致性×赢率：双重确认的趋势信号
- ID: traj_20260603T052732Z | Expressions: `Mean(Sign($close-Ref($close,1)),10)*Mean(Sign`, `Sum(Greater($close,Ref($close,1)),5)/5*Corr(S`
- Best RankIC=-0.0143 | RankICIR=-0.119 | ✅ ACCEPTED
- Library: 8 factors total
- Mechanism: 价格方向和量价配合双重确认的趋势，是最可靠的趋势延续信号


## 🏁 全量回测结果
- 因子数: 0 → 8 accepted
- Sharpe=-0.478 | Ann=-5.68% | MDD=-6.60% | IR=-2.077
- 基线(Alpha158): Sharpe=-0.77, Ann=-6.16%

