# AlphaForge Factor Evolution Log

## Best Full Backtest
- Sharpe: N/A | No full backtests yet

## Factor Library Summary
- Total accepted factors: 0

---

## Iter 01 — original — 短期价格动量：5日/20日均线偏离度，捕捉近期趋势
- 表达式: `Mean($close,5)/Mean($close,20)-1`, `Mean($close,10)/Mean($close,60)-1`
- RankIC: -0.0089 | RankICIR: -0.043 | REJECT (0个接受)
- 假设: 短期价格动量：5日/20日均线偏离度，捕捉近期趋势


## Iter 02 — original — 量价同步性：价格与成交量的相关性，判断趋势真实性
- 表达式: `Corr($close,$volume,10)`, `Mean($volume,5)/Mean($volume,20)-1`
- RankIC: -0.0176 | RankICIR: -0.122 | REJECT (0个接受)
- 假设: 量价同步性：价格与成交量的相关性，判断趋势真实性


## Iter 03 — original — 波动率归一化：短期波动相对长期波动的比值
- 表达式: `Std($close,20)/Mean($close,20)`, `Std($close,5)/Std($close,20)`
- RankIC: -0.0157 | RankICIR: -0.072 | REJECT (0个接受)
- 假设: 波动率归一化：短期波动相对长期波动的比值


## Iter 04 — original — Z分数动量：收益标准化衡量强势程度
- 表达式: `($close-Ref($close,20))/Std($close,20)`, `($close-Ref($close,5))/Std($close,5)`
- RankIC: -0.0087 | RankICIR: -0.048 | REJECT (0个接受)
- 假设: Z分数动量：收益标准化衡量强势程度


## Iter 05 — original — 日内价格结构：波动幅度与方向信号
- 表达式: `($high-$low)/Ref($close,1)`, `($close-$open)/($high-$low+0.001)`
- RankIC: -0.0225 | RankICIR: -0.109 | REJECT (0个接受)
- 假设: 日内价格结构：波动幅度与方向信号


## Iter 06 — original — 价格趋势斜率：线性回归斜率标准化
- 表达式: `Slope($close,20)/Mean($close,20)`, `Slope($close,10)/Mean($close,10)`
- RankIC: -0.0106 | RankICIR: -0.052 | REJECT (0个接受)
- 假设: 价格趋势斜率：线性回归斜率标准化


## Iter 07 — original — 均值回归偏离：价格偏离均线的幅度
- 表达式: `$close/Mean($close,10)-1`, `$close/Mean($close,5)-1`
- RankIC: -0.0138 | RankICIR: -0.070 | REJECT (0个接受)
- 假设: 均值回归偏离：价格偏离均线的幅度


## Iter 08 — original — 相对强弱位置：在近20日高低点中的相对位置（类Bollinger %B）
- 表达式: `($close-Min($close,20))/(Max($close,20)-Min($close,20)+0.001)`
- RankIC: -0.0053 | RankICIR: -0.027 | REJECT (0个接受)
- 假设: 相对强弱位置：在近20日高低点中的相对位置（类Bollinger %B）


## Iter 09 — original — VWAP偏离：收盘价相对均价的偏离，捕捉流动性视角的价格信号
- 表达式: `$close/$vwap-1`, `Mean($close,5)/Mean($vwap,5)-1`
- RankIC: -0.0112 | RankICIR: -0.058 | REJECT (0个接受)
- 假设: VWAP偏离：收盘价相对均价的偏离，捕捉流动性视角的价格信号


## Iter 10 — original — 成交额动量：成交额变化捕捉资金进出信号
- 表达式: `$volume*$close/Mean($volume*$close,20)-1`
- RankIC: -0.0049 | RankICIR: -0.034 | REJECT (0个接受)
- 假设: 成交额动量：成交额变化捕捉资金进出信号


## Iter 11 — mutation — 动量×成交量加权：动量信号乘以成交量确认度（正交于纯价格动量）
- 表达式: `Mean($close,5)/Mean($close,20)*Mean($volume,5)/Mean($volume,20)`, `Corr(Delta($close,1),$volume,10)`
- RankIC: -0.0052 | RankICIR: -0.037 | REJECT (0个接受)
- 假设: 动量×成交量加权：动量信号乘以成交量确认度（正交于纯价格动量）


## Iter 12 — mutation — 波动率调整动量：动量除以波动率，奖励低风险趋势
- 表达式: `(Mean($close,5)/Mean($close,20)-1)/Std($close,20)`, `($close-Ref($close,10))/(Std($close,20)+0.001)`
- RankIC: -0.0070 | RankICIR: -0.037 | REJECT (0个接受)
- 假设: 波动率调整动量：动量除以波动率，奖励低风险趋势


## Iter 13 — mutation — 成交量加速度：成交量的二阶导数，捕捉资金涌入加速
- 表达式: `Delta(Mean($volume,5),5)/Mean($volume,20)`, `Slope($volume,5)/Mean($volume,20)`
- RankIC: -0.0049 | RankICIR: -0.040 | REJECT (0个接受)
- 假设: 成交量加速度：成交量的二阶导数，捕捉资金涌入加速


## Iter 14 — mutation — 价格反转信号：短期过涨过跌的均值回归（正交于动量）
- 表达式: `Ref($close,1)/$close-1`, `Ref(Mean($close,3),3)/Mean($close,3)-1`
- RankIC: +0.0156 | RankICIR: +0.080 | REJECT (0个接受)
- 假设: 价格反转信号：短期过涨过跌的均值回归（正交于动量）


## Iter 15 — mutation — 高频波幅比：日内振幅标准化，捕捉流动性和操纵信号
- 表达式: `Std(($high-$low)/Ref($close,1),20)/Mean(($high-$low)/Ref($close,1),20)-1`
- RankIC: -0.0077 | RankICIR: -0.061 | REJECT (0个接受)
- 假设: 高频波幅比：日内振幅标准化，捕捉流动性和操纵信号


## Iter 16 — crossover — 动量×价量：将价格趋势与量价背离融合，识别可靠趋势
- 表达式: `(Mean($close,5)/Mean($close,20)-1)*Sign(Corr($close,$volume,10))`, `Mean($close,5)/Mean($close,20)*Greater(Mean($volume,5)/Mean($volume,20),1)`
- RankIC: -0.0061 | RankICIR: -0.036 | REJECT (0个接受)
- 假设: 动量×价量：将价格趋势与量价背离融合，识别可靠趋势


## Iter 17 — crossover — Z分数×反转融合：趋势强度与短期超买超卖结合
- 表达式: `($close-Ref($close,20))/Std($close,20)-($close/Mean($close,5)-1)*5`
- RankIC: -0.0075 | RankICIR: -0.037 | REJECT (0个接受)
- 假设: Z分数×反转融合：趋势强度与短期超买超卖结合


## Iter 18 — original — 开盘缺口信号：今日开盘相对昨日收盘的跳空方向
- 表达式: `$open/Ref($close,1)-1`, `Sign($open/Ref($close,1)-1)*Abs($close-$open)/Ref($close,1)`
- RankIC: +0.0062 | RankICIR: +0.044 | REJECT (0个接受)
- 假设: 开盘缺口信号：今日开盘相对昨日收盘的跳空方向


## Iter 19 — original — 长期动量+短期反转：12月动量减去1月动量（经典Jegadeesh-Titman
- 表达式: `Mean($close,5)/Mean($close,60)-Mean($close,1)/Mean($close,5)`
- RankIC: -0.0066 | RankICIR: -0.030 | REJECT (0个接受)
- 假设: 长期动量+短期反转：12月动量减去1月动量（经典Jegadeesh-Titman变体）


## Iter 20 — crossover — 量价综合：成交额的动量斜率，融合价格趋势信息
- 表达式: `Slope($volume*$close,10)/(Mean($volume*$close,20)+0.001)`
- RankIC: -0.0057 | RankICIR: -0.042 | REJECT (0个接受)
- 假设: 量价综合：成交额的动量斜率，融合价格趋势信息

