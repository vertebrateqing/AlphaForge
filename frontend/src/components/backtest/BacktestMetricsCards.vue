<template>
  <el-row :gutter="16">
    <el-col :span="6" v-for="card in cards" :key="card.label">
      <el-card shadow="never" class="metric-card">
        <div class="metric-label">{{ card.label }}</div>
        <div
          class="metric-value"
          :class="{
            positive: card.positive === true,
            negative: card.positive === false,
          }"
        >
          {{ card.formatted }}
        </div>
      </el-card>
    </el-col>
  </el-row>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import type { BacktestMetrics } from '@/types'

const props = defineProps<{
  metrics: BacktestMetrics
}>()

function pct(v: number | undefined) {
  if (v == null) return '--'
  return `${(v * 100).toFixed(2)}%`
}

function num(v: number | undefined, digits = 3) {
  if (v == null) return '--'
  return v.toFixed(digits)
}

const cards = computed(() => {
  const m = props.metrics
  const totalReturn = m.total_return ?? m.totalReturn
  const annualReturn = m.annual_return ?? m.annualReturn
  const sharpe = m.sharpe_ratio ?? m.sharpeRatio
  const maxDD = m.max_drawdown ?? m.maxDrawdown
  const winRate = m.win_rate ?? m.winRate
  const calmar = m.calmar_ratio
  const volatility = m.volatility
  const profitFactor = m.profit_factor ?? m.profitFactor

  return [
    {
      label: '总收益率',
      formatted: pct(totalReturn),
      positive: totalReturn != null ? totalReturn >= 0 : undefined,
    },
    {
      label: '年化收益率',
      formatted: pct(annualReturn),
      positive: annualReturn != null ? annualReturn >= 0 : undefined,
    },
    {
      label: 'Sharpe Ratio',
      formatted: num(sharpe),
      positive: sharpe != null ? sharpe >= 1 : undefined,
    },
    {
      label: '最大回撤',
      formatted: pct(maxDD),
      positive: false,
    },
    {
      label: '胜率',
      formatted: pct(winRate),
      positive: winRate != null ? winRate >= 0.5 : undefined,
    },
    {
      label: 'Calmar Ratio',
      formatted: num(calmar),
      positive: calmar != null ? calmar >= 1 : undefined,
    },
    {
      label: '年化波动率',
      formatted: pct(volatility),
      positive: undefined,
    },
    {
      label: '盈亏比',
      formatted: num(profitFactor),
      positive: profitFactor != null ? profitFactor >= 1.5 : undefined,
    },
  ]
})
</script>

<style scoped>
.metric-card {
  margin-bottom: 12px;
}
.metric-label {
  font-size: 12px;
  color: var(--el-text-color-secondary);
  margin-bottom: 6px;
}
.metric-value {
  font-size: 20px;
  font-weight: 700;
  color: var(--el-text-color-primary);
}
.metric-value.positive {
  color: #67c23a;
}
.metric-value.negative {
  color: #f56c6c;
}
</style>
