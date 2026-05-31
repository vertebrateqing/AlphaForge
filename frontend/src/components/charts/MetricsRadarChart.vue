<template>
  <div ref="chartRef" :style="{ width: '100%', height: height + 'px' }"></div>
</template>

<script setup lang="ts">
import { ref, watch, onMounted, onUnmounted } from 'vue'
import * as echarts from 'echarts/core'
import { RadarChart } from 'echarts/charts'
import { TooltipComponent, LegendComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import type { ExperimentRecord } from '@/types'

echarts.use([RadarChart, TooltipComponent, LegendComponent, CanvasRenderer])

const props = withDefaults(defineProps<{
  experiments: ExperimentRecord[]
  height?: number
}>(), {
  height: 350,
})

const chartRef = ref<HTMLDivElement | null>(null)
let chartInstance: echarts.ECharts | null = null

const RADAR_DIMS = ['IC', 'ICIR', 'Sharpe', 'MaxDD']
const DIM_KEYS: Record<string, string> = {
  IC: 'ic',
  ICIR: 'icir',
  Sharpe: 'sharpe_ratio',
  MaxDD: 'max_drawdown',
}

function safeAbs(v: number | undefined) {
  return Math.abs(v ?? 0)
}

function buildOption() {
  // compute per-dim max for indicator
  const maxValues: Record<string, number> = {}
  for (const dim of RADAR_DIMS) {
    const key = DIM_KEYS[dim]
    const vals = props.experiments.map((e) => safeAbs(e.metrics?.[key]))
    maxValues[dim] = Math.max(...vals, 0.01) * 1.2
  }

  const indicator = RADAR_DIMS.map((dim) => ({ name: dim, max: maxValues[dim] }))

  const seriesData = props.experiments.map((exp) => ({
    name: exp.name,
    value: RADAR_DIMS.map((dim) => safeAbs(exp.metrics?.[DIM_KEYS[dim]])),
  }))

  return {
    tooltip: { trigger: 'item' },
    legend: {
      data: props.experiments.map((e) => e.name),
      bottom: 0,
    },
    radar: {
      indicator,
      radius: '65%',
    },
    series: [
      {
        type: 'radar',
        data: seriesData,
      },
    ],
  }
}

function updateChart() {
  if (chartInstance) {
    chartInstance.setOption(buildOption(), true)
  }
}

onMounted(() => {
  if (chartRef.value) {
    chartInstance = echarts.init(chartRef.value)
    updateChart()
  }
  window.addEventListener('resize', handleResize)
})

function handleResize() {
  chartInstance?.resize()
}

watch(() => props.experiments, updateChart, { deep: true })

onUnmounted(() => {
  window.removeEventListener('resize', handleResize)
  chartInstance?.dispose()
  chartInstance = null
})
</script>
