<template>
  <div ref="chartRef" :style="{ width: '100%', height: height + 'px' }"></div>
</template>

<script setup lang="ts">
import { ref, watch, onMounted, onUnmounted } from 'vue'
import * as echarts from 'echarts/core'
import { CandlestickChart, BarChart } from 'echarts/charts'
import {
  GridComponent,
  TooltipComponent,
  DataZoomComponent,
  LegendComponent,
} from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import type { Bar } from '@/types'

echarts.use([CandlestickChart, BarChart, GridComponent, TooltipComponent, DataZoomComponent, LegendComponent, CanvasRenderer])

const props = withDefaults(defineProps<{
  data: Bar[]
  height?: number
  symbol?: string
}>(), {
  height: 400,
  symbol: '',
})

const chartRef = ref<HTMLDivElement | null>(null)
let chartInstance: echarts.ECharts | null = null

function buildOption() {
  const dates = props.data.map((d) => {
    const raw = d.date
    return typeof raw === 'string' ? raw : new Date(raw).toISOString().slice(0, 10)
  })
  const ohlc = props.data.map((d) => [d.open, d.close, d.low, d.high])
  const volumes = props.data.map((d) => d.volume)

  return {
    tooltip: { trigger: 'axis', axisPointer: { type: 'cross' } },
    legend: { data: [props.symbol || 'K线', '成交量'], top: 5 },
    grid: [
      { left: 60, right: 20, top: 40, bottom: '35%' },
      { left: 60, right: 20, top: '68%', bottom: 60 },
    ],
    xAxis: [
      {
        type: 'category',
        data: dates,
        scale: true,
        gridIndex: 0,
        axisLabel: { show: false },
      },
      {
        type: 'category',
        data: dates,
        scale: true,
        gridIndex: 1,
        axisLabel: { rotate: 30, fontSize: 10 },
      },
    ],
    yAxis: [
      { scale: true, gridIndex: 0 },
      { scale: true, gridIndex: 1, axisLabel: { formatter: (v: number) => (v / 1e8).toFixed(1) + '亿' } },
    ],
    dataZoom: [
      { type: 'inside', xAxisIndex: [0, 1], start: 60, end: 100 },
      { type: 'slider', xAxisIndex: [0, 1], bottom: 5 },
    ],
    series: [
      {
        name: props.symbol || 'K线',
        type: 'candlestick',
        xAxisIndex: 0,
        yAxisIndex: 0,
        data: ohlc,
        itemStyle: {
          color: '#ef5350',
          color0: '#26a69a',
          borderColor: '#ef5350',
          borderColor0: '#26a69a',
        },
      },
      {
        name: '成交量',
        type: 'bar',
        xAxisIndex: 1,
        yAxisIndex: 1,
        data: volumes,
        itemStyle: { color: '#90a4ae' },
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

watch(() => props.data, updateChart, { deep: true })

onUnmounted(() => {
  window.removeEventListener('resize', handleResize)
  chartInstance?.dispose()
  chartInstance = null
})
</script>
