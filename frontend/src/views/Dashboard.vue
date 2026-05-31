<template>
  <div class="dashboard">
    <!-- KPI Cards -->
    <el-row :gutter="16" class="kpi-row">
      <el-col :span="6" v-for="kpi in kpiCards" :key="kpi.label">
        <el-card shadow="hover" class="kpi-card">
          <div class="kpi-label">{{ kpi.label }}</div>
          <div class="kpi-value" :class="kpi.colorClass">{{ kpi.value }}</div>
          <div v-if="kpi.subtext" class="kpi-sub">{{ kpi.subtext }}</div>
        </el-card>
      </el-col>
    </el-row>

    <!-- Return Curve + Recent Activity -->
    <el-row :gutter="16" class="mt-16">
      <el-col :span="16">
        <el-card shadow="never">
          <template #header>
            <div class="card-header-row">
              <span class="card-title">净值走势 (近90天)</span>
              <el-button size="small" text @click="loadDashboardData">刷新</el-button>
            </div>
          </template>
          <ReturnCurveChart
            v-if="returnCurveData.length > 0"
            :data="returnCurveData"
            :height="280"
            title="组合净值"
          />
          <el-empty v-else description="暂无回测数据" style="padding: 60px 0" />
        </el-card>
      </el-col>

      <el-col :span="8">
        <el-card shadow="never">
          <template #header><span class="card-title">最近策略配置</span></template>
          <div v-if="strategyStore.strategies.length > 0">
            <div
              v-for="s in strategyStore.strategies.slice(0, 6)"
              :key="s.name"
              class="strategy-item"
            >
              <el-tag size="small" type="info">{{ s.category ?? s.source ?? 'built_in' }}</el-tag>
              <span class="strategy-name">{{ s.name }}</span>
            </div>
          </div>
          <el-empty v-else description="暂无策略" style="padding: 20px 0" />
        </el-card>
      </el-col>
    </el-row>

    <!-- Recent Backtest Runs + Recent Experiments -->
    <el-row :gutter="16" class="mt-16">
      <el-col :span="12">
        <el-card shadow="never">
          <template #header>
            <div class="card-header-row">
              <span class="card-title">最近回测</span>
              <el-button size="small" text @click="$router.push('/backtest')">查看全部</el-button>
            </div>
          </template>
          <el-table
            :data="backtestStore.runs.slice(0, 5)"
            size="small"
            stripe
            v-loading="backtestStore.loading"
          >
            <el-table-column prop="strategy_name" label="策略" min-width="120" show-overflow-tooltip />
            <el-table-column prop="status" label="状态" width="85">
              <template #default="{ row }">
                <el-tag :type="runStatusTagType(row.status)" size="small">
                  {{ runStatusLabel(row.status) }}
                </el-tag>
              </template>
            </el-table-column>
            <el-table-column label="总收益" width="90">
              <template #default="{ row }">
                <span
                  v-if="row.metrics?.total_return != null"
                  :class="row.metrics.total_return >= 0 ? 'text-green' : 'text-red'"
                >
                  {{ (row.metrics.total_return * 100).toFixed(2) }}%
                </span>
                <span v-else class="text-muted">--</span>
              </template>
            </el-table-column>
            <el-table-column prop="created_at" label="时间" width="100">
              <template #default="{ row }">{{ row.created_at?.slice(0, 10) ?? '--' }}</template>
            </el-table-column>
          </el-table>
        </el-card>
      </el-col>

      <el-col :span="12">
        <el-card shadow="never">
          <template #header>
            <div class="card-header-row">
              <span class="card-title">最近实验</span>
              <el-button size="small" text @click="$router.push('/research')">查看全部</el-button>
            </div>
          </template>
          <el-table
            :data="researchStore.experiments.slice(0, 5)"
            size="small"
            stripe
            v-loading="researchStore.loading"
          >
            <el-table-column prop="name" label="实验名称" min-width="140" show-overflow-tooltip />
            <el-table-column prop="model_type" label="模型" width="90">
              <template #default="{ row }">
                <el-tag size="small">{{ row.model_type }}</el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="status" label="状态" width="85">
              <template #default="{ row }">
                <el-tag :type="expStatusTagType(row.status)" size="small">
                  {{ expStatusLabel(row.status) }}
                </el-tag>
              </template>
            </el-table-column>
            <el-table-column label="IC" width="80">
              <template #default="{ row }">
                <span v-if="row.metrics?.ic != null">{{ row.metrics.ic.toFixed(4) }}</span>
                <span v-else class="text-muted">--</span>
              </template>
            </el-table-column>
          </el-table>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted } from 'vue'
import { useBacktestStore } from '@/stores/backtest'
import { useResearchStore } from '@/stores/research'
import { useStrategyStore } from '@/stores/strategy'
import ReturnCurveChart from '@/components/charts/ReturnCurveChart.vue'

const backtestStore = useBacktestStore()
const researchStore = useResearchStore()
const strategyStore = useStrategyStore()

// Derive KPI cards from the most recent completed backtest run
const latestCompletedRun = computed(() =>
  backtestStore.runs.find((r) => r.status === 'completed')
)

const kpiCards = computed(() => {
  const m = latestCompletedRun.value?.metrics
  return [
    {
      label: '最近回测总收益',
      value: m?.total_return != null
        ? `${(m.total_return * 100).toFixed(2)}%`
        : '--',
      colorClass: m?.total_return != null
        ? (m.total_return >= 0 ? 'text-green' : 'text-red')
        : '',
      subtext: latestCompletedRun.value?.strategy_name ?? '',
    },
    {
      label: '年化收益率',
      value: m?.annual_return != null
        ? `${(m.annual_return * 100).toFixed(2)}%`
        : '--',
      colorClass: m?.annual_return != null
        ? (m.annual_return >= 0 ? 'text-green' : 'text-red')
        : '',
      subtext: '',
    },
    {
      label: 'Sharpe Ratio',
      value: m?.sharpe_ratio != null ? m.sharpe_ratio.toFixed(3) : '--',
      colorClass: m?.sharpe_ratio != null ? (m.sharpe_ratio >= 1 ? 'text-green' : '') : '',
      subtext: '',
    },
    {
      label: '最大回撤',
      value: m?.max_drawdown != null
        ? `${(m.max_drawdown * 100).toFixed(2)}%`
        : '--',
      colorClass: 'text-red',
      subtext: '',
    },
  ]
})

// Return curve: use current result if available, otherwise derive from runs
const returnCurveData = computed(() => {
  if (backtestStore.currentResult?.daily_returns?.length) {
    return backtestStore.currentResult.daily_returns.map((d) => ({
      date: d.date,
      value: d.value,
    }))
  }
  return []
})

function runStatusLabel(s: string): string {
  const map: Record<string, string> = {
    pending: '等待中', running: '运行中', completed: '已完成', failed: '失败',
  }
  return map[s] ?? s
}
function runStatusTagType(s: string): '' | 'success' | 'info' | 'warning' | 'danger' {
  const map: Record<string, '' | 'success' | 'info' | 'warning' | 'danger'> = {
    pending: 'info', running: 'warning', completed: 'success', failed: 'danger',
  }
  return map[s] ?? 'info'
}
function expStatusLabel(s: string): string {
  const map: Record<string, string> = {
    pending: '等待中', running: '运行中', completed: '已完成', failed: '失败',
  }
  return map[s] ?? s
}
function expStatusTagType(s: string): '' | 'success' | 'info' | 'warning' | 'danger' {
  const map: Record<string, '' | 'success' | 'info' | 'warning' | 'danger'> = {
    pending: 'info', running: 'warning', completed: 'success', failed: 'danger',
  }
  return map[s] ?? 'info'
}

async function loadDashboardData() {
  await Promise.all([
    backtestStore.loadRuns(),
    researchStore.loadExperiments(),
    strategyStore.loadStrategies(),
  ])
}

onMounted(() => {
  loadDashboardData()
})
</script>

<style scoped>
.dashboard {
  padding: 16px;
}
.kpi-row {
  margin-bottom: 4px;
}
.kpi-card {
  text-align: center;
  padding: 8px 0;
}
.kpi-label {
  font-size: 13px;
  color: var(--el-text-color-secondary);
  margin-bottom: 8px;
}
.kpi-value {
  font-size: 26px;
  font-weight: 700;
  color: var(--el-text-color-primary);
  line-height: 1.2;
}
.kpi-sub {
  font-size: 11px;
  color: var(--el-text-color-placeholder);
  margin-top: 4px;
}
.mt-16 {
  margin-top: 16px;
}
.card-title {
  font-weight: 600;
  font-size: 15px;
}
.card-header-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.strategy-item {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 0;
  border-bottom: 1px solid var(--el-border-color-lighter);
}
.strategy-name {
  font-size: 13px;
  color: var(--el-text-color-primary);
}
.text-green { color: #67c23a; }
.text-red   { color: #f56c6c; }
.text-muted { color: var(--el-text-color-placeholder); }
</style>
