<template>
  <div class="backtest-page">
    <el-row :gutter="16">
      <!-- Left: Config Panel -->
      <el-col :span="8">
        <el-card class="config-card">
          <template #header>
            <span class="card-title">回测配置</span>
          </template>
          <el-form
            ref="formRef"
            :model="form"
            :rules="rules"
            label-width="100px"
            size="small"
          >
            <el-form-item label="策略" prop="strategy_name">
              <el-select
                v-model="form.strategy_name"
                placeholder="选择策略"
                style="width: 100%"
                @change="onStrategyChange"
                :loading="strategyStore.loading"
              >
                <el-option
                  v-for="s in strategyStore.strategies"
                  :key="s.name"
                  :label="s.category ? `${s.name} (${s.category})` : s.name"
                  :value="s.name"
                />
              </el-select>
            </el-form-item>

            <!-- Dynamic Params Editor -->
            <template v-if="selectedStrategy">
              <el-divider content-position="left">策略参数</el-divider>
              <el-form-item
                v-for="param in selectedStrategy.params_schema"
                :key="param.name"
                :label="param.name"
              >
                <el-input-number
                  v-if="param.param_type === 'int' || param.param_type === 'float'"
                  v-model="form.strategy_params[param.name] as number"
                  :min="param.min"
                  :max="param.max"
                  :step="param.param_type === 'int' ? 1 : 0.01"
                  :precision="param.param_type === 'int' ? 0 : 4"
                  style="width: 100%"
                />
                <el-switch
                  v-else-if="param.param_type === 'bool'"
                  v-model="form.strategy_params[param.name] as boolean"
                />
                <el-select
                  v-else-if="param.choices && param.choices.length > 0"
                  v-model="form.strategy_params[param.name]"
                  style="width: 100%"
                >
                  <el-option
                    v-for="c in param.choices"
                    :key="String(c)"
                    :label="String(c)"
                    :value="c"
                  />
                </el-select>
                <el-input
                  v-else
                  v-model="form.strategy_params[param.name] as string"
                />
                <div v-if="param.description" class="param-desc">{{ param.description }}</div>
              </el-form-item>
              <el-divider />
            </template>

            <el-form-item label="股票池" prop="universe">
              <el-select
                v-model="form.universePreset"
                placeholder="选择预设或自定义"
                style="width: 100%"
                @change="onUniversePresetChange"
              >
                <el-option label="沪深300" value="CSI300" />
                <el-option label="中证500" value="CSI500" />
                <el-option label="中证1000" value="CSI1000" />
                <el-option label="自定义" value="custom" />
              </el-select>
              <el-input
                v-if="form.universePreset === 'custom'"
                v-model="form.universeCustom"
                placeholder="逗号分隔, 如 000001.SZ,600036.SH"
                style="margin-top: 6px"
                type="textarea"
                :rows="2"
              />
            </el-form-item>

            <el-form-item label="回测区间" prop="dateRange">
              <el-date-picker
                v-model="form.dateRange"
                type="daterange"
                range-separator="~"
                start-placeholder="开始日期"
                end-placeholder="结束日期"
                value-format="YYYY-MM-DD"
                style="width: 100%"
              />
            </el-form-item>

            <el-form-item label="初始资金" prop="initial_capital">
              <el-input-number
                v-model="form.initial_capital"
                :min="10000"
                :step="100000"
                :precision="0"
                style="width: 100%"
              />
            </el-form-item>

            <el-form-item label="手续费率" prop="commission_rate">
              <el-input-number
                v-model="form.commission_rate"
                :min="0"
                :max="0.01"
                :step="0.0001"
                :precision="4"
                style="width: 100%"
              />
            </el-form-item>

            <el-form-item>
              <el-button
                type="primary"
                @click="handleRun"
                :loading="running"
                style="width: 100%"
              >
                {{ running ? '回测运行中...' : '开始回测' }}
              </el-button>
            </el-form-item>
          </el-form>
        </el-card>
      </el-col>

      <!-- Right: Results Panel -->
      <el-col :span="16">
        <!-- Status Banner while running -->
        <el-alert
          v-if="currentRunStatus === 'pending' || currentRunStatus === 'running'"
          :title="`回测运行中... (${backtestStore.currentRun?.run_id ?? ''})`"
          type="info"
          :closable="false"
          show-icon
          style="margin-bottom: 12px"
        >
          <el-progress :percentage="runProgress" :striped="true" :striped-flow="true" :duration="10" />
        </el-alert>

        <el-alert
          v-if="currentRunStatus === 'failed'"
          title="回测失败"
          type="error"
          :closable="true"
          show-icon
          style="margin-bottom: 12px"
        />

        <!-- Metrics Cards -->
        <template v-if="backtestStore.currentResult">
          <BacktestMetricsCards
            :metrics="backtestStore.currentResult.metrics"
            style="margin-bottom: 16px"
          />

          <!-- Return Curve -->
          <el-card style="margin-bottom: 16px">
            <template #header>
              <span class="card-title">净值曲线</span>
            </template>
            <ReturnCurveChart
              :data="returnCurveData"
              :height="280"
            />
          </el-card>

          <!-- Drawdown Chart -->
          <el-card style="margin-bottom: 16px">
            <template #header>
              <span class="card-title">回撤曲线</span>
            </template>
            <DrawdownChart
              :data="drawdownData"
              :height="180"
            />
          </el-card>

          <!-- Trades Table -->
          <el-card style="margin-bottom: 16px">
            <template #header>
              <span class="card-title">交易记录</span>
            </template>
            <el-table
              :data="backtestStore.currentResult.trades"
              size="small"
              stripe
              max-height="300"
            >
              <el-table-column prop="date" label="日期" width="110" />
              <el-table-column prop="symbol" label="代码" width="100" />
              <el-table-column prop="side" label="方向" width="70">
                <template #default="{ row }">
                  <el-tag :type="row.side === 'buy' ? 'success' : 'danger'" size="small">
                    {{ row.side === 'buy' ? '买入' : '卖出' }}
                  </el-tag>
                </template>
              </el-table-column>
              <el-table-column prop="price" label="价格" width="90">
                <template #default="{ row }">{{ row.price?.toFixed(2) }}</template>
              </el-table-column>
              <el-table-column prop="quantity" label="数量" width="90" />
              <el-table-column prop="pnl" label="盈亏" width="100">
                <template #default="{ row }">
                  <span v-if="row.pnl != null" :class="row.pnl >= 0 ? 'text-green' : 'text-red'">
                    {{ row.pnl.toFixed(2) }}
                  </span>
                  <span v-else class="text-muted">--</span>
                </template>
              </el-table-column>
              <el-table-column prop="commission" label="手续费" width="90">
                <template #default="{ row }">{{ row.commission?.toFixed(2) }}</template>
              </el-table-column>
            </el-table>
          </el-card>
        </template>

        <el-empty
          v-else-if="!running"
          description="配置参数后点击「开始回测」"
          style="padding: 60px 0"
        />
      </el-col>
    </el-row>

    <!-- Run History -->
    <el-card style="margin-top: 16px">
      <template #header>
        <div class="card-header-row">
          <span class="card-title">历史回测</span>
          <el-button size="small" @click="backtestStore.loadRuns()">刷新</el-button>
        </div>
      </template>
      <el-table
        :data="backtestStore.runs"
        size="small"
        stripe
        v-loading="backtestStore.loading"
        @row-click="handleRunRowClick"
        style="cursor: pointer"
      >
        <el-table-column prop="run_id" label="Run ID" width="220" show-overflow-tooltip />
        <el-table-column prop="strategy_name" label="策略" width="140" />
        <el-table-column prop="status" label="状态" width="90">
          <template #default="{ row }">
            <el-tag :type="runStatusTagType(row.status)" size="small">
              {{ runStatusLabel(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="start_date" label="回测开始" width="110" />
        <el-table-column prop="end_date" label="回测结束" width="110" />
        <el-table-column label="总收益" width="100">
          <template #default="{ row }">
            <span v-if="row.metrics?.total_return != null"
              :class="row.metrics.total_return >= 0 ? 'text-green' : 'text-red'">
              {{ (row.metrics.total_return * 100).toFixed(2) }}%
            </span>
            <span v-else class="text-muted">--</span>
          </template>
        </el-table-column>
        <el-table-column label="Sharpe" width="90">
          <template #default="{ row }">
            {{ row.metrics?.sharpe_ratio?.toFixed(3) ?? '--' }}
          </template>
        </el-table-column>
        <el-table-column prop="created_at" label="创建时间" min-width="160">
          <template #default="{ row }">{{ row.created_at?.slice(0, 16) ?? '--' }}</template>
        </el-table-column>
      </el-table>
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted, onUnmounted } from 'vue'
import { ElMessage } from 'element-plus'
import type { FormInstance } from 'element-plus'
import { useBacktestStore } from '@/stores/backtest'
import { useStrategyStore } from '@/stores/strategy'
import type { StrategyInfo, DailyReturn } from '@/types'
import BacktestMetricsCards from '@/components/backtest/BacktestMetricsCards.vue'
import ReturnCurveChart from '@/components/charts/ReturnCurveChart.vue'
import DrawdownChart from '@/components/charts/DrawdownChart.vue'

const backtestStore = useBacktestStore()
const strategyStore = useStrategyStore()

const formRef = ref<FormInstance | null>(null)
const running = ref(false)
const runProgress = ref(30)

const UNIVERSE_MAP: Record<string, string[]> = {
  CSI300: ['000300.SH'],
  CSI500: ['000905.SH'],
  CSI1000: ['000852.SH'],
}

const form = ref({
  strategy_name: '',
  strategy_params: {} as Record<string, unknown>,
  universePreset: 'CSI300',
  universeCustom: '',
  dateRange: ['2020-01-01', '2023-12-31'] as [string, string],
  initial_capital: 1000000,
  commission_rate: 0.0003,
})

const rules = {
  strategy_name: [{ required: true, message: '请选择策略', trigger: 'change' }],
  dateRange: [{ required: true, message: '请选择回测区间', trigger: 'change' }],
}

const selectedStrategy = computed<StrategyInfo | undefined>(() =>
  strategyStore.strategies.find((s) => s.name === form.value.strategy_name)
)

const currentRunStatus = computed(() => backtestStore.currentRun?.status)

function onStrategyChange(name: string) {
  const s = strategyStore.strategies.find((st) => st.name === name)
  if (s) {
    const params: Record<string, unknown> = {}
    for (const p of s.params_schema) {
      params[p.name] = p.default
    }
    form.value.strategy_params = params
  }
}

function onUniversePresetChange() {
  form.value.universeCustom = ''
}

function getUniverse(): string[] {
  if (form.value.universePreset === 'custom') {
    return form.value.universeCustom
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)
  }
  return UNIVERSE_MAP[form.value.universePreset] ?? [form.value.universePreset]
}

async function handleRun() {
  const valid = await formRef.value?.validate().catch(() => false)
  if (!valid) return

  running.value = true
  runProgress.value = 10
  try {
    const runId = await backtestStore.submitBacktest({
      strategy_name: form.value.strategy_name,
      strategy_params: form.value.strategy_params,
      universe: getUniverse(),
      start_date: form.value.dateRange[0],
      end_date: form.value.dateRange[1],
      initial_capital: form.value.initial_capital,
      commission_rate: form.value.commission_rate,
    })

    ElMessage.info('回测已提交，等待结果...')

    backtestStore.pollRunStatus(runId, async (run) => {
      running.value = false
      if (run.status === 'completed') {
        runProgress.value = 100
        await backtestStore.loadResult(runId)
        await backtestStore.loadRuns()
        ElMessage.success('回测完成！')
      } else {
        ElMessage.error('回测失败，请检查日志')
      }
    })

    // Animate progress bar
    const progressTimer = setInterval(() => {
      if (runProgress.value < 85) runProgress.value += 5
      else clearInterval(progressTimer)
    }, 2000)
  } catch (err) {
    running.value = false
    ElMessage.error((err instanceof Error ? err.message : '提交回测失败'))
  }
}

async function handleRunRowClick(row: { run_id: string; status: string }) {
  if (row.status === 'completed') {
    await backtestStore.loadResult(row.run_id)
  }
}

const returnCurveData = computed(() => {
  const result = backtestStore.currentResult
  if (!result) return []
  return result.daily_returns.map((d: DailyReturn) => ({
    date: d.date,
    value: d.value,
  }))
})

const drawdownData = computed(() => {
  const result = backtestStore.currentResult
  if (!result) return []
  const returns = result.daily_returns
  // Compute running drawdown from cumulative value
  let peak = returns[0]?.value ?? 1
  return returns.map((d: DailyReturn) => {
    if (d.value > peak) peak = d.value
    const dd = peak > 0 ? (d.value - peak) / peak : 0
    return { date: d.date, drawdown: dd }
  })
})

function runStatusLabel(s: string): string {
  const map: Record<string, string> = {
    pending: '等待中',
    running: '运行中',
    completed: '已完成',
    failed: '失败',
  }
  return map[s] ?? s
}

function runStatusTagType(s: string): '' | 'success' | 'info' | 'warning' | 'danger' {
  const map: Record<string, '' | 'success' | 'info' | 'warning' | 'danger'> = {
    pending: 'info',
    running: 'warning',
    completed: 'success',
    failed: 'danger',
  }
  return map[s] ?? 'info'
}

onMounted(async () => {
  await strategyStore.loadStrategies()
  await backtestStore.loadRuns()
})

onUnmounted(() => {
  backtestStore.stopPolling()
})
</script>

<style scoped>
.backtest-page {
  padding: 16px;
}
.config-card {
  position: sticky;
  top: 16px;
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
.param-desc {
  font-size: 11px;
  color: var(--el-text-color-placeholder);
  margin-top: 2px;
}
.text-green { color: #67c23a; }
.text-red   { color: #f56c6c; }
.text-muted { color: var(--el-text-color-placeholder); }
</style>
