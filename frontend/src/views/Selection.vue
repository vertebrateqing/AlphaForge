<template>
  <div class="selection-page">
    <el-row :gutter="16">
      <!-- Left: Configuration Panel -->
      <el-col :span="10">
        <el-card shadow="never">
          <template #header><span class="card-title">选股配置</span></template>
          <el-form :model="selectionForm" label-width="110px" size="small">
            <!-- Universe -->
            <el-form-item label="股票池">
              <el-input
                v-model="selectionForm.universeText"
                type="textarea"
                :rows="3"
                placeholder="逗号分隔代码，如 600519,000001,000858 或 CSI300"
              />
            </el-form-item>

            <!-- Hard filter -->
            <el-collapse style="margin-bottom:12px">
              <el-collapse-item title="硬过滤条件" name="filter">
                <el-form-item label="排除ST">
                  <el-switch v-model="selectionForm.filter_config.exclude_st" />
                </el-form-item>
                <el-form-item label="排除停牌">
                  <el-switch v-model="selectionForm.filter_config.exclude_suspended" />
                </el-form-item>
                <el-form-item label="最低价格">
                  <el-input-number
                    v-model="selectionForm.filter_config.min_price"
                    :min="0"
                    :precision="2"
                    :step="0.5"
                    style="width:100%"
                  />
                </el-form-item>
                <el-form-item label="最高价格">
                  <el-input-number
                    v-model="selectionForm.filter_config.max_price"
                    :min="1"
                    :precision="2"
                    :step="10"
                    style="width:100%"
                  />
                </el-form-item>
                <el-form-item label="日均成交额(万)">
                  <el-input-number
                    v-model="selectionForm.filter_config.min_turnover_million"
                    :min="0"
                    :step="500"
                    style="width:100%"
                  />
                </el-form-item>
                <el-form-item label="最大5日涨幅">
                  <el-input-number
                    v-model="selectionForm.filter_config.max_recent_return_5d_pct"
                    :min="0"
                    :max="100"
                    :step="1"
                    style="width:100%"
                  />
                  <span style="margin-left:4px;font-size:12px;color:var(--el-text-color-secondary)">%</span>
                </el-form-item>
                <el-form-item label="最短上市天数">
                  <el-input-number
                    v-model="selectionForm.filter_config.min_listing_days"
                    :min="0"
                    :step="30"
                    style="width:100%"
                  />
                </el-form-item>
              </el-collapse-item>
            </el-collapse>

            <!-- Score mode -->
            <el-form-item label="评分模式">
              <el-radio-group v-model="selectionForm.score_mode">
                <el-radio value="factor">纯因子</el-radio>
                <el-radio value="ml">ML模型</el-radio>
                <el-radio value="hybrid">混合</el-radio>
              </el-radio-group>
            </el-form-item>

            <!-- Factor mode sub-form -->
            <template v-if="selectionForm.score_mode === 'factor' || selectionForm.score_mode === 'hybrid'">
              <el-form-item label="因子权重">
                <div style="width:100%">
                  <div
                    v-for="(fw, idx) in selectionForm.factor_weights"
                    :key="idx"
                    class="factor-weight-row"
                  >
                    <el-select
                      v-model="fw.name"
                      placeholder="因子名"
                      size="small"
                      style="flex:1;min-width:0"
                    >
                      <el-option
                        v-for="f in researchStore.factors"
                        :key="f.name"
                        :label="f.name"
                        :value="f.name"
                      />
                    </el-select>
                    <el-input-number
                      v-model="fw.weight"
                      :min="0"
                      :max="10"
                      :precision="2"
                      :step="0.1"
                      size="small"
                      style="width:80px"
                    />
                    <el-select
                      v-model="fw.direction"
                      size="small"
                      style="width:70px"
                    >
                      <el-option label="+1" :value="1" />
                      <el-option label="-1" :value="-1" />
                    </el-select>
                    <el-button
                      size="small"
                      type="danger"
                      :icon="Delete"
                      circle
                      @click="removeFactorWeight(idx)"
                    />
                  </div>
                  <el-button
                    size="small"
                    style="margin-top:6px"
                    @click="addFactorWeight"
                  >
                    + 添加因子
                  </el-button>
                </div>
              </el-form-item>
            </template>

            <!-- ML mode sub-form -->
            <template v-if="selectionForm.score_mode === 'ml' || selectionForm.score_mode === 'hybrid'">
              <el-form-item label="选择实验">
                <el-select
                  v-model="selectionForm.experiment_id"
                  placeholder="请选择ML实验"
                  style="width:100%"
                  clearable
                >
                  <el-option
                    v-for="exp in researchStore.experiments"
                    :key="exp.experiment_id"
                    :label="exp.name"
                    :value="exp.experiment_id"
                  />
                </el-select>
              </el-form-item>
            </template>

            <!-- Hybrid alpha slider -->
            <template v-if="selectionForm.score_mode === 'hybrid'">
              <el-form-item label="ML权重">
                <el-slider
                  v-model="selectionForm.hybrid_alpha"
                  :min="0"
                  :max="1"
                  :step="0.05"
                  :show-input="true"
                  :show-input-controls="false"
                  style="flex:1"
                />
              </el-form-item>
            </template>

            <!-- Top-N and weight scheme -->
            <el-form-item label="选股数量">
              <el-input-number
                v-model="selectionForm.top_n"
                :min="1"
                :max="100"
                :step="1"
                style="width:100%"
              />
            </el-form-item>
            <el-form-item label="权重方式">
              <el-radio-group v-model="selectionForm.weight_scheme">
                <el-radio value="equal">等权</el-radio>
                <el-radio value="score_proportional">按评分</el-radio>
              </el-radio-group>
            </el-form-item>

            <!-- Buttons -->
            <el-form-item>
              <div style="display:flex;gap:8px;width:100%">
                <el-button
                  style="flex:1"
                  :loading="selectionStore.loading"
                  @click="handleSaveConfig"
                >
                  保存配置
                </el-button>
                <el-button
                  type="primary"
                  style="flex:1"
                  :loading="selectionStore.loading"
                  @click="handleRunSelection"
                >
                  立即选股
                </el-button>
              </div>
            </el-form-item>
          </el-form>

          <!-- Saved configs -->
          <template v-if="selectionStore.configs.length > 0">
            <el-divider>已保存配置</el-divider>
            <el-table :data="selectionStore.configs" size="small">
              <el-table-column prop="name" label="名称" show-overflow-tooltip />
              <el-table-column label="操作" width="100">
                <template #default="{ row }">
                  <el-button link type="primary" size="small" @click="loadConfig(row)">
                    加载
                  </el-button>
                  <el-button link type="danger" size="small" @click="handleDeleteConfig(row.config_id)">
                    删除
                  </el-button>
                </template>
              </el-table-column>
            </el-table>
          </template>
        </el-card>
      </el-col>

      <!-- Right: Results Panel -->
      <el-col :span="14">
        <template v-if="selectionStore.currentResult">
          <!-- Summary -->
          <el-card shadow="never" style="margin-bottom:16px">
            <template #header>
              <div class="card-header-row">
                <span class="card-title">选股结果</span>
                <span style="font-size:13px;color:var(--el-text-color-secondary)">
                  选股日期：{{ selectionStore.currentResult.as_of_date }}
                </span>
              </div>
            </template>
            <el-row :gutter="12" style="margin-bottom:12px">
              <el-col :span="8">
                <div class="metric-card">
                  <div class="metric-label">股票池</div>
                  <div class="metric-value">{{ selectionStore.currentResult.universe_size }}</div>
                </div>
              </el-col>
              <el-col :span="8">
                <div class="metric-card">
                  <div class="metric-label">过滤后</div>
                  <div class="metric-value">{{ selectionStore.currentResult.filtered_size }}</div>
                </div>
              </el-col>
              <el-col :span="8">
                <div class="metric-card">
                  <div class="metric-label">入选</div>
                  <div class="metric-value text-green">
                    {{ selectionStore.currentResult.selected.length }}
                  </div>
                </div>
              </el-col>
            </el-row>
          </el-card>

          <!-- Rank table -->
          <el-card shadow="never" style="margin-bottom:16px">
            <template #header><span class="card-title">排名结果</span></template>
            <el-table
              :data="selectionStore.currentResult.selected"
              size="small"
              stripe
              border
            >
              <el-table-column prop="rank" label="排名" width="60" align="center" />
              <el-table-column prop="symbol" label="代码" width="90" />
              <el-table-column prop="score" label="评分" width="90">
                <template #default="{ row }">
                  {{ row.score.toFixed(4) }}
                </template>
              </el-table-column>
              <el-table-column prop="weight" label="权重" width="90">
                <template #default="{ row }">
                  {{ (row.weight * 100).toFixed(2) }}%
                </template>
              </el-table-column>
              <el-table-column label="权重可视化">
                <template #default="{ row }">
                  <div class="weight-bar-bg">
                    <div
                      class="weight-bar-fill"
                      :style="{ width: `${row.weight * 100 * maxWeightScale}%` }"
                    />
                  </div>
                </template>
              </el-table-column>
            </el-table>
          </el-card>

          <!-- Score bar chart -->
          <el-card shadow="never">
            <template #header><span class="card-title">评分分布</span></template>
            <v-chart
              :option="scoreBarChartOption"
              style="height:300px;width:100%"
              autoresize
            />
          </el-card>
        </template>
        <el-empty v-else description="配置左侧参数后点击「立即选股」" />
      </el-col>
    </el-row>

    <!-- Save Config Dialog -->
    <el-dialog v-model="showSaveDialog" title="保存配置" width="360px">
      <el-form label-width="80px" size="small">
        <el-form-item label="配置名称">
          <el-input v-model="saveConfigName" placeholder="如: CSI300_ML_Top10" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="showSaveDialog = false">取消</el-button>
        <el-button type="primary" :loading="selectionStore.loading" @click="confirmSaveConfig">
          确认保存
        </el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { ElMessage } from 'element-plus'
import { Delete } from '@element-plus/icons-vue'
import { use } from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'
import { BarChart } from 'echarts/charts'
import { GridComponent, TooltipComponent } from 'echarts/components'
import VChart from 'vue-echarts'
import { useResearchStore } from '@/stores/research'
import { useSelectionStore } from '@/stores/selection'
import type { FactorWeight, FilterConfig, SavedSelectionConfig } from '@/types/validation'

use([CanvasRenderer, BarChart, GridComponent, TooltipComponent])

const researchStore = useResearchStore()
const selectionStore = useSelectionStore()

// ─── Form state ───────────────────────────────────────────────────────────────

const selectionForm = ref({
  universeText: '600519,000001,000858',
  filter_config: {
    exclude_st: true,
    exclude_suspended: true,
    min_price: 2.0,
    max_price: 500.0,
    min_turnover_million: 3000,
    max_recent_return_5d_pct: 25, // percentage, converted to decimal on submit
    min_listing_days: 365,
  },
  score_mode: 'ml' as 'factor' | 'ml' | 'hybrid',
  factor_weights: [] as FactorWeight[],
  experiment_id: undefined as string | undefined,
  hybrid_alpha: 0.5,
  top_n: 10,
  weight_scheme: 'equal' as 'equal' | 'score_proportional',
})

const showSaveDialog = ref(false)
const saveConfigName = ref('')

// ─── Factor weight helpers ────────────────────────────────────────────────────

function addFactorWeight() {
  selectionForm.value.factor_weights.push({ name: '', weight: 1.0, direction: 1 })
}

function removeFactorWeight(idx: number) {
  selectionForm.value.factor_weights.splice(idx, 1)
}

// ─── Build SelectionConfig from form ─────────────────────────────────────────

function buildConfig() {
  const form = selectionForm.value
  const filterConfig: FilterConfig = {
    exclude_st: form.filter_config.exclude_st,
    exclude_suspended: form.filter_config.exclude_suspended,
    min_price: form.filter_config.min_price,
    max_price: form.filter_config.max_price,
    min_turnover_million: form.filter_config.min_turnover_million,
    max_recent_return_5d: form.filter_config.max_recent_return_5d_pct / 100,
    min_listing_days: form.filter_config.min_listing_days,
  }
  return {
    filter_config: filterConfig,
    score_config: {
      mode: form.score_mode,
      factor_weights: form.factor_weights.filter((fw) => fw.name.length > 0),
      experiment_id: form.experiment_id,
      hybrid_alpha: form.hybrid_alpha,
    },
    top_n: form.top_n,
    weight_scheme: form.weight_scheme,
  }
}

function getUniverse(): string[] {
  return selectionForm.value.universeText
    .split(',')
    .map((s) => s.trim())
    .filter((s) => s.length > 0)
}

// ─── Actions ──────────────────────────────────────────────────────────────────

async function handleRunSelection() {
  const universe = getUniverse()
  if (universe.length === 0) {
    ElMessage.warning('请输入股票池')
    return
  }
  try {
    await selectionStore.runSelection({ universe, config: buildConfig() })
    ElMessage.success('选股完成！')
  } catch (err) {
    ElMessage.error(err instanceof Error ? err.message : '选股失败')
  }
}

function handleSaveConfig() {
  const universe = getUniverse()
  if (universe.length === 0) {
    ElMessage.warning('请输入股票池')
    return
  }
  saveConfigName.value = ''
  showSaveDialog.value = true
}

async function confirmSaveConfig() {
  if (!saveConfigName.value.trim()) {
    ElMessage.warning('请输入配置名称')
    return
  }
  try {
    await selectionStore.saveConfig({
      name: saveConfigName.value.trim(),
      universe: getUniverse(),
      config: buildConfig(),
    })
    showSaveDialog.value = false
    ElMessage.success('配置已保存')
  } catch (err) {
    ElMessage.error(err instanceof Error ? err.message : '保存失败')
  }
}

async function handleDeleteConfig(configId: string) {
  try {
    await selectionStore.deleteConfig(configId)
    ElMessage.success('已删除')
  } catch (err) {
    ElMessage.error(err instanceof Error ? err.message : '删除失败')
  }
}

function loadConfig(saved: SavedSelectionConfig) {
  selectionForm.value.universeText = saved.universe.join(',')
  const c = saved.config
  selectionForm.value.filter_config = {
    exclude_st: c.filter_config.exclude_st,
    exclude_suspended: c.filter_config.exclude_suspended,
    min_price: c.filter_config.min_price,
    max_price: c.filter_config.max_price,
    min_turnover_million: c.filter_config.min_turnover_million,
    max_recent_return_5d_pct: c.filter_config.max_recent_return_5d * 100,
    min_listing_days: c.filter_config.min_listing_days,
  }
  selectionForm.value.score_mode = c.score_config.mode
  selectionForm.value.factor_weights = [...c.score_config.factor_weights]
  selectionForm.value.experiment_id = c.score_config.experiment_id
  selectionForm.value.hybrid_alpha = c.score_config.hybrid_alpha
  selectionForm.value.top_n = c.top_n
  selectionForm.value.weight_scheme = c.weight_scheme
  ElMessage.success(`已加载配置：${saved.name}`)
}

// ─── Charts ───────────────────────────────────────────────────────────────────

const maxWeightScale = computed(() => {
  const result = selectionStore.currentResult
  if (!result || result.selected.length === 0) return 1
  const maxW = Math.max(...result.selected.map((s) => s.weight))
  return maxW > 0 ? 1 / maxW : 1
})

const scoreBarChartOption = computed(() => {
  const result = selectionStore.currentResult
  if (!result) return {}
  const sorted = [...result.selected].sort((a, b) => b.score - a.score)
  return {
    tooltip: { trigger: 'axis' },
    grid: { left: 80, right: 20, top: 20, bottom: 30 },
    xAxis: {
      type: 'value',
      name: '评分',
    },
    yAxis: {
      type: 'category',
      data: sorted.map((s) => s.symbol),
      inverse: false,
    },
    series: [
      {
        name: '评分',
        type: 'bar',
        data: sorted.map((s) => ({
          value: +s.score.toFixed(4),
          itemStyle: { color: s.score >= 0 ? '#27ae60' : '#e74c3c' },
        })),
      },
    ],
  }
})

onMounted(async () => {
  await researchStore.loadFactors()
  await researchStore.loadExperiments()
  await selectionStore.loadConfigs()
})
</script>

<style scoped>
.selection-page {
  padding: 16px;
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
.metric-card {
  background: var(--el-fill-color-light);
  border-radius: 6px;
  padding: 10px 12px;
  text-align: center;
}
.metric-label {
  font-size: 12px;
  color: var(--el-text-color-secondary);
  margin-bottom: 4px;
}
.metric-value {
  font-size: 20px;
  font-weight: 600;
}
.text-green { color: #67c23a; }
.factor-weight-row {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-bottom: 6px;
}
.weight-bar-bg {
  height: 10px;
  background: var(--el-fill-color);
  border-radius: 5px;
  overflow: hidden;
}
.weight-bar-fill {
  height: 100%;
  background: var(--el-color-primary);
  border-radius: 5px;
  transition: width 0.3s;
}
</style>
