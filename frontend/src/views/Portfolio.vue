<template>
  <div class="portfolio-page">
    <el-row :gutter="16">
      <!-- Create Portfolio Form -->
      <el-col :span="10">
        <el-card shadow="never">
          <template #header><span class="card-title">创建组合</span></template>
          <el-form
            ref="portfolioFormRef"
            :model="portfolioForm"
            :rules="portfolioRules"
            label-width="100px"
            size="small"
          >
            <el-form-item label="组合名称" prop="name">
              <el-input v-model="portfolioForm.name" placeholder="如: 多因子均衡组合" />
            </el-form-item>
            <el-form-item label="再平衡周期" prop="rebalanceFreq">
              <el-select v-model="portfolioForm.rebalanceFreq" style="width:100%">
                <el-option label="每日" value="daily" />
                <el-option label="每周" value="weekly" />
                <el-option label="每月" value="monthly" />
                <el-option label="每季度" value="quarterly" />
              </el-select>
            </el-form-item>
            <el-form-item label="最大回撤限制">
              <el-input-number
                v-model="portfolioForm.maxDrawdownLimit"
                :min="0.01"
                :max="1"
                :step="0.01"
                :precision="2"
                style="width:100%"
              />
              <div style="font-size:11px;color:var(--el-text-color-placeholder);margin-top:2px">
                超过此回撤将暂停策略 (0.1 = 10%)
              </div>
            </el-form-item>

            <!-- Strategy Weights -->
            <el-divider content-position="left">策略权重分配</el-divider>
            <div
              v-for="(alloc, idx) in portfolioForm.allocations"
              :key="idx"
              class="alloc-row"
            >
              <el-select
                v-model="alloc.strategyName"
                placeholder="选择策略"
                size="small"
                style="flex:1"
                :loading="strategyStore.loading"
              >
                <el-option
                  v-for="s in strategyStore.strategies"
                  :key="s.name"
                  :label="s.name"
                  :value="s.name"
                />
              </el-select>
              <el-input-number
                v-model="alloc.weight"
                :min="0.01"
                :max="1"
                :step="0.05"
                :precision="2"
                size="small"
                style="width:100px"
              />
              <el-button
                size="small"
                type="danger"
                text
                @click="removeAllocation(idx)"
              >
                <el-icon><Delete /></el-icon>
              </el-button>
            </div>

            <div style="display:flex;gap:8px;margin:8px 0">
              <el-button size="small" @click="addAllocation">
                <el-icon><Plus /></el-icon> 添加策略
              </el-button>
              <span class="weight-sum" :class="weightSumOk ? 'text-green' : 'text-red'">
                权重合计: {{ weightSum.toFixed(2) }}
                {{ weightSumOk ? '✓' : '(应为 1.0)' }}
              </span>
            </div>

            <el-form-item>
              <el-button
                type="primary"
                style="width:100%"
                :disabled="!weightSumOk || portfolioForm.allocations.length === 0"
                @click="handleCreatePortfolio"
              >
                创建组合
              </el-button>
            </el-form-item>
          </el-form>
        </el-card>
      </el-col>

      <!-- Portfolio List -->
      <el-col :span="14">
        <el-card shadow="never">
          <template #header>
            <div class="card-header-row">
              <span class="card-title">组合列表</span>
            </div>
          </template>

          <el-empty v-if="portfolios.length === 0" description="暂无组合，请在左侧创建" style="padding: 60px 0" />

          <div v-else>
            <el-card
              v-for="p in portfolios"
              :key="p.name"
              class="portfolio-item"
              shadow="never"
            >
              <div class="portfolio-header">
                <span class="portfolio-name">{{ p.name }}</span>
                <el-tag size="small" type="success">{{ rebalanceLabel(p.rebalanceFreq) }}</el-tag>
                <el-button size="small" type="danger" text @click="removePortfolio(p.name)">
                  删除
                </el-button>
              </div>
              <div class="portfolio-body">
                <div v-if="p.maxDrawdownLimit" class="portfolio-meta">
                  最大回撤限制: {{ (p.maxDrawdownLimit * 100).toFixed(0) }}%
                </div>
                <!-- Strategy allocation bars -->
                <div
                  v-for="alloc in p.allocations"
                  :key="alloc.strategyName"
                  class="alloc-display"
                >
                  <span class="alloc-name">{{ alloc.strategyName }}</span>
                  <el-progress
                    :percentage="Math.round(alloc.weight * 100)"
                    :show-text="true"
                    :stroke-width="10"
                    style="flex:1"
                  />
                </div>
              </div>
            </el-card>
          </div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { ElMessage } from 'element-plus'
import type { FormInstance } from 'element-plus'
import { Delete, Plus } from '@element-plus/icons-vue'
import { useStrategyStore } from '@/stores/strategy'

const strategyStore = useStrategyStore()

interface StrategyAllocation {
  strategyName: string
  weight: number
}

interface PortfolioEntry {
  name: string
  rebalanceFreq: string
  maxDrawdownLimit?: number
  allocations: StrategyAllocation[]
}

const portfolioFormRef = ref<FormInstance | null>(null)

const portfolioForm = ref({
  name: '',
  rebalanceFreq: 'monthly',
  maxDrawdownLimit: 0.2,
  allocations: [] as StrategyAllocation[],
})

const portfolioRules = {
  name: [{ required: true, message: '请输入组合名称', trigger: 'blur' }],
  rebalanceFreq: [{ required: true, message: '请选择再平衡周期', trigger: 'change' }],
}

const portfolios = ref<PortfolioEntry[]>([])

const weightSum = computed(() =>
  portfolioForm.value.allocations.reduce((s, a) => s + (a.weight || 0), 0)
)

const weightSumOk = computed(() => Math.abs(weightSum.value - 1.0) < 0.001)

function addAllocation() {
  portfolioForm.value.allocations.push({ strategyName: '', weight: 0.5 })
}

function removeAllocation(idx: number) {
  portfolioForm.value.allocations.splice(idx, 1)
}

async function handleCreatePortfolio() {
  const valid = await portfolioFormRef.value?.validate().catch(() => false)
  if (!valid) return
  if (!weightSumOk.value) {
    ElMessage.warning('策略权重合计必须等于 1.0')
    return
  }
  portfolios.value.push({
    name: portfolioForm.value.name,
    rebalanceFreq: portfolioForm.value.rebalanceFreq,
    maxDrawdownLimit: portfolioForm.value.maxDrawdownLimit,
    allocations: [...portfolioForm.value.allocations],
  })
  // Reset form
  portfolioForm.value.name = ''
  portfolioForm.value.allocations = []
  ElMessage.success('组合创建成功（本地预览，API接入后将持久化）')
}

function removePortfolio(name: string) {
  portfolios.value = portfolios.value.filter((p) => p.name !== name)
}

function rebalanceLabel(freq: string): string {
  const map: Record<string, string> = {
    daily: '每日', weekly: '每周', monthly: '每月', quarterly: '每季度',
  }
  return map[freq] ?? freq
}

onMounted(async () => {
  await strategyStore.loadStrategies()
})
</script>

<style scoped>
.portfolio-page {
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
.alloc-row {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
}
.weight-sum {
  font-size: 12px;
  font-weight: 600;
  line-height: 24px;
}
.portfolio-item {
  margin-bottom: 12px;
}
.portfolio-header {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
}
.portfolio-name {
  font-weight: 600;
  font-size: 14px;
  flex: 1;
}
.portfolio-meta {
  font-size: 12px;
  color: var(--el-text-color-secondary);
  margin-bottom: 6px;
}
.portfolio-body {
  padding-left: 4px;
}
.alloc-display {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 6px;
}
.alloc-name {
  font-size: 12px;
  width: 120px;
  flex-shrink: 0;
  color: var(--el-text-color-primary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.text-green { color: #67c23a; }
.text-red   { color: #f56c6c; }
</style>
