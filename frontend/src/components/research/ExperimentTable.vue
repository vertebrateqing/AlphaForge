<template>
  <el-table
    :data="experiments"
    @selection-change="handleSelectionChange"
    size="small"
    stripe
  >
    <el-table-column v-if="selectable" type="selection" width="40" />
    <el-table-column prop="name" label="实验名称" min-width="160" show-overflow-tooltip />
    <el-table-column prop="model_type" label="模型" width="100">
      <template #default="{ row }">
        <el-tag size="small">{{ row.model_type }}</el-tag>
      </template>
    </el-table-column>
    <el-table-column prop="status" label="状态" width="90">
      <template #default="{ row }">
        <el-tag :type="statusTagType(row.status)" size="small">
          {{ statusLabel(row.status) }}
        </el-tag>
      </template>
    </el-table-column>
    <el-table-column label="IC" width="90">
      <template #default="{ row }">
        <span v-if="row.metrics?.ic != null" :class="row.metrics.ic >= 0 ? 'text-green' : 'text-red'">
          {{ row.metrics.ic.toFixed(4) }}
        </span>
        <span v-else class="text-muted">--</span>
      </template>
    </el-table-column>
    <el-table-column label="Sharpe" width="90">
      <template #default="{ row }">
        <span v-if="row.metrics?.sharpe_ratio != null">
          {{ row.metrics.sharpe_ratio.toFixed(3) }}
        </span>
        <span v-else class="text-muted">--</span>
      </template>
    </el-table-column>
    <el-table-column label="MaxDD" width="90">
      <template #default="{ row }">
        <span v-if="row.metrics?.max_drawdown != null" class="text-red">
          {{ (row.metrics.max_drawdown * 100).toFixed(2) }}%
        </span>
        <span v-else class="text-muted">--</span>
      </template>
    </el-table-column>
    <el-table-column prop="created_at" label="创建时间" width="160">
      <template #default="{ row }">
        {{ row.created_at?.slice(0, 16) ?? '--' }}
      </template>
    </el-table-column>
  </el-table>
</template>

<script setup lang="ts">
import type { ExperimentRecord } from '@/types'

withDefaults(defineProps<{
  experiments: ExperimentRecord[]
  selectable?: boolean
}>(), {
  selectable: false,
})

const emit = defineEmits<{
  (e: 'select', value: ExperimentRecord[]): void
}>()

function handleSelectionChange(val: ExperimentRecord[]) {
  emit('select', val)
}

function statusLabel(s: string): string {
  const map: Record<string, string> = {
    pending: '等待中',
    running: '运行中',
    completed: '已完成',
    failed: '失败',
  }
  return map[s] ?? s
}

function statusTagType(s: string): '' | 'success' | 'info' | 'warning' | 'danger' {
  const map: Record<string, '' | 'success' | 'info' | 'warning' | 'danger'> = {
    pending: 'info',
    running: 'warning',
    completed: 'success',
    failed: 'danger',
  }
  return map[s] ?? 'info'
}
</script>

<style scoped>
.text-green { color: #67c23a; }
.text-red   { color: #f56c6c; }
.text-muted { color: var(--el-text-color-placeholder); }
</style>
