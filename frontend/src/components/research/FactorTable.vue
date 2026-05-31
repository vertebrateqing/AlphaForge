<template>
  <el-table
    :data="factors"
    v-loading="false"
    @selection-change="handleSelectionChange"
    size="small"
    stripe
  >
    <el-table-column v-if="selectable" type="selection" width="40" />
    <el-table-column prop="name" label="因子名称" min-width="130" />
    <el-table-column prop="category" label="分类" width="120">
      <template #default="{ row }">
        <el-tag :type="categoryTagType(row.category)" size="small">
          {{ categoryLabel(row.category) }}
        </el-tag>
      </template>
    </el-table-column>
    <el-table-column prop="description" label="描述" min-width="200" show-overflow-tooltip />
    <el-table-column prop="ic" label="IC" width="90">
      <template #default="{ row }">
        <span v-if="row.ic != null" :class="row.ic >= 0 ? 'text-green' : 'text-red'">
          {{ row.ic.toFixed(4) }}
        </span>
        <span v-else class="text-muted">--</span>
      </template>
    </el-table-column>
    <el-table-column prop="icir" label="ICIR" width="90">
      <template #default="{ row }">
        <span v-if="row.icir != null" :class="row.icir >= 0 ? 'text-green' : 'text-red'">
          {{ row.icir.toFixed(4) }}
        </span>
        <span v-else class="text-muted">--</span>
      </template>
    </el-table-column>
  </el-table>
</template>

<script setup lang="ts">
import type { FactorOut } from '@/types'

withDefaults(defineProps<{
  factors: FactorOut[]
  selectable?: boolean
}>(), {
  selectable: false,
})

const emit = defineEmits<{
  (e: 'select', value: FactorOut[]): void
}>()

function handleSelectionChange(val: FactorOut[]) {
  emit('select', val)
}

function categoryLabel(cat: string): string {
  const map: Record<string, string> = {
    price_volume: '价量',
    financial: '财务',
    microstructure: '微观结构',
    custom: '自定义',
  }
  return map[cat] ?? cat
}

function categoryTagType(cat: string): '' | 'success' | 'info' | 'warning' | 'danger' {
  const map: Record<string, '' | 'success' | 'info' | 'warning' | 'danger'> = {
    price_volume: '',
    financial: 'success',
    microstructure: 'warning',
    custom: 'info',
  }
  return map[cat] ?? 'info'
}
</script>

<style scoped>
.text-green { color: #67c23a; }
.text-red   { color: #f56c6c; }
.text-muted { color: var(--el-text-color-placeholder); }
</style>
