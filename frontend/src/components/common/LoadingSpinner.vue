<template>
  <div class="loading-spinner">
    <el-icon class="spinner-icon" :size="size"><Loading /></el-icon>
    <span v-if="text" class="spinner-text">{{ text }}</span>
  </div>
</template>

<script setup lang="ts">
import { Loading } from '@element-plus/icons-vue'

interface Props {
  size?: number
  text?: string
}

withDefaults(defineProps<Props>(), {
  size: 32,
  text: '加载中...',
})
</script>

<style scoped>
.loading-spinner {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 8px;
  padding: 24px;
}
.spinner-icon {
  animation: spin 1s linear infinite;
  color: var(--el-color-primary);
}
.spinner-text {
  color: var(--el-text-color-secondary);
  font-size: 14px;
}
@keyframes spin {
  from {
    transform: rotate(0deg);
  }
  to {
    transform: rotate(360deg);
  }
}
</style>
