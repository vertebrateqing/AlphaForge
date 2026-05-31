<template>
  <div class="market">
    <el-card>
      <template #header>
        <span>行情浏览</span>
      </template>
      <el-input
        v-model="searchQuery"
        placeholder="搜索股票代码或名称"
        clearable
        style="max-width: 400px; margin-bottom: 16px"
      />
      <p class="placeholder-text">Market Data Center - Coming Soon</p>
      <EmptyChart />
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'
import EmptyChart from '@/components/charts/EmptyChart.vue'

const searchQuery = ref('')
</script>

<style scoped>
.market {
  padding: 16px;
}
.placeholder-text {
  color: var(--el-text-color-secondary);
  text-align: center;
  padding: 20px 0;
}
</style>
