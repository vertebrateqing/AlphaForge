<template>
  <div class="backtest">
    <el-card>
      <template #header>
        <span>回测中心</span>
      </template>
      <p class="placeholder-text">Backtest Center - Coming Soon</p>
      <EmptyResult />
    </el-card>
  </div>
</template>

<script setup lang="ts">
import EmptyResult from '@/components/backtest/EmptyResult.vue'
</script>

<style scoped>
.backtest {
  padding: 16px;
}
.placeholder-text {
  color: var(--el-text-color-secondary);
  text-align: center;
  padding: 20px 0;
}
</style>
