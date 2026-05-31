<template>
  <div class="empty-chart">
    <el-empty description="图表区域 - 待接入 ECharts" />
  </div>
</template>

<script setup lang="ts"></script>

<style scoped>
.empty-chart {
  width: 100%;
  height: 400px;
  display: flex;
  align-items: center;
  justify-content: center;
  background-color: var(--el-fill-color-light);
  border-radius: 8px;
}
</style>
