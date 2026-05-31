<template>
  <div class="empty-result">
    <el-empty description="回测结果 - 暂无数据" />
  </div>
</template>

<script setup lang="ts"></script>

<style scoped>
.empty-result {
  width: 100%;
  min-height: 300px;
  display: flex;
  align-items: center;
  justify-content: center;
  background-color: var(--el-fill-color-light);
  border-radius: 8px;
}
</style>
