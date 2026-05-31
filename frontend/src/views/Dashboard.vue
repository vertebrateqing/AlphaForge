<template>
  <div class="dashboard">
    <el-row :gutter="16">
      <el-col :span="6">
        <el-card>
          <div class="stat-title">账户净值</div>
          <div class="stat-value">¥ 1,000,000</div>
        </el-card>
      </el-col>
      <el-col :span="6">
        <el-card>
          <div class="stat-title">今日盈亏</div>
          <div class="stat-value positive">+ ¥ 12,345</div>
        </el-card>
      </el-col>
      <el-col :span="6">
        <el-card>
          <div class="stat-title">持仓数量</div>
          <div class="stat-value">8</div>
        </el-card>
      </el-col>
      <el-col :span="6">
        <el-card>
          <div class="stat-title">策略数量</div>
          <div class="stat-value">3</div>
        </el-card>
      </el-col>
    </el-row>

    <el-row :gutter="16" class="mt-16">
      <el-col :span="16">
        <el-card>
          <template #header>
            <span>净值曲线</span>
          </template>
          <EmptyChart />
        </el-card>
      </el-col>
      <el-col :span="8">
        <el-card>
          <template #header>
            <span>持仓概览</span>
          </template>
          <p class="placeholder-text">持仓概览 - 开发中</p>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup lang="ts">
import EmptyChart from '@/components/charts/EmptyChart.vue'
</script>

<style scoped>
.dashboard {
  padding: 16px;
}
.stat-title {
  font-size: 14px;
  color: var(--el-text-color-secondary);
  margin-bottom: 8px;
}
.stat-value {
  font-size: 24px;
  font-weight: 700;
  color: var(--el-text-color-primary);
}
.positive {
  color: var(--el-color-success);
}
.mt-16 {
  margin-top: 16px;
}
.placeholder-text {
  color: var(--el-text-color-secondary);
  text-align: center;
  padding: 40px 0;
}
</style>
