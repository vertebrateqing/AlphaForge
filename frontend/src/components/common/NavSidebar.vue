<template>
  <el-aside width="220px" class="sidebar">
    <div class="logo">
      <span class="logo-text">AlphaForge</span>
    </div>
    <el-menu
      :default-active="activeRoute"
      router
      class="nav-menu"
      :collapse="false"
    >
      <el-menu-item index="/dashboard">
        <el-icon><DataLine /></el-icon>
        <span>总览面板</span>
      </el-menu-item>
      <el-menu-item index="/market">
        <el-icon><TrendCharts /></el-icon>
        <span>行情浏览</span>
      </el-menu-item>
      <el-menu-item index="/backtest">
        <el-icon><Histogram /></el-icon>
        <span>回测中心</span>
      </el-menu-item>
      <el-menu-item index="/portfolio">
        <el-icon><Collection /></el-icon>
        <span>组合管理</span>
      </el-menu-item>
      <el-menu-item index="/research">
        <el-icon><Cpu /></el-icon>
        <span>研究中心</span>
      </el-menu-item>
      <el-menu-item index="/selection">
        <el-icon><Filter /></el-icon>
        <span>选股中心</span>
      </el-menu-item>
      <el-menu-item index="/trading">
        <el-icon><Money /></el-icon>
        <span>交易面板</span>
      </el-menu-item>
      <el-menu-item index="/settings">
        <el-icon><Setting /></el-icon>
        <span>系统设置</span>
      </el-menu-item>
    </el-menu>
  </el-aside>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { useRoute } from 'vue-router'
import {
  DataLine,
  TrendCharts,
  Histogram,
  Collection,
  Cpu,
  Filter,
  Money,
  Setting,
} from '@element-plus/icons-vue'

const route = useRoute()
const activeRoute = computed(() => route.path)
</script>

<style scoped>
.sidebar {
  background-color: var(--el-menu-bg-color);
  border-right: 1px solid var(--el-border-color-light);
  display: flex;
  flex-direction: column;
}
.logo {
  height: 60px;
  display: flex;
  align-items: center;
  justify-content: center;
  border-bottom: 1px solid var(--el-border-color-light);
}
.logo-text {
  font-size: 18px;
  font-weight: 700;
  color: var(--el-color-primary);
  letter-spacing: 1px;
}
.nav-menu {
  border-right: none;
  flex: 1;
}
</style>
