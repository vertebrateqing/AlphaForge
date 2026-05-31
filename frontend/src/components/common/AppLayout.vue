<template>
  <el-container class="app-layout">
    <NavSidebar />
    <el-container direction="vertical">
      <TopBar />
      <el-main class="main-content">
        <router-view />
      </el-main>
    </el-container>
  </el-container>
</template>

<script setup lang="ts">
import NavSidebar from './NavSidebar.vue'
import TopBar from './TopBar.vue'
</script>

<style scoped>
.app-layout {
  height: 100vh;
}
.main-content {
  background-color: var(--el-bg-color-page);
  overflow-y: auto;
}
</style>
