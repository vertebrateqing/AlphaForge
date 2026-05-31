<template>
  <el-header class="top-bar">
    <div class="top-bar-left">
      <span class="page-title">{{ pageTitle }}</span>
    </div>
    <div class="top-bar-right">
      <el-switch
        v-model="isDark"
        active-text="深色"
        inactive-text="浅色"
        inline-prompt
        class="theme-toggle"
      />
      <el-dropdown>
        <span class="user-info">
          <el-icon><User /></el-icon>
          {{ authStore.username || '访客' }}
        </span>
        <template #dropdown>
          <el-dropdown-menu>
            <el-dropdown-item @click="handleLogout">退出登录</el-dropdown-item>
          </el-dropdown-menu>
        </template>
      </el-dropdown>
    </div>
  </el-header>
</template>

<script setup lang="ts">
import { computed, ref } from 'vue'
import { useRoute } from 'vue-router'
import { User } from '@element-plus/icons-vue'
import { useAuthStore } from '@/stores/auth'

const route = useRoute()
const authStore = useAuthStore()
const isDark = ref(false)

const pageTitle = computed(() => {
  const titles: Record<string, string> = {
    '/dashboard': '总览面板',
    '/market': '行情浏览',
    '/backtest': '回测中心',
    '/portfolio': '组合管理',
    '/research': '研究中心',
    '/trading': '交易面板',
    '/settings': '系统设置',
  }
  return titles[route.path] || 'AlphaForge'
})

function handleLogout() {
  authStore.logout()
}
</script>

<style scoped>
.top-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  background-color: var(--el-bg-color);
  border-bottom: 1px solid var(--el-border-color-light);
}
.page-title {
  font-size: 18px;
  font-weight: 600;
}
.top-bar-right {
  display: flex;
  align-items: center;
  gap: 16px;
}
.user-info {
  display: flex;
  align-items: center;
  gap: 6px;
  cursor: pointer;
  color: var(--el-text-color-primary);
}
.theme-toggle {
  margin-right: 8px;
}
</style>
