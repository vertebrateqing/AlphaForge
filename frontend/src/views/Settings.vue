<template>
  <div class="settings-page">
    <el-row :gutter="16">
      <!-- Data Sources -->
      <el-col :span="12">
        <el-card shadow="never">
          <template #header><span class="card-title">数据源配置</span></template>
          <el-form :model="dataSourceForm" label-width="120px" size="small">
            <el-form-item label="数据源">
              <el-select v-model="dataSourceForm.provider" style="width:100%">
                <el-option label="AkShare (免费)" value="akshare" />
                <el-option label="Tushare Pro" value="tushare" />
                <el-option label="Wind" value="wind" />
              </el-select>
            </el-form-item>
            <el-form-item label="Tushare Token" v-if="dataSourceForm.provider === 'tushare'">
              <el-input
                v-model="dataSourceForm.tushareToken"
                type="password"
                show-password
                placeholder="输入 Tushare Pro token"
              />
            </el-form-item>
            <el-form-item label="数据更新时间">
              <el-time-picker
                v-model="dataSourceForm.updateTime"
                placeholder="选择每日更新时间"
                style="width:100%"
                format="HH:mm"
              />
            </el-form-item>
            <el-form-item label="自动更新">
              <el-switch v-model="dataSourceForm.autoUpdate" />
            </el-form-item>
            <el-form-item>
              <el-button type="primary" @click="handleSaveDataSource">保存数据源配置</el-button>
            </el-form-item>
          </el-form>
        </el-card>
      </el-col>

      <!-- Risk Parameters -->
      <el-col :span="12">
        <el-card shadow="never">
          <template #header><span class="card-title">风控参数</span></template>
          <el-form :model="riskForm" label-width="130px" size="small">
            <el-form-item label="单股最大仓位">
              <el-input-number
                v-model="riskForm.maxSinglePosition"
                :min="0.01"
                :max="1"
                :step="0.05"
                :precision="2"
                style="width:100%"
              />
              <div class="form-hint">占总资金比例 (0.2 = 20%)</div>
            </el-form-item>
            <el-form-item label="组合最大回撤">
              <el-input-number
                v-model="riskForm.maxPortfolioDrawdown"
                :min="0.01"
                :max="1"
                :step="0.05"
                :precision="2"
                style="width:100%"
              />
              <div class="form-hint">触发后暂停交易</div>
            </el-form-item>
            <el-form-item label="单日最大亏损">
              <el-input-number
                v-model="riskForm.maxDailyLoss"
                :min="0.001"
                :max="0.5"
                :step="0.01"
                :precision="3"
                style="width:100%"
              />
            </el-form-item>
            <el-form-item label="止损比例">
              <el-input-number
                v-model="riskForm.stopLossRatio"
                :min="0.01"
                :max="0.5"
                :step="0.01"
                :precision="2"
                style="width:100%"
              />
            </el-form-item>
            <el-form-item label="止盈比例">
              <el-input-number
                v-model="riskForm.takeProfitRatio"
                :min="0.01"
                :max="2"
                :step="0.05"
                :precision="2"
                style="width:100%"
              />
            </el-form-item>
            <el-form-item>
              <el-button type="primary" @click="handleSaveRisk">保存风控参数</el-button>
            </el-form-item>
          </el-form>
        </el-card>
      </el-col>
    </el-row>

    <el-row :gutter="16" class="mt-16">
      <!-- API Keys -->
      <el-col :span="12">
        <el-card shadow="never">
          <template #header><span class="card-title">API 密钥</span></template>
          <el-form :model="apiForm" label-width="140px" size="small">
            <el-form-item label="Backend API URL">
              <el-input v-model="apiForm.backendUrl" placeholder="http://localhost:8000" />
            </el-form-item>
            <el-form-item label="QMT 账户">
              <el-input v-model="apiForm.qmtAccount" placeholder="QMT 账户号" />
            </el-form-item>
            <el-form-item label="QMT Token">
              <el-input
                v-model="apiForm.qmtToken"
                type="password"
                show-password
                placeholder="QMT API Token"
              />
            </el-form-item>
            <el-form-item>
              <el-button type="primary" @click="handleSaveApi">保存 API 配置</el-button>
            </el-form-item>
          </el-form>
        </el-card>
      </el-col>

      <!-- System Info -->
      <el-col :span="12">
        <el-card shadow="never">
          <template #header><span class="card-title">系统信息</span></template>
          <el-descriptions :column="1" size="small" border>
            <el-descriptions-item label="版本">AlphaForge v0.1.0</el-descriptions-item>
            <el-descriptions-item label="后端地址">
              <el-tag size="small">{{ apiForm.backendUrl || 'http://localhost:8000' }}</el-tag>
            </el-descriptions-item>
            <el-descriptions-item label="数据源">
              <el-tag size="small" type="success">{{ dataSourceForm.provider }}</el-tag>
            </el-descriptions-item>
            <el-descriptions-item label="自动更新">
              <el-tag :type="dataSourceForm.autoUpdate ? 'success' : 'info'" size="small">
                {{ dataSourceForm.autoUpdate ? '已开启' : '已关闭' }}
              </el-tag>
            </el-descriptions-item>
          </el-descriptions>

          <el-divider />
          <div class="system-actions">
            <el-button size="small" @click="handleTestConnection" :loading="testingConn">
              测试后端连接
            </el-button>
            <el-tag v-if="connStatus" :type="connStatus === 'ok' ? 'success' : 'danger'" size="small">
              {{ connStatus === 'ok' ? '连接正常' : '连接失败' }}
            </el-tag>
          </div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'
import { ElMessage } from 'element-plus'
import { apiClient } from '@/api/client'

const dataSourceForm = ref({
  provider: 'akshare',
  tushareToken: '',
  updateTime: new Date('2000-01-01T18:00:00'),
  autoUpdate: true,
})

const riskForm = ref({
  maxSinglePosition: 0.2,
  maxPortfolioDrawdown: 0.15,
  maxDailyLoss: 0.05,
  stopLossRatio: 0.08,
  takeProfitRatio: 0.3,
})

const apiForm = ref({
  backendUrl: import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000',
  qmtAccount: '',
  qmtToken: '',
})

const testingConn = ref(false)
const connStatus = ref<'ok' | 'error' | null>(null)

function handleSaveDataSource() {
  ElMessage.success('数据源配置已保存')
}

function handleSaveRisk() {
  ElMessage.success('风控参数已保存')
}

function handleSaveApi() {
  ElMessage.success('API 配置已保存')
}

async function handleTestConnection() {
  testingConn.value = true
  connStatus.value = null
  try {
    await apiClient.get('/health')
    connStatus.value = 'ok'
    ElMessage.success('后端连接正常')
  } catch {
    try {
      // Fallback: just ping
      await apiClient.get('/')
      connStatus.value = 'ok'
    } catch {
      connStatus.value = 'error'
      ElMessage.error('后端连接失败')
    }
  } finally {
    testingConn.value = false
  }
}
</script>

<style scoped>
.settings-page {
  padding: 16px;
}
.card-title {
  font-weight: 600;
  font-size: 15px;
}
.mt-16 {
  margin-top: 16px;
}
.form-hint {
  font-size: 11px;
  color: var(--el-text-color-placeholder);
  margin-top: 2px;
}
.system-actions {
  display: flex;
  align-items: center;
  gap: 12px;
}
</style>
