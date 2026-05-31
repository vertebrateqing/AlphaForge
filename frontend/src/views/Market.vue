<template>
  <div class="market-page">
    <el-row :gutter="16">
      <!-- Left: Instrument List -->
      <el-col :span="10">
        <el-card shadow="never">
          <template #header>
            <div class="card-header-row">
              <span class="card-title">股票列表</span>
              <el-button
                size="small"
                :loading="syncing"
                @click="handleSyncSelected"
                :disabled="!selectedSymbol"
              >
                同步数据
              </el-button>
            </div>
          </template>

          <div style="display:flex;gap:8px;margin-bottom:12px">
            <el-input
              v-model="searchQuery"
              placeholder="搜索代码或名称"
              clearable
              size="small"
              style="flex:1"
              @input="handleSearch"
              @clear="handleSearch"
            >
              <template #prefix><el-icon><Search /></el-icon></template>
            </el-input>
            <el-button size="small" @click="loadInstruments" :loading="instrumentsLoading">
              刷新
            </el-button>
          </div>

          <el-table
            :data="instruments"
            size="small"
            stripe
            v-loading="instrumentsLoading"
            @row-click="handleInstrumentClick"
            highlight-current-row
            style="cursor: pointer"
          >
            <el-table-column prop="symbol" label="代码" width="110" />
            <el-table-column prop="name" label="名称" min-width="100" show-overflow-tooltip />
            <el-table-column prop="exchange" label="交易所" width="80" />
            <el-table-column prop="industry" label="行业" min-width="100" show-overflow-tooltip />
          </el-table>

          <!-- Pagination -->
          <div style="display:flex;justify-content:flex-end;margin-top:12px">
            <el-pagination
              v-model:current-page="page"
              :page-size="pageSize"
              :total="totalCount"
              layout="prev, pager, next"
              small
              @current-change="loadInstruments"
            />
          </div>
        </el-card>
      </el-col>

      <!-- Right: K-line Chart -->
      <el-col :span="14">
        <el-card shadow="never">
          <template #header>
            <div class="card-header-row">
              <span class="card-title">
                K线图
                <el-tag v-if="selectedSymbol" size="small" style="margin-left:8px">
                  {{ selectedSymbol }} {{ selectedName }}
                </el-tag>
              </span>
              <div style="display:flex;gap:8px;align-items:center" v-if="selectedSymbol">
                <el-date-picker
                  v-model="klineDateRange"
                  type="daterange"
                  range-separator="~"
                  start-placeholder="开始"
                  end-placeholder="结束"
                  value-format="YYYY-MM-DD"
                  size="small"
                  style="width:240px"
                  @change="loadKlineData"
                />
              </div>
            </div>
          </template>

          <template v-if="selectedSymbol">
            <div v-if="klineLoading" style="height:400px;display:flex;align-items:center;justify-content:center">
              <el-icon class="is-loading" :size="32"><Loading /></el-icon>
            </div>
            <CandlestickChart
              v-else-if="klineData.length > 0"
              :data="klineData"
              :height="420"
              :symbol="selectedSymbol"
            />
            <el-empty v-else description="暂无行情数据，点击「同步数据」获取" style="padding: 60px 0" />
          </template>
          <el-empty
            v-else
            description="点击左侧股票查看K线"
            style="padding: 80px 0"
          />
        </el-card>

        <!-- Sync Result -->
        <el-alert
          v-if="syncMessage"
          :title="syncMessage"
          type="success"
          show-icon
          closable
          style="margin-top:12px"
          @close="syncMessage = ''"
        />
      </el-col>
    </el-row>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { ElMessage } from 'element-plus'
import { Search, Loading } from '@element-plus/icons-vue'
import { fetchInstruments, fetchBars, syncSymbol } from '@/api/market'
import type { Instrument, Bar } from '@/types'
import CandlestickChart from '@/components/charts/CandlestickChart.vue'

const instruments = ref<Instrument[]>([])
const instrumentsLoading = ref(false)
const searchQuery = ref('')
const page = ref(1)
const pageSize = ref(20)
const totalCount = ref(0)

const selectedSymbol = ref('')
const selectedName = ref('')
const klineData = ref<Bar[]>([])
const klineLoading = ref(false)
const klineDateRange = ref<[string, string]>(['2022-01-01', '2024-12-31'])

const syncing = ref(false)
const syncMessage = ref('')

let searchTimer: ReturnType<typeof setTimeout> | null = null

async function loadInstruments() {
  instrumentsLoading.value = true
  try {
    const result = await fetchInstruments({
      page: page.value,
      page_size: pageSize.value,
      search: searchQuery.value || undefined,
    })
    instruments.value = result
    // API may return array without total; estimate
    if (result.length === pageSize.value) {
      totalCount.value = page.value * pageSize.value + pageSize.value
    } else {
      totalCount.value = (page.value - 1) * pageSize.value + result.length
    }
  } catch (err) {
    ElMessage.error((err instanceof Error ? err.message : '加载股票列表失败'))
  } finally {
    instrumentsLoading.value = false
  }
}

function handleSearch() {
  if (searchTimer) clearTimeout(searchTimer)
  searchTimer = setTimeout(() => {
    page.value = 1
    loadInstruments()
  }, 400)
}

async function handleInstrumentClick(row: Instrument) {
  selectedSymbol.value = row.symbol
  selectedName.value = row.name ?? ''
  await loadKlineData()
}

async function loadKlineData() {
  if (!selectedSymbol.value) return
  klineLoading.value = true
  klineData.value = []
  try {
    const bars = await fetchBars(
      selectedSymbol.value,
      klineDateRange.value[0],
      klineDateRange.value[1]
    )
    klineData.value = bars
  } catch (err) {
    // Silent — show empty state
  } finally {
    klineLoading.value = false
  }
}

async function handleSyncSelected() {
  if (!selectedSymbol.value) return
  syncing.value = true
  try {
    const result = await syncSymbol(selectedSymbol.value)
    syncMessage.value = `${result.symbol} 同步完成，共 ${result.count} 条数据`
    await loadKlineData()
  } catch (err) {
    ElMessage.error((err instanceof Error ? err.message : '同步失败'))
  } finally {
    syncing.value = false
  }
}

onMounted(() => {
  loadInstruments()
})
</script>

<style scoped>
.market-page {
  padding: 16px;
}
.card-title {
  font-weight: 600;
  font-size: 15px;
}
.card-header-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}
</style>
