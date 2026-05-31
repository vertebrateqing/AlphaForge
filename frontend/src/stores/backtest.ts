import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { BacktestRun, BacktestResult } from '@/types'
import { runBacktest, fetchBacktestRuns, fetchBacktestResult } from '@/api/backtest'

export const useBacktestStore = defineStore('backtest', () => {
  const runs = ref<BacktestRun[]>([])
  const currentResult = ref<BacktestResult | null>(null)
  const loading = ref(false)
  const error = ref<string | null>(null)

  async function submitBacktest(
    params: Record<string, unknown>,
    startDate: string,
    endDate: string,
    portfolioId?: string,
    strategyId?: string
  ) {
    loading.value = true
    error.value = null
    try {
      const { task_id } = await runBacktest({
        portfolio_id: portfolioId,
        strategy_id: strategyId,
        params,
        start_date: startDate,
        end_date: endDate,
      })
      return task_id
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to submit backtest'
      throw err
    } finally {
      loading.value = false
    }
  }

  async function loadRuns() {
    loading.value = true
    error.value = null
    try {
      runs.value = await fetchBacktestRuns()
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to load backtest runs'
    } finally {
      loading.value = false
    }
  }

  async function loadResult(taskId: string) {
    loading.value = true
    error.value = null
    try {
      currentResult.value = await fetchBacktestResult(taskId)
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to load backtest result'
    } finally {
      loading.value = false
    }
  }

  return {
    runs,
    currentResult,
    loading,
    error,
    submitBacktest,
    loadRuns,
    loadResult,
  }
})
