import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { BacktestRunCreate, BacktestRunOut, BacktestResultOut } from '@/types'
import {
  runBacktest,
  listBacktestRuns,
  getBacktestRun,
  getBacktestResult,
} from '@/api/backtest'

export const useBacktestStore = defineStore('backtest', () => {
  const runs = ref<BacktestRunOut[]>([])
  const currentRun = ref<BacktestRunOut | null>(null)
  const currentResult = ref<BacktestResultOut | null>(null)
  const loading = ref(false)
  const error = ref<string | null>(null)

  let pollTimer: ReturnType<typeof setInterval> | null = null

  async function submitBacktest(data: BacktestRunCreate): Promise<string> {
    loading.value = true
    error.value = null
    try {
      const run = await runBacktest(data)
      currentRun.value = run
      return run.run_id
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to submit backtest'
      throw err
    } finally {
      loading.value = false
    }
  }

  function pollRunStatus(runId: string, onDone?: (run: BacktestRunOut) => void) {
    if (pollTimer) clearInterval(pollTimer)
    pollTimer = setInterval(async () => {
      try {
        const run = await getBacktestRun(runId)
        currentRun.value = run
        // update in runs list if present
        const idx = runs.value.findIndex((r) => r.run_id === runId)
        if (idx !== -1) runs.value[idx] = run
        if (run.status === 'completed' || run.status === 'failed') {
          clearInterval(pollTimer!)
          pollTimer = null
          onDone?.(run)
        }
      } catch (err) {
        clearInterval(pollTimer!)
        pollTimer = null
        error.value = err instanceof Error ? err.message : 'Failed to poll run status'
      }
    }, 3000)
  }

  async function loadRuns() {
    loading.value = true
    error.value = null
    try {
      runs.value = await listBacktestRuns()
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to load backtest runs'
    } finally {
      loading.value = false
    }
  }

  async function loadResult(runId: string) {
    loading.value = true
    error.value = null
    try {
      currentResult.value = await getBacktestResult(runId)
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to load backtest result'
    } finally {
      loading.value = false
    }
  }

  function stopPolling() {
    if (pollTimer) {
      clearInterval(pollTimer)
      pollTimer = null
    }
  }

  return {
    runs,
    currentRun,
    currentResult,
    loading,
    error,
    submitBacktest,
    pollRunStatus,
    loadRuns,
    loadResult,
    stopPolling,
  }
})
