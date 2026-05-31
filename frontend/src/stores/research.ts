import { defineStore } from 'pinia'
import { ref } from 'vue'
import type {
  FactorOut,
  FactorICRequest,
  FactorICReport,
  TrainTaskCreate,
  TrainTaskOut,
  ExperimentRecord,
  AutoResearchConfig,
  AutoResearchStatus,
  ExperimentComparison,
} from '@/types'
import {
  listFactors,
  computeFactorIC,
  submitTrainTask,
  getTrainTask,
  listExperiments,
  submitAutoResearch,
  getAutoResearchStatus,
  compareExperiments,
} from '@/api/research'

export const useResearchStore = defineStore('research', () => {
  const factors = ref<FactorOut[]>([])
  const icReports = ref<FactorICReport[]>([])
  const experiments = ref<ExperimentRecord[]>([])
  const currentTask = ref<TrainTaskOut | null>(null)
  const autoResearchTask = ref<AutoResearchStatus | null>(null)
  const comparisonResult = ref<ExperimentComparison | null>(null)
  const loading = ref(false)
  const error = ref<string | null>(null)

  let trainPollTimer: ReturnType<typeof setInterval> | null = null
  let autoPollTimer: ReturnType<typeof setInterval> | null = null

  async function loadFactors(category?: string) {
    loading.value = true
    error.value = null
    try {
      factors.value = await listFactors(category)
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to load factors'
    } finally {
      loading.value = false
    }
  }

  async function computeIC(data: FactorICRequest) {
    loading.value = true
    error.value = null
    try {
      icReports.value = await computeFactorIC(data)
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to compute factor IC'
      throw err
    } finally {
      loading.value = false
    }
  }

  async function submitTrain(data: TrainTaskCreate): Promise<string> {
    loading.value = true
    error.value = null
    try {
      const task = await submitTrainTask(data)
      currentTask.value = task
      return task.task_id
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to submit train task'
      throw err
    } finally {
      loading.value = false
    }
  }

  function pollTrainTask(taskId: string, onDone?: (task: TrainTaskOut) => void) {
    if (trainPollTimer) clearInterval(trainPollTimer)
    trainPollTimer = setInterval(async () => {
      try {
        const task = await getTrainTask(taskId)
        currentTask.value = task
        if (task.status === 'completed' || task.status === 'failed') {
          clearInterval(trainPollTimer!)
          trainPollTimer = null
          onDone?.(task)
        }
      } catch (err) {
        clearInterval(trainPollTimer!)
        trainPollTimer = null
        error.value = err instanceof Error ? err.message : 'Failed to poll train task'
      }
    }, 3000)
  }

  async function loadExperiments(params?: { model_type?: string }) {
    loading.value = true
    error.value = null
    try {
      experiments.value = await listExperiments(params)
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to load experiments'
    } finally {
      loading.value = false
    }
  }

  async function startAutoResearch(data: AutoResearchConfig): Promise<string> {
    loading.value = true
    error.value = null
    try {
      const result = await submitAutoResearch(data)
      autoResearchTask.value = {
        task_id: result.task_id,
        status: 'pending',
        progress: 0,
        message: '正在启动...',
      }
      return result.task_id
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to start auto research'
      throw err
    } finally {
      loading.value = false
    }
  }

  function pollAutoResearch(taskId: string, onDone?: (status: AutoResearchStatus) => void) {
    if (autoPollTimer) clearInterval(autoPollTimer)
    autoPollTimer = setInterval(async () => {
      try {
        const status = await getAutoResearchStatus(taskId)
        autoResearchTask.value = status
        if (status.status === 'completed' || status.status === 'failed') {
          clearInterval(autoPollTimer!)
          autoPollTimer = null
          onDone?.(status)
        }
      } catch (err) {
        clearInterval(autoPollTimer!)
        autoPollTimer = null
        error.value = err instanceof Error ? err.message : 'Failed to poll auto research'
      }
    }, 3000)
  }

  async function runCompareExperiments(experimentIds: string[]) {
    loading.value = true
    error.value = null
    try {
      comparisonResult.value = await compareExperiments(experimentIds)
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to compare experiments'
      throw err
    } finally {
      loading.value = false
    }
  }

  function stopPolling() {
    if (trainPollTimer) {
      clearInterval(trainPollTimer)
      trainPollTimer = null
    }
    if (autoPollTimer) {
      clearInterval(autoPollTimer)
      autoPollTimer = null
    }
  }

  return {
    factors,
    icReports,
    experiments,
    currentTask,
    autoResearchTask,
    comparisonResult,
    loading,
    error,
    loadFactors,
    computeIC,
    submitTrain,
    pollTrainTask,
    loadExperiments,
    startAutoResearch,
    pollAutoResearch,
    runCompareExperiments,
    stopPolling,
  }
})
