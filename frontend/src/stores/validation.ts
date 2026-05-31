import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { ValidationReport, ValidationRequest } from '@/types/validation'
import {
  submitValidation as apiSubmitValidation,
  getValidationReport,
  listValidationReports,
} from '@/api/validation'

export const useValidationStore = defineStore('validation', () => {
  const reports = ref<ValidationReport[]>([])
  const currentReport = ref<ValidationReport | null>(null)
  const currentTask = ref<{ task_id: string; status: 'pending' | 'running' | 'completed' | 'failed' } | null>(null)
  const loading = ref(false)
  const error = ref<string | null>(null)

  let pollTimer: ReturnType<typeof setInterval> | null = null

  async function submitValidation(
    data: ValidationRequest,
    onDone?: (report: ValidationReport) => void,
  ): Promise<string> {
    loading.value = true
    error.value = null
    try {
      const result = await apiSubmitValidation(data)
      currentTask.value = { task_id: result.task_id, status: 'pending' }
      pollTask(result.task_id, onDone)
      return result.task_id
    } catch (err) {
      error.value = err instanceof Error ? err.message : '提交验证失败'
      throw err
    } finally {
      loading.value = false
    }
  }

  function pollTask(taskId: string, onDone?: (report: ValidationReport) => void) {
    if (pollTimer) clearInterval(pollTimer)
    pollTimer = setInterval(async () => {
      try {
        const report = await getValidationReport(taskId)
        currentReport.value = report
        if (currentTask.value) {
          currentTask.value.status = 'completed'
        }
        clearInterval(pollTimer!)
        pollTimer = null
        onDone?.(report)
      } catch (err) {
        // Still pending/running — backend returns 404 or similar until done
        if (isTerminalError(err)) {
          clearInterval(pollTimer!)
          pollTimer = null
          if (currentTask.value) {
            currentTask.value.status = 'failed'
          }
          error.value = err instanceof Error ? err.message : '验证失败'
        }
      }
    }, 3000)
  }

  function isTerminalError(err: unknown): boolean {
    if (err instanceof Error && err.message.includes('404')) return false
    // Treat 5xx or non-404 errors as terminal
    return true
  }

  async function loadReports() {
    loading.value = true
    error.value = null
    try {
      reports.value = await listValidationReports()
    } catch (err) {
      error.value = err instanceof Error ? err.message : '加载验证报告失败'
    } finally {
      loading.value = false
    }
  }

  async function loadReport(reportId: string) {
    loading.value = true
    error.value = null
    try {
      currentReport.value = await getValidationReport(reportId)
    } catch (err) {
      error.value = err instanceof Error ? err.message : '加载报告失败'
      throw err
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
    reports,
    currentReport,
    currentTask,
    loading,
    error,
    submitValidation,
    pollTask,
    loadReports,
    loadReport,
    stopPolling,
  }
})
