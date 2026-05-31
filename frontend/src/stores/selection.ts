import { defineStore } from 'pinia'
import { ref } from 'vue'
import type {
  SavedSelectionConfig,
  SelectionResult,
  SelectionRunRequest,
} from '@/types/validation'
import {
  runSelection as apiRunSelection,
  listSelectionConfigs,
  createSelectionConfig as apiCreateSelectionConfig,
  deleteSelectionConfig as apiDeleteSelectionConfig,
} from '@/api/selection'

export const useSelectionStore = defineStore('selection', () => {
  const configs = ref<SavedSelectionConfig[]>([])
  const currentResult = ref<SelectionResult | null>(null)
  const loading = ref(false)
  const error = ref<string | null>(null)

  async function runSelection(data: SelectionRunRequest) {
    loading.value = true
    error.value = null
    try {
      currentResult.value = await apiRunSelection(data)
    } catch (err) {
      error.value = err instanceof Error ? err.message : '选股执行失败'
      throw err
    } finally {
      loading.value = false
    }
  }

  async function loadConfigs() {
    loading.value = true
    error.value = null
    try {
      configs.value = await listSelectionConfigs()
    } catch (err) {
      error.value = err instanceof Error ? err.message : '加载配置失败'
    } finally {
      loading.value = false
    }
  }

  async function saveConfig(data: Omit<SavedSelectionConfig, 'config_id' | 'created_at'>) {
    loading.value = true
    error.value = null
    try {
      const saved = await apiCreateSelectionConfig(data)
      configs.value.push(saved)
      return saved
    } catch (err) {
      error.value = err instanceof Error ? err.message : '保存配置失败'
      throw err
    } finally {
      loading.value = false
    }
  }

  async function deleteConfig(configId: string) {
    loading.value = true
    error.value = null
    try {
      await apiDeleteSelectionConfig(configId)
      configs.value = configs.value.filter((c) => c.config_id !== configId)
    } catch (err) {
      error.value = err instanceof Error ? err.message : '删除配置失败'
      throw err
    } finally {
      loading.value = false
    }
  }

  return {
    configs,
    currentResult,
    loading,
    error,
    runSelection,
    loadConfigs,
    saveConfig,
    deleteConfig,
  }
})
