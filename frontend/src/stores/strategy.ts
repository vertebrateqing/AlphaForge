import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { StrategyInfo, StrategyConfig, StrategyConfigCreate, GridSearchRequest } from '@/types'
import {
  listStrategies,
  listStrategyConfigs,
  createStrategyConfig,
  deleteStrategyConfig,
  runGridSearch,
} from '@/api/strategy'

export const useStrategyStore = defineStore('strategy', () => {
  const strategies = ref<StrategyInfo[]>([])
  const configs = ref<StrategyConfig[]>([])
  const loading = ref(false)
  const error = ref<string | null>(null)

  async function loadStrategies() {
    loading.value = true
    error.value = null
    try {
      strategies.value = await listStrategies()
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to load strategies'
    } finally {
      loading.value = false
    }
  }

  async function loadConfigs() {
    loading.value = true
    error.value = null
    try {
      configs.value = await listStrategyConfigs()
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to load strategy configs'
    } finally {
      loading.value = false
    }
  }

  async function createConfig(data: StrategyConfigCreate): Promise<StrategyConfig> {
    loading.value = true
    error.value = null
    try {
      const config = await createStrategyConfig(data)
      configs.value.push(config)
      return config
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to create strategy config'
      throw err
    } finally {
      loading.value = false
    }
  }

  async function deleteConfig(configId: string) {
    loading.value = true
    error.value = null
    try {
      await deleteStrategyConfig(configId)
      configs.value = configs.value.filter((c) => c.config_id !== configId)
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to delete strategy config'
      throw err
    } finally {
      loading.value = false
    }
  }

  async function startGridSearch(
    strategyName: string,
    data: GridSearchRequest
  ): Promise<{ task_id: string }> {
    loading.value = true
    error.value = null
    try {
      return await runGridSearch(strategyName, data)
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to start grid search'
      throw err
    } finally {
      loading.value = false
    }
  }

  return {
    strategies,
    configs,
    loading,
    error,
    loadStrategies,
    loadConfigs,
    createConfig,
    deleteConfig,
    startGridSearch,
  }
})
