import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { Strategy } from '@/types'
import { fetchStrategies, createStrategy, updateStrategy, deleteStrategy } from '@/api/strategy'

export const useStrategyStore = defineStore('strategy', () => {
  const strategies = ref<Strategy[]>([])
  const loading = ref(false)
  const error = ref<string | null>(null)

  async function loadStrategies() {
    loading.value = true
    error.value = null
    try {
      strategies.value = await fetchStrategies()
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to load strategies'
    } finally {
      loading.value = false
    }
  }

  async function addStrategy(
    name: string,
    type: 'rule' | 'ai',
    paramsSchema: Record<string, unknown>,
    codePath?: string,
    description?: string
  ) {
    loading.value = true
    error.value = null
    try {
      const strategy = await createStrategy({ name, type, params_schema: paramsSchema, code_path: codePath, description })
      strategies.value.push(strategy)
      return strategy
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to create strategy'
      throw err
    } finally {
      loading.value = false
    }
  }

  async function editStrategy(id: string, updates: Partial<{ name: string; params_schema: Record<string, unknown>; description: string }>) {
    loading.value = true
    error.value = null
    try {
      const updated = await updateStrategy(id, updates)
      const idx = strategies.value.findIndex((s) => s.id === id)
      if (idx !== -1) strategies.value[idx] = updated
      return updated
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to update strategy'
      throw err
    } finally {
      loading.value = false
    }
  }

  async function removeStrategy(id: string) {
    loading.value = true
    error.value = null
    try {
      await deleteStrategy(id)
      strategies.value = strategies.value.filter((s) => s.id !== id)
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to delete strategy'
      throw err
    } finally {
      loading.value = false
    }
  }

  return {
    strategies,
    loading,
    error,
    loadStrategies,
    addStrategy,
    editStrategy,
    removeStrategy,
  }
})
