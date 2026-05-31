import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { Portfolio, PortfolioConfig } from '@/types'
import { fetchPortfolios, createPortfolio, updatePortfolio, deletePortfolio, runPortfolioBacktest } from '@/api/portfolio'

export const usePortfolioStore = defineStore('portfolio', () => {
  const portfolios = ref<Portfolio[]>([])
  const loading = ref(false)
  const error = ref<string | null>(null)

  async function loadPortfolios() {
    loading.value = true
    error.value = null
    try {
      portfolios.value = await fetchPortfolios()
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to load portfolios'
    } finally {
      loading.value = false
    }
  }

  async function addPortfolio(config: PortfolioConfig) {
    loading.value = true
    error.value = null
    try {
      const portfolio = await createPortfolio(config)
      portfolios.value.push(portfolio)
      return portfolio
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to create portfolio'
      throw err
    } finally {
      loading.value = false
    }
  }

  async function editPortfolio(id: string, config: Partial<PortfolioConfig>) {
    loading.value = true
    error.value = null
    try {
      const updated = await updatePortfolio(id, config)
      const idx = portfolios.value.findIndex((p) => p.id === id)
      if (idx !== -1) portfolios.value[idx] = updated
      return updated
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to update portfolio'
      throw err
    } finally {
      loading.value = false
    }
  }

  async function removePortfolio(id: string) {
    loading.value = true
    error.value = null
    try {
      await deletePortfolio(id)
      portfolios.value = portfolios.value.filter((p) => p.id !== id)
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to delete portfolio'
      throw err
    } finally {
      loading.value = false
    }
  }

  async function backtestPortfolio(id: string) {
    loading.value = true
    error.value = null
    try {
      const { task_id } = await runPortfolioBacktest(id)
      return task_id
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to run portfolio backtest'
      throw err
    } finally {
      loading.value = false
    }
  }

  return {
    portfolios,
    loading,
    error,
    loadPortfolios,
    addPortfolio,
    editPortfolio,
    removePortfolio,
    backtestPortfolio,
  }
})
