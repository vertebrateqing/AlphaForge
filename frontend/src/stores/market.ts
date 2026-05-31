import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { Bar, Instrument } from '@/types'
import { fetchBars, fetchInstruments } from '@/api/market'

export const useMarketStore = defineStore('market', () => {
  const bars = ref<Bar[]>([])
  const instruments = ref<Instrument[]>([])
  const loading = ref(false)
  const error = ref<string | null>(null)

  async function loadBars(symbol: string, start?: string, end?: string) {
    loading.value = true
    error.value = null
    try {
      bars.value = await fetchBars({ symbol, start, end })
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to load bars'
    } finally {
      loading.value = false
    }
  }

  async function loadInstruments() {
    loading.value = true
    error.value = null
    try {
      instruments.value = await fetchInstruments()
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to load instruments'
    } finally {
      loading.value = false
    }
  }

  return {
    bars,
    instruments,
    loading,
    error,
    loadBars,
    loadInstruments,
  }
})
