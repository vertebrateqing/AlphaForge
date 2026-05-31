import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { Order, Position, Trade } from '@/types'
import { fetchOrders, fetchPositions, fetchTrades, placeOrder } from '@/api/trading'

export const useTradingStore = defineStore('trading', () => {
  const orders = ref<Order[]>([])
  const positions = ref<Position[]>([])
  const trades = ref<Trade[]>([])
  const loading = ref(false)
  const error = ref<string | null>(null)

  async function loadOrders() {
    loading.value = true
    error.value = null
    try {
      orders.value = await fetchOrders()
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to load orders'
    } finally {
      loading.value = false
    }
  }

  async function loadPositions() {
    loading.value = true
    error.value = null
    try {
      positions.value = await fetchPositions()
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to load positions'
    } finally {
      loading.value = false
    }
  }

  async function loadTrades() {
    loading.value = true
    error.value = null
    try {
      trades.value = await fetchTrades()
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to load trades'
    } finally {
      loading.value = false
    }
  }

  async function submitOrder(
    portfolioId: string,
    symbol: string,
    side: 'buy' | 'sell',
    quantity: number,
    orderType: 'market' | 'limit',
    price?: number
  ) {
    loading.value = true
    error.value = null
    try {
      const order = await placeOrder({ portfolio_id: portfolioId, symbol, side, quantity, order_type: orderType, price })
      orders.value.unshift(order)
      return order
    } catch (err) {
      error.value = err instanceof Error ? err.message : 'Failed to place order'
      throw err
    } finally {
      loading.value = false
    }
  }

  return {
    orders,
    positions,
    trades,
    loading,
    error,
    loadOrders,
    loadPositions,
    loadTrades,
    submitOrder,
  }
})
