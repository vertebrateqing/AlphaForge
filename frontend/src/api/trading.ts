import { get, post } from './client'
import type { Order, Position, Trade } from '@/types'

export interface PlaceOrderRequest {
  portfolio_id: string
  symbol: string
  side: 'buy' | 'sell'
  quantity: number
  price?: number
  order_type: 'market' | 'limit'
}

export async function placeOrder(request: PlaceOrderRequest): Promise<Order> {
  return post<Order>('/trading/orders', request)
}

export async function fetchOrders(): Promise<Order[]> {
  return get<Order[]>('/trading/orders')
}

export async function fetchPositions(): Promise<Position[]> {
  return get<Position[]>('/trading/positions')
}

export async function fetchTrades(): Promise<Trade[]> {
  return get<Trade[]>('/trading/trades')
}
