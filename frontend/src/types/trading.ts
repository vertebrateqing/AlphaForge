export type OrderSide = 'buy' | 'sell'

export type OrderType = 'market' | 'limit'

export type OrderStatus =
  | 'created'
  | 'submitted'
  | 'partial_filled'
  | 'filled'
  | 'rejected'
  | 'cancelled'

export interface Order {
  id: string
  portfolioId: string
  symbol: string
  side: OrderSide
  quantity: number
  price?: number
  orderType: OrderType
  status: OrderStatus
  filledQty: number
  avgPrice?: number
  externalId?: string
  createdAt: Date
  updatedAt: Date
}

export interface Position {
  id: string
  portfolioId: string
  symbol: string
  quantity: number
  avgCost: number
  marketPrice?: number
  unrealizedPnl?: number
  updatedAt: Date
}

export interface Trade {
  id: string
  orderId: string
  symbol: string
  side: OrderSide
  quantity: number
  price: number
  amount: number
  tradeTime: Date
}
