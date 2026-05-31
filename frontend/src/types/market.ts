export interface Bar {
  symbol: string
  date: Date
  open: number
  high: number
  low: number
  close: number
  volume: number
  amount: number
  adjFactor?: number
  isSt?: boolean
  isSuspend?: boolean
}

export interface MinuteBar extends Bar {
  time: string
}

export interface Instrument {
  symbol: string
  name: string
  listDate: Date
  delistDate?: Date
  exchange: string
  industry?: string
}

export interface Tick {
  symbol: string
  price: number
  volume: number
  bid: number
  ask: number
  timestamp: Date
}
