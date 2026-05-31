import { get } from './client'
import type { Bar, Instrument, Tick } from '@/types'

export interface BarsParams {
  symbol: string
  start?: string
  end?: string
  freq?: 'daily' | 'minute'
}

export async function fetchBars(params: BarsParams): Promise<Bar[]> {
  const { symbol, start, end, freq } = params
  return get<Bar[]>(`/market/bars/${symbol}`, {
    params: { start, end, freq },
  })
}

export async function fetchInstruments(): Promise<Instrument[]> {
  return get<Instrument[]>('/market/instruments')
}

export async function fetchTick(symbol: string): Promise<Tick> {
  return get<Tick>(`/market/tick/${symbol}`)
}
