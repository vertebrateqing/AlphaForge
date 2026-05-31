import { get, post } from './client'
import type { Bar, Instrument } from '@/types'

export type { Bar, Instrument }

export async function fetchBars(
  symbol: string,
  start?: string,
  end?: string
): Promise<Bar[]> {
  return get<Bar[]>(`/market/bars/${symbol}`, {
    params: { start, end },
  })
}

export async function fetchInstruments(params?: {
  page?: number
  page_size?: number
  search?: string
}): Promise<Instrument[]> {
  return get<Instrument[]>('/market/instruments', params ? { params } : undefined)
}

export async function syncSymbol(symbol: string): Promise<{ symbol: string; count: number; message: string }> {
  return post<{ symbol: string; count: number; message: string }>(`/market/sync/${symbol}`)
}

// Legacy alias
export interface BarsParams {
  symbol: string
  start?: string
  end?: string
  freq?: 'daily' | 'minute'
}
