import { get, post, put, del } from './client'
import type { Portfolio, PortfolioConfig } from '@/types'

export async function fetchPortfolios(): Promise<Portfolio[]> {
  return get<Portfolio[]>('/portfolios')
}

export async function createPortfolio(config: PortfolioConfig): Promise<Portfolio> {
  return post<Portfolio>('/portfolios', config)
}

export async function updatePortfolio(id: string, config: Partial<PortfolioConfig>): Promise<Portfolio> {
  return put<Portfolio>(`/portfolios/${id}`, config)
}

export async function deletePortfolio(id: string): Promise<void> {
  return del<void>(`/portfolios/${id}`)
}

export async function runPortfolioBacktest(id: string): Promise<{ task_id: string }> {
  return post<{ task_id: string }>(`/portfolios/${id}/backtest`)
}
