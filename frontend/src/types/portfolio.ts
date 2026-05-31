// StrategyConfig available from './strategy' when needed

export type PortfolioStatus = 'active' | 'paused' | 'stopped'

export interface PortfolioStrategy {
  strategyId: string
  weight: number
  params: Record<string, unknown>
}

export interface Portfolio {
  id: string
  name: string
  strategies: PortfolioStrategy[]
  rebalanceFreq: string
  maxDrawdownLimit?: number
  status: PortfolioStatus
  createdAt: Date
  updatedAt: Date
}

export interface PortfolioConfig {
  name: string
  strategies: PortfolioStrategy[]
  rebalanceFreq: string
  maxDrawdownLimit?: number
}
