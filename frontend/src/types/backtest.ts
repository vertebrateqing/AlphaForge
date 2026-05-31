export type BacktestStatus = 'pending' | 'running' | 'completed' | 'failed'

export interface BacktestMetrics {
  totalReturn: number
  annualReturn: number
  sharpeRatio: number
  maxDrawdown: number
  maxDrawdownDuration: number
  winRate: number
  profitFactor: number
  volatility: number
  calmarRatio: number
  sortinoRatio: number
}

export interface BacktestRun {
  id: string
  portfolioId?: string
  strategyId?: string
  status: BacktestStatus
  params: Record<string, unknown>
  startDate: Date
  endDate: Date
  metrics?: BacktestMetrics
  resultPath?: string
  createdAt: Date
  completedAt?: Date
}

export interface BacktestResult {
  runId: string
  dailyReturns: Array<{ date: Date; return: number }>
  positionsHistory: Array<Record<string, unknown>>
  tradesHistory: Array<Record<string, unknown>>
  metrics: BacktestMetrics
  createdAt: Date
}
