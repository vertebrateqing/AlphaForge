export type BacktestStatus = 'pending' | 'running' | 'completed' | 'failed'

export interface BacktestMetrics {
  total_return?: number
  annual_return?: number
  sharpe_ratio?: number
  max_drawdown?: number
  win_rate?: number
  profit_factor?: number
  volatility?: number
  calmar_ratio?: number
  sortino_ratio?: number
  // legacy camelCase for backward compat
  totalReturn?: number
  annualReturn?: number
  sharpeRatio?: number
  maxDrawdown?: number
  maxDrawdownDuration?: number
  winRate?: number
  profitFactor?: number
}

export interface BacktestRunOut {
  run_id: string
  status: BacktestStatus
  strategy_name: string
  start_date: string
  end_date: string
  initial_capital?: number
  commission_rate?: number
  universe?: string[]
  metrics?: BacktestMetrics
  created_at: string
  completed_at?: string
}

// Legacy alias used by existing store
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

export interface BacktestRunCreate {
  strategy_name: string
  strategy_params: Record<string, unknown>
  universe: string[]
  start_date: string
  end_date: string
  initial_capital: number
  commission_rate: number
}

export interface DailyReturn {
  date: string
  value: number
  return_pct: number
}

export interface TradeRecord {
  date: string
  symbol: string
  side: 'buy' | 'sell'
  price: number
  quantity: number
  commission: number
  pnl?: number
}

export interface BacktestResultOut {
  run_id: string
  daily_returns: DailyReturn[]
  trades: TradeRecord[]
  metrics: BacktestMetrics
}

// Legacy alias
export interface BacktestResult {
  runId: string
  dailyReturns: Array<{ date: Date; return: number }>
  positionsHistory: Array<Record<string, unknown>>
  tradesHistory: Array<Record<string, unknown>>
  metrics: BacktestMetrics
  createdAt: Date
}
