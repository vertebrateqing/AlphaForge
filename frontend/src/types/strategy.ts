export type StrategyType = 'rule' | 'ai'

export interface Strategy {
  id: string
  name: string
  type: StrategyType
  codePath?: string
  paramsSchema: Record<string, unknown>
  description?: string
  createdAt: Date
  updatedAt: Date
}

export interface StrategyParamSchema {
  name: string
  param_type: 'int' | 'float' | 'str' | 'bool' | 'choice'
  default: unknown
  min?: number
  max?: number
  description?: string
  choices?: unknown[]
}

export interface StrategyInfo {
  strategy_id: string
  name: string
  description: string
  category?: string
  source?: string
  params_schema: StrategyParamSchema[]
  tags?: string[]
}

export interface StrategyConfig {
  config_id: string
  strategy_name: string
  config_name: string
  params: Record<string, unknown>
  description?: string
  created_at: string
}

export interface StrategyConfigCreate {
  strategy_name: string
  config_name: string
  params: Record<string, unknown>
  description?: string
}

export interface GridSearchRequest {
  param_grid: Record<string, unknown[]>
  backtest_config: {
    universe: string[]
    start_date: string
    end_date: string
    initial_capital: number
    commission_rate: number
  }
}
