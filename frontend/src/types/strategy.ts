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

export interface StrategyConfig {
  strategyId: string
  params: Record<string, unknown>
}
