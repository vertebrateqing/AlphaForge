export const APP_NAME = 'AlphaForge'

export const DEFAULT_PAGE_SIZE = 20

export const ORDER_SIDES = ['buy', 'sell'] as const

export const ORDER_TYPES = ['market', 'limit'] as const

export const ORDER_STATUSES = [
  'created',
  'submitted',
  'partial_filled',
  'filled',
  'rejected',
  'cancelled',
] as const

export const STRATEGY_TYPES = ['rule', 'ai'] as const

export const PORTFOLIO_STATUSES = ['active', 'paused', 'stopped'] as const

export const BACKTEST_STATUSES = ['pending', 'running', 'completed', 'failed'] as const
