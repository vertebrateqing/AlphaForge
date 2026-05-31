import { get, post, del } from './client'
import type { StrategyInfo, StrategyConfig, StrategyConfigCreate, GridSearchRequest, Strategy } from '@/types'

export type { StrategyInfo, StrategyConfig, StrategyConfigCreate, GridSearchRequest }

export async function listStrategies(): Promise<StrategyInfo[]> {
  return get<StrategyInfo[]>('/strategies/')
}

export async function getStrategy(name: string): Promise<StrategyInfo> {
  return get<StrategyInfo>(`/strategies/${name}`)
}

export async function listStrategyConfigs(): Promise<StrategyConfig[]> {
  return get<StrategyConfig[]>('/strategies/configs')
}

export async function createStrategyConfig(data: StrategyConfigCreate): Promise<StrategyConfig> {
  return post<StrategyConfig>('/strategies/configs', data)
}

export async function deleteStrategyConfig(configId: string): Promise<void> {
  return del<void>(`/strategies/configs/${configId}`)
}

export async function runGridSearch(
  strategyName: string,
  data: GridSearchRequest
): Promise<{ task_id: string }> {
  return post<{ task_id: string }>(`/strategies/${strategyName}/grid-search`, data)
}

// Legacy functions for existing store compatibility
export interface CreateStrategyRequest {
  name: string
  type: 'rule' | 'ai'
  code_path?: string
  params_schema: Record<string, unknown>
  description?: string
}

export async function fetchStrategies(): Promise<Strategy[]> {
  return get<Strategy[]>('/strategies/')
}

export async function createStrategy(request: CreateStrategyRequest): Promise<Strategy> {
  return post<Strategy>('/strategies', request)
}

export async function updateStrategy(id: string, request: Partial<CreateStrategyRequest>): Promise<Strategy> {
  const { put } = await import('./client')
  return put<Strategy>(`/strategies/${id}`, request)
}

export async function deleteStrategy(id: string): Promise<void> {
  return del<void>(`/strategies/${id}`)
}
