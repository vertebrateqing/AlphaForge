import { get, post, put, del } from './client'
import type { Strategy } from '@/types'

export interface CreateStrategyRequest {
  name: string
  type: 'rule' | 'ai'
  code_path?: string
  params_schema: Record<string, unknown>
  description?: string
}

export async function fetchStrategies(): Promise<Strategy[]> {
  return get<Strategy[]>('/strategies')
}

export async function createStrategy(request: CreateStrategyRequest): Promise<Strategy> {
  return post<Strategy>('/strategies', request)
}

export async function updateStrategy(id: string, request: Partial<CreateStrategyRequest>): Promise<Strategy> {
  return put<Strategy>(`/strategies/${id}`, request)
}

export async function deleteStrategy(id: string): Promise<void> {
  return del<void>(`/strategies/${id}`)
}
