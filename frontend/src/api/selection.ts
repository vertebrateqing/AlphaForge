import { get, post, del } from './client'
import type {
  SelectionRunRequest,
  SelectionResult,
  SavedSelectionConfig,
} from '@/types/validation'

export async function runSelection(data: SelectionRunRequest): Promise<SelectionResult> {
  return post<SelectionResult>('/selection/run', data)
}

export async function listSelectionConfigs(): Promise<SavedSelectionConfig[]> {
  return get<SavedSelectionConfig[]>('/selection/configs')
}

export async function createSelectionConfig(
  data: Omit<SavedSelectionConfig, 'config_id' | 'created_at'>,
): Promise<SavedSelectionConfig> {
  return post<SavedSelectionConfig>('/selection/configs', data)
}

export async function deleteSelectionConfig(configId: string): Promise<void> {
  return del<void>(`/selection/configs/${configId}`)
}
