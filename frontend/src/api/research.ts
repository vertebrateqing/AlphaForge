import { get, post } from './client'

export interface Factor {
  id: string
  name: string
  category: string
  description?: string
  formula?: string
}

export interface TrainModelRequest {
  model_type: 'xgboost' | 'lightgbm' | 'lstm' | 'transformer'
  hyperparams: Record<string, unknown>
  dataset_config: Record<string, unknown>
}

export interface Experiment {
  experiment_id: string
  model_type: string
  hyperparams: Record<string, unknown>
  metrics: Record<string, number>
  model_path?: string
  created_at: string
}

export async function fetchFactors(): Promise<Factor[]> {
  return get<Factor[]>('/research/factors')
}

export async function trainModel(request: TrainModelRequest): Promise<{ task_id: string }> {
  return post<{ task_id: string }>('/research/train', request)
}

export async function fetchExperiments(): Promise<Experiment[]> {
  return get<Experiment[]>('/research/experiments')
}
