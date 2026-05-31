import { get, post } from './client'
import type {
  FactorOut,
  FactorICRequest,
  FactorICReport,
  TrainTaskCreate,
  TrainTaskOut,
  ExperimentRecord,
  AutoResearchConfig,
  AutoResearchStatus,
  ExperimentComparison,
} from '@/types'

export async function listFactors(category?: string): Promise<FactorOut[]> {
  return get<FactorOut[]>('/research/factors', category ? { params: { category } } : undefined)
}

export async function computeFactorIC(data: FactorICRequest): Promise<FactorICReport[]> {
  return post<FactorICReport[]>('/research/factors/ic', data)
}

export async function submitTrainTask(data: TrainTaskCreate): Promise<TrainTaskOut> {
  return post<TrainTaskOut>('/research/train', data)
}

export async function getTrainTask(taskId: string): Promise<TrainTaskOut> {
  return get<TrainTaskOut>(`/research/train/${taskId}`)
}

export async function listExperiments(params?: { model_type?: string }): Promise<ExperimentRecord[]> {
  return get<ExperimentRecord[]>('/research/experiments', params ? { params } : undefined)
}

export async function getExperiment(experimentId: string): Promise<ExperimentRecord> {
  return get<ExperimentRecord>(`/research/experiments/${experimentId}`)
}

export async function submitAutoResearch(data: AutoResearchConfig): Promise<{ task_id: string }> {
  return post<{ task_id: string }>('/research/auto-research', data)
}

export async function getAutoResearchStatus(taskId: string): Promise<AutoResearchStatus> {
  return get<AutoResearchStatus>(`/research/auto-research/${taskId}`)
}

export async function compareExperiments(experimentIds: string[]): Promise<ExperimentComparison> {
  return post<ExperimentComparison>('/research/experiments/compare', { experiment_ids: experimentIds })
}
