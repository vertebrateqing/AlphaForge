export type FactorCategory = 'price_volume' | 'financial' | 'microstructure' | 'custom'
export type ModelType = 'lightgbm' | 'xgboost' | 'lstm' | 'transformer'
export type ExperimentStatus = 'running' | 'completed' | 'failed' | 'pending'

export interface FactorOut {
  name: string
  category: FactorCategory
  description: string
  params_schema?: Record<string, unknown>
  ic?: number
  icir?: number
}

export interface FactorICReport {
  factor_name: string
  ic: number
  icir: number
  rank_ic: number
  rank_icir: number
}

export interface FactorICRequest {
  factor_names: string[]
  universe: string[]
  start_date: string
  end_date: string
}

export interface ExperimentRecord {
  experiment_id: string
  name: string
  model_type: ModelType
  hyperparams: Record<string, unknown>
  dataset_config: Record<string, unknown>
  metrics: Record<string, number>
  artifacts: Record<string, string>
  tags: string[]
  status: ExperimentStatus
  created_at: string
  completed_at?: string
}

export interface ExperimentComparison {
  experiments: ExperimentRecord[]
  comparison_metrics: Record<string, Record<string, number>>
}

export interface AutoResearchConfig {
  experiment_name: string
  universe: string[]
  start_date: string
  end_date: string
  model_types: ModelType[]
  auto_factor_selection: boolean
}

export interface AutoResearchStatus {
  task_id: string
  status: 'pending' | 'running' | 'completed' | 'failed'
  progress: number
  message: string
  best_experiment_id?: string
  results?: Record<string, unknown>
}

export interface TrainTaskCreate {
  model_type: ModelType
  factor_names: string[]
  universe: string[]
  start_date: string
  end_date: string
  hyperparams?: Record<string, unknown>
  experiment_name: string
}

export interface TrainTaskOut {
  task_id: string
  status: ExperimentStatus
  experiment_id?: string
  metrics?: Record<string, number>
  created_at: string
}
