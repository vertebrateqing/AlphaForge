// ─── Validation Types ────────────────────────────────────────────────────────

export type ValidationVerdict = 'strong' | 'moderate' | 'weak' | 'invalid'

export interface ICDataPoint {
  date: string
  ic: number
}

export interface ICReport {
  factor_name: string
  ic_series: ICDataPoint[]
  ic_mean: number
  ic_std: number
  icir: number
  positive_ratio: number
  t_stat: number
  p_value: number
  verdict: ValidationVerdict
}

export interface NavDataPoint {
  date: string
  nav: number
}

export interface GroupStats {
  group: number
  annualized_return: number
  sharpe_ratio: number
  max_drawdown: number
  nav_series: NavDataPoint[]
}

export interface QuintileResult {
  factor_name: string
  n_groups: number
  groups: GroupStats[]
  spread_return: number
  long_short_sharpe: number
  monotonicity_score: number
  verdict: ValidationVerdict
}

export interface ExcessDataPoint {
  date: string
  excess: number
  cum_excess: number
}

export interface BenchmarkReport {
  annualized_excess_return: number
  tracking_error: number
  information_ratio: number
  beta: number
  alpha: number
  excess_return_series: ExcessDataPoint[]
  verdict: ValidationVerdict
}

export interface ValidationReport {
  report_id: string
  factor_name?: string
  experiment_id?: string
  universe: string[]
  start_date: string
  end_date: string
  forward_days: number
  ic_report: ICReport
  quintile_result: QuintileResult
  benchmark_report: BenchmarkReport
  overall_verdict: ValidationVerdict
  created_at: string
}

export interface ValidationRequest {
  factor_name?: string
  experiment_id?: string
  universe: string[]
  start_date: string
  end_date: string
  forward_days: number
}

// ─── Selection Types ──────────────────────────────────────────────────────────

export interface FilterConfig {
  exclude_st: boolean
  exclude_suspended: boolean
  min_price: number
  max_price: number
  min_turnover_million: number
  max_recent_return_5d: number
  min_listing_days: number
}

export interface FactorWeight {
  name: string
  weight: number
  direction: number
}

export interface ScoreConfig {
  mode: 'factor' | 'ml' | 'hybrid'
  factor_weights: FactorWeight[]
  experiment_id?: string
  hybrid_alpha: number
}

export interface SelectionConfig {
  filter_config: FilterConfig
  score_config: ScoreConfig
  top_n: number
  weight_scheme: 'equal' | 'score_proportional'
}

export interface StockRank {
  symbol: string
  rank: number
  score: number
  weight: number
}

export interface SelectionResult {
  as_of_date: string
  universe_size: number
  filtered_size: number
  selected: StockRank[]
}

export interface SelectionRunRequest {
  universe: string[]
  config: SelectionConfig
  as_of_date?: string
}

export interface SavedSelectionConfig {
  config_id: string
  name: string
  universe: string[]
  config: SelectionConfig
  created_at?: string
}
