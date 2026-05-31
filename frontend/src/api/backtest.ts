import { get, post } from './client'
import type { BacktestRunCreate, BacktestRunOut, BacktestResultOut, BacktestResult, BacktestRun } from '@/types'

export type { BacktestRunCreate, BacktestRunOut, BacktestResultOut }

// New API matching backend contract
export async function runBacktest(data: BacktestRunCreate): Promise<BacktestRunOut> {
  return post<BacktestRunOut>('/backtests/run', data)
}

export async function listBacktestRuns(): Promise<BacktestRunOut[]> {
  return get<BacktestRunOut[]>('/backtests/runs')
}

export async function getBacktestRun(runId: string): Promise<BacktestRunOut> {
  return get<BacktestRunOut>(`/backtests/runs/${runId}`)
}

export async function getBacktestResult(runId: string): Promise<BacktestResultOut> {
  return get<BacktestResultOut>(`/backtests/results/${runId}`)
}

// Legacy aliases for existing store
export interface RunBacktestRequest {
  portfolio_id?: string
  strategy_id?: string
  params: Record<string, unknown>
  start_date: string
  end_date: string
}

export async function fetchBacktestResult(taskId: string): Promise<BacktestResult> {
  return get<BacktestResult>(`/backtests/results/${taskId}`)
}

export async function fetchBacktestRuns(): Promise<BacktestRun[]> {
  return get<BacktestRun[]>('/backtests/runs')
}
