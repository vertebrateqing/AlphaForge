import { get, post } from './client'
import type { BacktestRun, BacktestResult } from '@/types'

export interface RunBacktestRequest {
  portfolio_id?: string
  strategy_id?: string
  params: Record<string, unknown>
  start_date: string
  end_date: string
}

export async function runBacktest(request: RunBacktestRequest): Promise<{ task_id: string }> {
  return post<{ task_id: string }>('/backtest/run', request)
}

export async function fetchBacktestResult(taskId: string): Promise<BacktestResult> {
  return get<BacktestResult>(`/backtest/results/${taskId}`)
}

export async function fetchBacktestRuns(): Promise<BacktestRun[]> {
  return get<BacktestRun[]>('/backtest/runs')
}
