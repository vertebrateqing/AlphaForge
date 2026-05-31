import { get, post } from './client'
import type { ValidationRequest, ValidationReport } from '@/types/validation'

export async function submitValidation(
  data: ValidationRequest,
): Promise<{ task_id: string }> {
  return post<{ task_id: string }>('/validation/run', data)
}

export async function getValidationReport(reportId: string): Promise<ValidationReport> {
  return get<ValidationReport>(`/validation/${reportId}`)
}

export async function listValidationReports(): Promise<ValidationReport[]> {
  return get<ValidationReport[]>('/validation/')
}
