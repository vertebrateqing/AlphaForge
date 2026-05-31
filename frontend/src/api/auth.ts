import { post } from './client'

export interface LoginRequest {
  username: string
  password: string
}

export interface LoginResponse {
  access_token: string
  token_type: string
}

export interface UserProfile {
  id: string
  username: string
  created_at: string
}

export async function login(credentials: LoginRequest): Promise<LoginResponse> {
  return post<LoginResponse>('/auth/login', credentials)
}

export async function getProfile(): Promise<UserProfile> {
  return post<UserProfile>('/auth/profile')
}
