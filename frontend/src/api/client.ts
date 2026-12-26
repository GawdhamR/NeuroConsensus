import { authHeader, refreshAccessToken } from './auth'
export type BackendMode = 'Connected research backend' | 'Backend unavailable' | 'Backend configuration error';

const base = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '');

function headersFor(init: RequestInit): HeadersInit {
  const provided = new Headers(init.headers ?? {})
  for (const [key, value] of Object.entries(authHeader())) provided.set(key, value)
  if (init.body && !(init.body instanceof FormData) && !provided.has('Content-Type')) {
    provided.set('Content-Type', 'application/json')
  }
  return provided
}

async function request(path: string, init: RequestInit, retryAuth: boolean): Promise<Response> {
  const url = /^https?:\/\//i.test(path) ? path : `${base}${path}`
  const response = await fetch(url, {
    ...init,
    credentials: 'include',
    cache: 'no-store',
    headers: headersFor(init),
  })
  if (response.status === 401 && retryAuth && await refreshAccessToken()) {
    return request(path, init, false)
  }
  return response
}

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await request(path, init, true)
  if (!response.ok) {
    let detail: unknown
    try { detail = await response.json() } catch { detail = { code: `HTTP_${response.status}` } }
    throw new Error(JSON.stringify(detail))
  }
  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

export async function apiDownload(path: string): Promise<Blob> {
  const response = await request(path, {}, true)
  if (!response.ok) throw new Error(`Download failed (${response.status})`)
  return response.blob()
}

export async function uploadFile(path: string, file: File): Promise<Record<string, unknown>> {
  const body = new FormData()
  body.append('file', file, file.name)
  return api<Record<string, unknown>>(path, {method:'PUT', body})
}

export async function backendMode(): Promise<{mode: BackendMode; detail: string}> {
  try {
    const [health, ready] = await Promise.all([
      fetch(`${base}/healthz`, {cache:'no-store', credentials:'include'}),
      fetch(`${base}/readyz`, {cache:'no-store', credentials:'include'}),
    ])
    if (health.ok && ready.ok) return {mode:'Connected research backend', detail:'API and required dependencies report ready.'}
    if (health.ok && !ready.ok) return {mode:'Backend configuration error', detail:'API is alive but one or more required dependencies are not ready.'}
    return {mode:'Backend unavailable', detail:'Backend health check failed.'}
  } catch {
    return {mode:'Backend unavailable', detail:'Backend could not be reached.'}
  }
}
