import type {
  BenchmarkInfo,
  EvalRun,
  EvalRunSummary,
  GraphQuality,
  MetricsResponse,
} from '../types/eval'

async function get<T>(path: string): Promise<T> {
  const response = await fetch(path)
  if (!response.ok) {
    let detail = await response.text()
    try {
      detail = JSON.parse(detail).detail ?? detail
    } catch {
      /* plain-text error */
    }
    throw new Error(`${response.status}: ${detail}`)
  }
  return response.json() as Promise<T>
}

export const evalApi = {
  metrics: () => get<MetricsResponse>('/api/eval/metrics'),
  benchmarks: () => get<BenchmarkInfo[]>('/api/eval/benchmarks'),
  runs: () => get<EvalRunSummary[]>('/api/eval/runs'),
  run: (id: string) => get<EvalRun>(`/api/eval/runs/${encodeURIComponent(id)}`),
  /** Intrinsic metrics for one graph version. The first request for a version
   *  fetches reference lists from Semantic Scholar (a few seconds); later ones
   *  are served from the server's cache. */
  quality: (chatId: string, version: number, refresh = false) =>
    get<GraphQuality>(
      `/api/chats/${chatId}/graph/versions/${version}/quality${refresh ? '?refresh=true' : ''}`,
    ),
}
