/**
 * SSE reader for a deep scan.
 *
 * The scan is keyed on a paper, not a chat, so its stream is independent of the
 * agent run — a scan and a graph build can be in flight at the same time.
 */

import { readEventStream } from './sse'
import type { ProgressPayload } from './agentStream'

export interface ScanRequest {
  title?: string
  pdf_url?: string | null
  arxiv_id?: string | null
  authors?: string[]
  year?: number | null
  venue?: string | null
  citation_count?: number | null
  abstract?: string | null
  attachment_chat_id?: string | null
  attachment_id?: string | null
  force?: boolean
}

export interface ScanHandlers {
  onProgress?: (payload: ProgressPayload) => void
  onToken?: (text: string) => void
  onReportReady?: (paperId: string) => void
  onDone?: () => void
  onError?: (message: string) => void
}

export async function streamScan(
  paperId: string,
  body: ScanRequest,
  handlers: ScanHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`/api/papers/${encodeURIComponent(paperId)}/scan`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })

  await readEventStream(
    response,
    (name, payload) => {
      switch (name) {
        case 'progress':
          handlers.onProgress?.(payload as ProgressPayload)
          break
        case 'token':
          handlers.onToken?.((payload as { text: string }).text)
          break
        case 'report_ready':
          handlers.onReportReady?.((payload as { paper_id: string }).paper_id)
          break
        case 'done':
          handlers.onDone?.()
          break
        case 'error':
          handlers.onError?.((payload as { message: string }).message)
          break
      }
    },
    handlers.onError,
  )
}
