/** SSE reader for agent runs. Framing lives in `sse.ts`. */

import { readEventStream } from './sse'

export interface ProgressPayload {
  stage: string
  label: string
  detail: string | null
  count: number | null
  done: number | null
  total: number | null
}

export interface StreamHandlers {
  onProgress?: (payload: ProgressPayload) => void
  onToken?: (text: string) => void
  onGraphReady?: (payload: { chat_id: string; version: number }) => void
  onDone?: (payload: { message_id: string }) => void
  onError?: (message: string) => void
}

export async function streamAgentRun(
  chatId: string,
  content: string,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`/api/chats/${chatId}/messages`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ content }),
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
        case 'graph_ready':
          handlers.onGraphReady?.(payload as { chat_id: string; version: number })
          break
        case 'done':
          handlers.onDone?.(payload as { message_id: string })
          break
        case 'error':
          handlers.onError?.((payload as { message: string }).message)
          break
      }
    },
    handlers.onError,
  )
}
