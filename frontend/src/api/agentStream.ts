/**
 * SSE reader for agent runs.
 *
 * EventSource can't issue a POST, so the stream is consumed from fetch's
 * ReadableStream and parsed by hand. sse-starlette also emits `: ping` comment
 * lines to keep long builds alive, which are skipped here.
 */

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

  if (!response.ok || !response.body) {
    const detail = await response.text().catch(() => '')
    handlers.onError?.(detail || `Request failed with ${response.status}`)
    return
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  const dispatch = (rawEvent: string) => {
    let name = 'message'
    const dataLines: string[] = []

    for (const line of rawEvent.split('\n')) {
      if (!line || line.startsWith(':')) continue // comment / heartbeat
      if (line.startsWith('event:')) name = line.slice(6).trim()
      else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim())
    }
    if (!dataLines.length) return

    let payload: unknown
    try {
      payload = JSON.parse(dataLines.join('\n'))
    } catch {
      return
    }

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
  }

  while (true) {
    const { done, value } = await reader.read()
    if (done) break

    // sse-starlette terminates frames with CRLF, so normalise before splitting;
    // a lone trailing \r stays buffered and is normalised once its \n arrives.
    buffer = (buffer + decoder.decode(value, { stream: true })).replace(/\r\n/g, '\n')

    let boundary = buffer.indexOf('\n\n')
    while (boundary !== -1) {
      dispatch(buffer.slice(0, boundary))
      buffer = buffer.slice(boundary + 2)
      boundary = buffer.indexOf('\n\n')
    }
  }
  if (buffer.trim()) dispatch(buffer)
}
