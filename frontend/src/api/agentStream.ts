/**
 * SSE reader for agent runs. Framing lives in `sse.ts`.
 *
 * A run is a background task on the server: it does not depend on this
 * connection and keeps going if it drops. Every event carries an increasing
 * id, so when the stream breaks mid-run the reader reattaches with
 * `/run/stream?after=<last id>` and carries on with nothing lost or repeated.
 * A page that loads while a run is in progress attaches from 0 and replays the
 * whole log, which rebuilds the stage list and the streamed reply.
 */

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
  /** The connection dropped mid-run; a reattach is scheduled. */
  onReconnecting?: () => void
  /** The run can no longer be followed (evicted, or the server restarted).
   *  Whatever it produced is in the persisted chat. */
  onLost?: () => void
}

export interface RunStatus {
  run_id: string | null
  state: 'running' | 'done' | 'error'
  last_event_id: number
  started_at: string | null
  finished_at: string | null
  /** False when the run is on another server process and can't be followed. */
  attachable: boolean
}

/** The chat's active or most recent run, or null if there is none. */
export async function getRunStatus(chatId: string): Promise<RunStatus | null> {
  const response = await fetch(`/api/chats/${chatId}/run`)
  if (!response.ok) return null
  return (await response.json()) as RunStatus | null
}

/** Start a run with a new message and follow it to the end. */
export function streamAgentRun(
  chatId: string,
  content: string,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const start = () =>
    fetch(`/api/chats/${chatId}/messages`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ content }),
      signal,
    })
  return follow(chatId, start, 0, null, handlers, signal)
}

/** Follow a run that is already in progress, from the event after `after`. */
export function attachAgentRun(
  chatId: string,
  after: number,
  runId: string | null,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  return follow(chatId, null, after, runId, handlers, signal)
}

const BACKOFF_MS = [300, 1000, 2000, 4000]
const MAX_ATTEMPTS = 8

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, ms)
    signal?.addEventListener(
      'abort',
      () => {
        clearTimeout(timer)
        resolve()
      },
      { once: true },
    )
  })
}

async function errorDetail(response: Response): Promise<string> {
  const text = await response.text().catch(() => '')
  try {
    return (JSON.parse(text) as { detail?: string }).detail ?? text
  } catch {
    return text || `Request failed with ${response.status}`
  }
}

async function follow(
  chatId: string,
  start: (() => Promise<Response>) | null,
  after: number,
  knownRunId: string | null,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  let lastId = after
  let runId = knownRunId
  let finished = false
  let attempt = 0

  const reattach = () => {
    const params = new URLSearchParams({ after: String(lastId) })
    // Pinning the run id turns "that run is gone" into a 404 instead of
    // silently replaying a different run's events.
    if (runId) params.set('run_id', runId)
    return fetch(`/api/chats/${chatId}/run/stream?${params}`, { signal })
  }

  const onEvent = (name: string, payload: unknown, id?: string) => {
    const n = Number(id)
    if (id !== undefined && Number.isFinite(n)) lastId = n
    attempt = 0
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
        finished = true
        handlers.onDone?.(payload as { message_id: string })
        break
      case 'error':
        finished = true
        handlers.onError?.((payload as { message: string }).message)
        break
    }
  }

  let request = start ?? reattach
  for (;;) {
    const starting = request === start
    let response: Response | null = null
    try {
      response = await request()
    } catch {
      if (signal?.aborted) return
      // The message may never have reached the server, so there is no run to
      // reattach to. Say so rather than guessing.
      if (starting) {
        handlers.onError?.('Could not reach the server.')
        return
      }
    }

    if (response && !response.ok) {
      if (starting) {
        handlers.onError?.(await errorDetail(response)) // e.g. 409: already running
        return
      }
      if (response.status === 404) {
        handlers.onLost?.()
        return
      }
    } else if (response) {
      runId = response.headers.get('X-Run-Id') ?? runId
      try {
        await readEventStream(response, onEvent)
      } catch {
        if (signal?.aborted) return
      }
      if (finished || signal?.aborted) return
    }

    // The stream broke (or the server answered 5xx) before the run ended.
    attempt += 1
    if (attempt > MAX_ATTEMPTS) {
      handlers.onError?.('Lost the connection to the run. Reload to check on it.')
      return
    }
    handlers.onReconnecting?.()
    await sleep(BACKOFF_MS[Math.min(attempt - 1, BACKOFF_MS.length - 1)], signal)
    if (signal?.aborted) return
    request = reattach
  }
}
