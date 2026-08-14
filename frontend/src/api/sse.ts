/**
 * Shared SSE reader.
 *
 * EventSource can't issue a POST, so every stream in the app is consumed from
 * fetch's ReadableStream and parsed here. There is exactly one parser because
 * of one bug that is invisible until it isn't: **sse-starlette terminates
 * frames with CRLF**, so splitting on `\n\n` silently matches nothing and the
 * UI shows no progress at all. A second copy of this loop would be a second
 * chance to get that wrong.
 *
 * sse-starlette also emits `: ping` comment lines to keep long runs alive.
 */

export type SSEHandler = (event: string, payload: unknown) => void

export async function readEventStream(
  response: Response,
  onEvent: SSEHandler,
  onFailure?: (message: string) => void,
): Promise<void> {
  if (!response.ok || !response.body) {
    const detail = await response.text().catch(() => '')
    onFailure?.(detail || `Request failed with ${response.status}`)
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

    try {
      onEvent(name, JSON.parse(dataLines.join('\n')))
    } catch {
      /* a frame we can't parse is a frame we ignore */
    }
  }

  for (;;) {
    const { done, value } = await reader.read()
    if (done) break

    // Normalise before splitting; a lone trailing \r stays buffered and is
    // normalised once its \n arrives in the next chunk.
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
