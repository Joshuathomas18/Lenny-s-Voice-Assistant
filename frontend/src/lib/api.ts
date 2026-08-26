/**
 * Typed API client.
 *
 * The chat endpoint streams Server-Sent Events over a POST, which `EventSource`
 * cannot do (it is GET-only). So we read the `fetch` body stream and parse SSE
 * frames by hand — that is the reason for `streamMessage` below rather than a
 * one-line EventSource subscription.
 */

const BASE = import.meta.env.VITE_API_BASE_URL ?? ''

export interface Citation {
  marker: string
  title: string
  guest?: string | null
  speaker?: string | null
  ts_start?: string | null
  source_url?: string | null
  source_type?: string | null
  score?: number | null
  rank?: number | null
  chunk_id?: number | null
  document_id?: number | null
}

export interface ChatMessage {
  id: number
  role: 'user' | 'assistant' | 'system'
  content: string
  skill?: string | null
  grounded?: boolean | null
  provider?: string | null
  model?: string | null
  runtime?: string | null
  latency_ms?: number | null
  prompt_tokens?: number | null
  output_tokens?: number | null
  citations: Citation[]
  created_at?: string
  metadata?: Record<string, unknown>
}

export interface Session {
  id: string
  title: string
  provider?: string | null
  model?: string | null
  created_at: string
  updated_at: string
  message_count: number
}

export interface Artifact {
  id: string
  session_id: string
  message_id?: number | null
  kind: 'markdown' | 'html' | 'essay'
  title: string
  content: string
  version: number
  word_count?: number | null
  sanitized: boolean
  scrub_notes: string[]
  created_at: string
}

export interface AppConfig {
  active_provider: string
  active_model: string
  is_local: boolean
  agent_runtime: 'local' | 'claude_sdk'
  fallback_to_local: boolean
  embedding: { provider: string; model: string; dimension: number }
  providers: { name: string; configured: boolean; chat_model?: string; is_local: boolean }[]
  retrieval: { top_k: number; min_score: number; strategy: string }
  essay: { target_words: number; min_words: number; max_words: number }
  warnings: string[]
}

export interface Readiness {
  status: 'ready' | 'degraded' | 'not_ready'
  components: Record<string, { status: string; error?: string; hint?: string; [k: string]: unknown }>
  warnings: string[]
}

export class ApiError extends Error {
  code: string
  hint?: string
  requestId?: string
  constructor(code: string, message: string, hint?: string, requestId?: string) {
    super(message)
    this.code = code
    this.hint = hint
    this.requestId = requestId
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${BASE}${path}`, {
      ...init,
      headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    })
  } catch {
    throw new ApiError(
      'network_error',
      'Could not reach the API.',
      'Is the backend running on port 8000?',
    )
  }

  if (response.status === 204) return undefined as T

  const text = await response.text()
  let body: unknown
  try {
    body = text ? JSON.parse(text) : {}
  } catch {
    body = {}
  }

  if (!response.ok) {
    const err = (body as { error?: { code: string; message: string; hint?: string; request_id?: string } }).error
    throw new ApiError(
      err?.code ?? `http_${response.status}`,
      err?.message ?? `Request failed with status ${response.status}.`,
      err?.hint,
      err?.request_id,
    )
  }
  return body as T
}

export const api = {
  config: () => request<AppConfig>('/api/config'),
  readiness: () => request<Readiness>('/health/ready'),
  listSessions: () => request<Session[]>('/api/sessions'),
  createSession: (title = 'New chat') =>
    request<Session>('/api/sessions', { method: 'POST', body: JSON.stringify({ title }) }),
  deleteSession: (id: string) => request<void>(`/api/sessions/${id}`, { method: 'DELETE' }),
  messages: (id: string) => request<ChatMessage[]>(`/api/sessions/${id}/messages`),
  artifacts: (id: string) => request<Artifact[]>(`/api/sessions/${id}/artifacts`),
}

/** Events the chat stream can emit. */
export type StreamEvent =
  | { type: 'accepted'; data: { session_id: string; user_message_id: number; request_id: string } }
  | {
      type: 'stage'
      data: { stage: string; elapsed_s?: number; runtime?: string; detail?: string | null }
    }
  | { type: 'message'; data: ChatMessage & { retrieval?: Record<string, unknown> } }
  | { type: 'artifact'; data: Artifact }
  | { type: 'done'; data: { session_id: string } }
  | { type: 'error'; data: { code: string; message: string; hint?: string; request_id?: string } }

/**
 * POST a turn and yield parsed SSE events.
 *
 * Comment frames (`: ping`) are the server's heartbeat and are skipped. An
 * abort signal cancels the underlying request so navigating away does not leave
 * a local model generating into a dead socket.
 */
export async function* streamMessage(
  sessionId: string,
  content: string,
  options: { intent?: 'qa' | 'essay' | 'artifact' | 'meta'; signal?: AbortSignal } = {},
): AsyncGenerator<StreamEvent> {
  const response = await fetch(`${BASE}/api/sessions/${sessionId}/messages`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify({ content, intent: options.intent ?? null }),
    signal: options.signal,
  })

  if (!response.ok || !response.body) {
    const text = await response.text().catch(() => '')
    let code = `http_${response.status}`
    let message = 'The assistant could not start this turn.'
    try {
      const parsed = JSON.parse(text) as { error?: { code: string; message: string } }
      if (parsed.error) {
        code = parsed.error.code
        message = parsed.error.message
      }
    } catch {
      /* keep defaults */
    }
    yield { type: 'error', data: { code, message } }
    return
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break

    // Append the decoded chunk *verbatim*. It is tempting to normalise line
    // endings here, but doing it per chunk corrupts the stream: when a CRLF pair
    // straddles two network reads, the first chunk's trailing "\r" becomes "\n"
    // and the next chunk's leading "\n" stays "\n", producing a "\n\n" frame
    // boundary in the middle of a frame. The JSON is then split in half and the
    // event is lost. An 11 KB essay payload spans many reads, so this happened
    // reliably — the answer reached the database and never reached the screen.
    //
    // Instead: buffer raw, split on whichever terminator the server actually
    // used, and normalise per line inside parseFrame.
    buffer += decoder.decode(value, { stream: true })

    let frame = takeFrame()
    while (frame !== null) {
      const parsed = parseFrame(frame)
      if (parsed) yield parsed
      frame = takeFrame()
    }
  }

  // A trailing frame with no blank line after it (server closed immediately)
  // would otherwise be dropped.
  if (buffer.trim()) {
    const tail = parseFrame(buffer)
    if (tail) yield tail
  }

  /**
   * Pull one complete frame off the buffer, or return null if none is complete.
   *
   * The SSE spec permits CRLF, LF or a bare CR, so a frame ends at whichever
   * blank-line sequence appears first rather than assuming one encoding.
   */
  function takeFrame(): string | null {
    let index = -1
    let width = 0
    for (const terminator of ['\r\n\r\n', '\n\n', '\r\r']) {
      const found = buffer.indexOf(terminator)
      if (found !== -1 && (index === -1 || found < index)) {
        index = found
        width = terminator.length
      }
    }
    if (index === -1) return null
    const frame = buffer.slice(0, index)
    buffer = buffer.slice(index + width)
    return frame
  }
}

function parseFrame(frame: string): StreamEvent | null {
  let event = 'message'
  const dataLines: string[] = []

  // Split on any single line terminator, then strip a stray CR.
  for (const raw of frame.split(/\r\n|\n|\r/)) {
    const line = raw.replace(/\r$/, '')
    if (!line || line.startsWith(':')) continue // heartbeat / comment
    if (line.startsWith('event:')) event = line.slice(6).trim()
    else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim())
  }

  if (!dataLines.length) return null
  try {
    return { type: event, data: JSON.parse(dataLines.join('\n')) } as StreamEvent
  } catch (err) {
    // Never swallow this. A dropped frame used to mean a blank screen with no
    // clue why; a loud warning turns it into a five-second diagnosis.
    console.error('[sse] could not parse frame', {
      event,
      bytes: frame.length,
      preview: frame.slice(0, 200),
      error: err,
    })
    return null
  }
}
