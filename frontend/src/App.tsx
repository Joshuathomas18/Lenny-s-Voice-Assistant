import { useCallback, useEffect, useRef, useState } from 'react'
import {
  api,
  streamMessage,
  type AppConfig,
  type Artifact,
  type ChatMessage,
  type Readiness,
  type Session,
} from './lib/api'
import { ArtifactViewer } from './components/ArtifactViewer'
import { Chat, type PendingState } from './components/Chat'
import { Composer } from './components/Composer'
import { Sidebar } from './components/Sidebar'
import { StatusBar } from './components/StatusBar'

type StreamError = { code: string; message: string; hint?: string; request_id?: string }

export default function App() {
  const [config, setConfig] = useState<AppConfig | null>(null)
  const [readiness, setReadiness] = useState<Readiness | null>(null)
  const [sessions, setSessions] = useState<Session[]>([])
  const [activeId, setActiveId] = useState<string | null>(null)
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [artifacts, setArtifacts] = useState<Artifact[]>([])
  const [openArtifact, setOpenArtifact] = useState<Artifact | null>(null)
  const [pending, setPending] = useState<PendingState | null>(null)
  const [error, setError] = useState<StreamError | null>(null)
  const [sidebarOpen, setSidebarOpen] = useState(false)

  const lastSent = useRef<string>('')
  const abortRef = useRef<AbortController | null>(null)
  // True for the duration of a streamed turn, so the history effect cannot
  // clobber messages that have arrived but are not yet persisted-and-reloaded.
  const streamingRef = useRef(false)

  // ── Bootstrap ─────────────────────────────────────────────────────────────
  useEffect(() => {
    void (async () => {
      const [cfg, ready, list] = await Promise.allSettled([
        api.config(),
        api.readiness(),
        api.listSessions(),
      ])
      if (cfg.status === 'fulfilled') setConfig(cfg.value)
      if (ready.status === 'fulfilled') setReadiness(ready.value)
      if (list.status === 'fulfilled') {
        setSessions(list.value)
        if (list.value.length > 0) setActiveId(list.value[0].id)
      }
      if (cfg.status === 'rejected') {
        setError({
          code: 'network_error',
          message: 'Could not reach the API.',
          hint: 'Start the backend on port 8000, then reload.',
        })
      }
    })()
  }, [])

  // Load a session's history whenever the selection changes.
  //
  // Skipped while a turn is streaming. `send()` calls `setActiveId` when it has to
  // create a session on the fly, which fires this effect and would overwrite the
  // streamed messages with whatever the database held a moment ago — the answer
  // would vanish until the next manual refresh.
  useEffect(() => {
    if (!activeId) {
      setMessages([])
      setArtifacts([])
      setOpenArtifact(null)
      return
    }
    if (streamingRef.current) return

    let cancelled = false
    void (async () => {
      try {
        const [msgs, arts] = await Promise.all([api.messages(activeId), api.artifacts(activeId)])
        // A slow response for a session the user already navigated away from must
        // not land in the new session's view.
        if (cancelled || streamingRef.current) return
        setMessages(msgs)
        setArtifacts(arts)
        setOpenArtifact(arts.length > 0 ? arts[0] : null)
        setError(null)
      } catch {
        if (!cancelled) setMessages([])
      }
    })()
    return () => {
      cancelled = true
    }
  }, [activeId])

  const refreshSessions = useCallback(async () => {
    try {
      setSessions(await api.listSessions())
    } catch {
      /* non-fatal: the list is a convenience, not the conversation */
    }
  }, [])

  const newChat = useCallback(async () => {
    try {
      const session = await api.createSession()
      setSessions((prev) => [session, ...prev])
      setActiveId(session.id)
      setSidebarOpen(false)
    } catch (err) {
      setError({
        code: 'session_create_failed',
        message: err instanceof Error ? err.message : 'Could not start a new chat.',
      })
    }
  }, [])

  const removeSession = useCallback(
    async (id: string) => {
      await api.deleteSession(id).catch(() => undefined)
      setSessions((prev) => prev.filter((s) => s.id !== id))
      if (activeId === id) setActiveId(null)
    },
    [activeId],
  )

  // ── Send a turn ───────────────────────────────────────────────────────────
  const send = useCallback(
    async (text: string, intent?: 'qa' | 'essay' | 'artifact') => {
      let sessionId = activeId
      if (!sessionId) {
        try {
          const session = await api.createSession()
          setSessions((prev) => [session, ...prev])
          setActiveId(session.id)
          sessionId = session.id
        } catch {
          setError({ code: 'session_create_failed', message: 'Could not start a chat.' })
          return
        }
      }

      lastSent.current = text
      setError(null)
      streamingRef.current = true
      setPending({ stage: 'thinking', elapsed: 0, detail: null })

      // Optimistic user turn; the server assigns the real id in `accepted`.
      const optimisticId = -Date.now()
      setMessages((prev) => [
        ...prev,
        { id: optimisticId, role: 'user', content: text, citations: [] },
      ])

      const controller = new AbortController()
      abortRef.current = controller

      try {
        for await (const event of streamMessage(sessionId, text, {
          intent,
          signal: controller.signal,
        })) {
          if (event.type === 'accepted') {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === optimisticId ? { ...m, id: event.data.user_message_id } : m,
              ),
            )
          } else if (event.type === 'stage') {
            setPending((prev) => ({
              stage: event.data.stage,
              // The heartbeat carries elapsed time but no stage detail; keep the
              // last detail so the label does not flicker between ticks.
              elapsed: event.data.elapsed_s ?? prev?.elapsed ?? 0,
              detail: event.data.detail ?? (event.data.stage === prev?.stage ? prev?.detail : null) ?? null,
            }))
          } else if (event.type === 'message') {
            setMessages((prev) => [...prev, { ...event.data, citations: event.data.citations ?? [] }])
          } else if (event.type === 'artifact') {
            setArtifacts((prev) => [event.data, ...prev])
            setOpenArtifact(event.data)
          } else if (event.type === 'error') {
            setError(event.data)
          }
        }
      } catch (err) {
        if (!controller.signal.aborted) {
          setError({
            code: 'stream_failed',
            message: err instanceof Error ? err.message : 'The connection dropped mid-answer.',
            hint: 'Check the backend is still running, then try again.',
          })
        }
      } finally {
        streamingRef.current = false
        setPending(null)
        abortRef.current = null
        void refreshSessions()
      }
    },
    [activeId, refreshSessions],
  )

  const stop = useCallback(() => {
    abortRef.current?.abort()
    setPending(null)
  }, [])

  const retry = useCallback(() => {
    if (lastSent.current) void send(lastSent.current)
  }, [send])

  return (
    <div className="flex h-dvh flex-col bg-zinc-50 text-zinc-900 antialiased">
      <StatusBar
        config={config}
        readiness={readiness}
        onToggleSidebar={() => setSidebarOpen((v) => !v)}
      />

      <div className="flex min-h-0 flex-1">
        <Sidebar
          sessions={sessions}
          activeId={activeId}
          open={sidebarOpen}
          onSelect={(id) => {
            setActiveId(id)
            setSidebarOpen(false)
          }}
          onNew={newChat}
          onDelete={removeSession}
          onClose={() => setSidebarOpen(false)}
        />

        <main className="flex min-w-0 flex-1 flex-col">
          <div className="min-h-0 flex-1 overflow-y-auto">
            <Chat
              messages={messages}
              pending={pending}
              error={error}
              artifacts={artifacts}
              onOpenArtifact={setOpenArtifact}
              onRetry={retry}
            />
          </div>
          <Composer disabled={!!pending} onSend={send} onStop={stop} busy={!!pending} />
        </main>

        <ArtifactViewer artifact={openArtifact} onClose={() => setOpenArtifact(null)} />
      </div>
    </div>
  )
}
