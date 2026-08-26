/**
 * Chat transcript and composer.
 *
 * Interaction states are explicit rather than implied, because the slow part of
 * this product is local inference and silence reads as breakage:
 *  - `thinking`   retrieval is running
 *  - `generating` the model is writing, with an elapsed counter so a 60s wait
 *                 looks like progress rather than a hang
 *  - grounded     answer carries citations
 *  - abstained    the corpus did not cover it — shown as information, not failure
 *  - error        actionable message plus the request id for log correlation
 */

import { useEffect, useRef } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import rehypeSanitize from 'rehype-sanitize'
import type { Artifact, ChatMessage, Citation } from '../lib/api'

export interface PendingState {
  stage: string
  elapsed: number
  detail?: string | null
}

/**
 * Phase labels, mirroring `app/agent/progress.py`.
 *
 * An essay takes 60–120s locally. A single frozen "thinking…" for two minutes is
 * indistinguishable from a hang — users concluded the app was broken, which is
 * why these exist. An unknown key falls back to a generic label rather than
 * showing a raw identifier.
 */
const STAGE_LABELS: Record<string, string> = {
  routing: 'Understanding the request',
  retrieving: 'Searching the transcripts',
  reading: 'Reading the sources',
  generating: 'Writing the answer',
  outlining: 'Planning the essay',
  drafting: 'Drafting the essay',
  checking: 'Checking length and structure',
  revising: 'Revising for length',
  building: 'Building the artifact',
  sanitising: 'Checking the artifact is safe',
  saving: 'Saving',
  thinking: 'Thinking',
}

interface Props {
  messages: ChatMessage[]
  pending: PendingState | null
  error: { code: string; message: string; hint?: string; request_id?: string } | null
  artifacts: Artifact[]
  onOpenArtifact: (artifact: Artifact) => void
  onRetry: () => void
}

const SUGGESTIONS = [
  'How do you know when you have product-market fit?',
  'What does Adam Mosseri think about AI and authenticity?',
  'Write a Ship 30 essay on growth loops',
  'Make a one-page HTML brief on pricing strategy',
]

export function Chat({ messages, pending, error, artifacts, onOpenArtifact, onRetry }: Props) {
  const endRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages.length, pending?.elapsed, error])

  const artifactFor = (messageId: number) => artifacts.find((a) => a.message_id === messageId)

  return (
    <div className="mx-auto w-full max-w-3xl px-4 py-6 sm:px-6">
      {messages.length === 0 && !pending && (
        <div className="py-10 text-center">
          <h2 className="text-xl font-semibold tracking-tight text-zinc-900">
            Ask anything from Lenny&apos;s Podcast
          </h2>
          <p className="mx-auto mt-2 max-w-md text-sm leading-relaxed text-zinc-600">
            Answers come only from the transcripts, with citations. If the library
            doesn&apos;t cover your question, I&apos;ll say so instead of guessing.
          </p>
          <div className="mx-auto mt-6 grid max-w-lg gap-2 sm:grid-cols-2">
            {SUGGESTIONS.map((text) => (
              <button
                key={text}
                onClick={() => document.dispatchEvent(new CustomEvent('lga:prefill', { detail: text }))}
                className="rounded-xl border border-zinc-200 bg-white px-3.5 py-2.5 text-left text-sm
                           text-zinc-700 transition hover:border-zinc-300 hover:bg-zinc-50
                           focus:outline-none focus-visible:ring-2 focus-visible:ring-zinc-900"
              >
                {text}
              </button>
            ))}
          </div>
        </div>
      )}

      <div className="space-y-6" role="log" aria-live="polite" aria-label="Conversation">
        {messages.map((message) =>
          message.role === 'user' ? (
            <UserTurn key={message.id} message={message} />
          ) : (
            <AssistantTurn
              key={message.id}
              message={message}
              artifact={artifactFor(message.id)}
              onOpenArtifact={onOpenArtifact}
            />
          ),
        )}

        {pending && <PendingTurn state={pending} />}

        {error && (
          <div className="rounded-xl border border-red-200 bg-red-50 p-4" role="alert">
            <p className="text-sm font-semibold text-red-900">{error.message}</p>
            {error.hint && <p className="mt-1 text-sm text-red-800">{error.hint}</p>}
            <div className="mt-3 flex items-center gap-3">
              <button
                onClick={onRetry}
                className="rounded-lg bg-red-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-red-700"
              >
                Try again
              </button>
              <code className="text-[11px] text-red-700">
                {error.code}
                {error.request_id ? ` · ${error.request_id}` : ''}
              </code>
            </div>
          </div>
        )}
      </div>
      <div ref={endRef} />
    </div>
  )
}

function UserTurn({ message }: { message: ChatMessage }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[85%] rounded-2xl rounded-br-md bg-zinc-900 px-4 py-2.5 text-sm leading-relaxed text-white">
        {message.content}
      </div>
    </div>
  )
}

function AssistantTurn({
  message,
  artifact,
  onOpenArtifact,
}: {
  message: ChatMessage
  artifact?: Artifact
  onOpenArtifact: (a: Artifact) => void
}) {
  const abstained = message.grounded === false && message.skill !== 'meta' && message.skill !== 'artifact_builder'

  return (
    <div className="space-y-3">
      <div
        className={`rounded-2xl rounded-bl-md px-4 py-3 text-sm leading-relaxed ${
          abstained
            ? 'border border-amber-200 bg-amber-50 text-amber-950'
            : 'border border-zinc-200 bg-white text-zinc-800'
        }`}
      >
        {abstained && (
          <p className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-amber-800">
            <svg className="h-3.5 w-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m9-.75a9 9 0 11-18 0 9 9 0 0118 0zm-9 3.75h.008v.008H12v-.008z" />
            </svg>
            Not covered by the transcripts
          </p>
        )}
        <div className="prose-chat">
          <Markdown remarkPlugins={[remarkGfm]} rehypePlugins={[rehypeSanitize]}>
            {message.content}
          </Markdown>
        </div>
      </div>

      {message.citations.length > 0 && <Citations citations={message.citations} />}

      {artifact && (
        <button
          onClick={() => onOpenArtifact(artifact)}
          className="group flex w-full items-center gap-3 rounded-xl border border-zinc-200 bg-white px-4 py-3
                     text-left transition hover:border-zinc-300 hover:bg-zinc-50"
        >
          <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-zinc-900 text-white">
            <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.8} aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.6a2 2 0 011.4.6L18.4 8a2 2 0 01.6 1.4V19a2 2 0 01-2 2z" />
            </svg>
          </span>
          <span className="min-w-0 flex-1">
            <span className="block truncate text-sm font-medium text-zinc-900">{artifact.title}</span>
            <span className="block text-xs text-zinc-500">
              {artifact.kind}
              {artifact.word_count ? ` · ${artifact.word_count} words` : ''} · open in viewer
            </span>
          </span>
          <svg className="h-4 w-4 shrink-0 text-zinc-400 group-hover:text-zinc-600" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
            <path strokeLinecap="round" strokeLinejoin="round" d="M9 5l7 7-7 7" />
          </svg>
        </button>
      )}

      {(message.model || message.latency_ms) && (
        <p className="px-1 text-[11px] text-zinc-400">
          {message.skill && <span>{message.skill}</span>}
          {message.model && <span> · {message.model}</span>}
          {message.runtime && <span> · {message.runtime}</span>}
          {message.latency_ms ? <span> · {(message.latency_ms / 1000).toFixed(1)}s</span> : null}
          {message.output_tokens ? <span> · {message.output_tokens} tok</span> : null}
        </p>
      )}
    </div>
  )
}

/**
 * Source cards.
 *
 * Not every source has a URL. The upstream corpus only publishes `post_url` for
 * some episodes — 16 of 50 podcasts at time of writing — so roughly two thirds
 * carry episode, speaker and timestamp but no link.
 *
 * Those render as plain cards rather than anchors. Previously they were anchors
 * with `href="#"` and `target="_blank"`, which opened a blank copy of the app —
 * worse than not being clickable, because it looked broken. Fabricating a
 * plausible URL would be worse still: a citation that 404s undermines the one
 * thing this product is for.
 */
function Citations({ citations }: { citations: Citation[] }) {
  const body = (c: Citation) => (
    <>
      <span className="mt-px shrink-0 rounded bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-white">
        {c.marker}
      </span>
      <span className="min-w-0 flex-1">
        <span className="block truncate font-medium text-zinc-800">{c.title}</span>
        <span className="block text-zinc-500">
          {[c.speaker ?? c.guest, c.ts_start].filter(Boolean).join(' · ')}
        </span>
      </span>
    </>
  )

  return (
    <div className="space-y-1.5">
      <p className="px-1 text-[11px] font-semibold uppercase tracking-wide text-zinc-500">
        Sources
      </p>
      <ul className="space-y-1.5">
        {citations.map((c) => (
          <li key={`${c.marker}-${c.chunk_id}`}>
            {c.source_url ? (
              <a
                href={c.source_url}
                target="_blank"
                rel="noopener noreferrer nofollow"
                title="Open the original episode"
                className="flex items-start gap-2 rounded-lg border border-zinc-200 bg-white px-3 py-2
                           text-xs transition hover:border-zinc-300 hover:bg-zinc-50
                           focus:outline-none focus-visible:ring-2 focus-visible:ring-zinc-900"
              >
                {body(c)}
                <svg
                  className="mt-0.5 h-3 w-3 shrink-0 text-zinc-400"
                  fill="none"
                  viewBox="0 0 24 24"
                  stroke="currentColor"
                  strokeWidth={2}
                  aria-hidden="true"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    d="M13.5 6H5.25A2.25 2.25 0 003 8.25v10.5A2.25 2.25 0 005.25 21h10.5A2.25 2.25 0 0018 18.75V10.5m-10.5 6L21 3m0 0h-5.25M21 3v5.25"
                  />
                </svg>
              </a>
            ) : (
              <div
                title="This episode has no public link in the source dataset"
                className="flex items-start gap-2 rounded-lg border border-zinc-200 bg-zinc-50/60 px-3 py-2 text-xs"
              >
                {body(c)}
                <span className="mt-0.5 shrink-0 text-[10px] text-zinc-400">no link</span>
              </div>
            )}
          </li>
        ))}
      </ul>
    </div>
  )
}

// Phases that legitimately take a long time on local inference. Past a threshold
// we say so, rather than letting the user assume it has stalled.
const SLOW_STAGES = new Set(['drafting', 'revising', 'generating', 'building'])

function PendingTurn({ state }: { state: PendingState }) {
  const label = STAGE_LABELS[state.stage] ?? 'Working'
  const slow = SLOW_STAGES.has(state.stage) && state.elapsed > 25

  return (
    <div
      className="rounded-2xl rounded-bl-md border border-zinc-200 bg-white px-4 py-3"
      aria-live="polite"
      aria-busy="true"
    >
      <div className="flex items-center gap-3">
        <span className="flex gap-1" aria-hidden="true">
          {[0, 150, 300].map((delay) => (
            <span
              key={delay}
              className="h-1.5 w-1.5 animate-bounce rounded-full bg-zinc-400"
              style={{ animationDelay: `${delay}ms` }}
            />
          ))}
        </span>

        <span className="min-w-0">
          <span className="block text-sm text-zinc-700">
            {label}
            {'…'}
          </span>
          {(state.detail || slow) && (
            <span className="block text-[11px] text-zinc-500">
              {state.detail}
              {state.detail && slow ? ' · ' : ''}
              {slow ? 'local models take a moment' : ''}
            </span>
          )}
        </span>

        {state.elapsed > 0 && (
          <span className="ml-auto shrink-0 font-mono text-[11px] text-zinc-400">
            {state.elapsed.toFixed(0)}s
          </span>
        )}
      </div>
    </div>
  )
}
