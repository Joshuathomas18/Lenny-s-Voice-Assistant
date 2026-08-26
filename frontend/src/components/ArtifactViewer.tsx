/**
 * Artifact viewer — the client half of the two-layer artifact defence.
 *
 * ## What this permits, what it blocks, and why
 *
 * Generated HTML is untrusted. A prompt injection hidden in a transcript could
 * in principle steer the model into emitting hostile markup, so the viewer is
 * built as a containment boundary rather than a convenience.
 *
 * **Blocked, by construction:**
 * - Access to this page's DOM, cookies, `localStorage` and session — the iframe
 *   is sandboxed *without* `allow-same-origin`, so it runs in an opaque origin.
 *   Even if a script survived sanitisation, there is nothing here for it to read.
 * - All network egress — a `default-src 'none'` CSP is injected into the frame,
 *   so no fetch, no XHR, no beacon, no remote font or tracking pixel. Data
 *   cannot leave, which is the exfiltration half of the threat.
 * - Navigation and popups — no `allow-top-navigation`, no `allow-popups`, so the
 *   artifact cannot redirect the evaluator somewhere hostile.
 * - Form submission — no `allow-forms`, so a fake login cannot post credentials.
 *
 * **Permitted, deliberately:**
 * - Inline `<style>` and inline CSS, because visual artifacts are the point.
 * - `data:` images, so charts and icons render without a network request.
 * - `allow-scripts`, so interactive artifacts work. This is safe *only* because
 *   `allow-same-origin` is absent; the pair together would defeat the sandbox,
 *   and that combination is exactly what we avoid.
 *
 * The server already stripped scripts and event handlers (`app/agent/sanitize.py`)
 * before persisting. That reduces what arrives here; this frame is what contains
 * whatever slipped through. Sanitisation is a blocklist and blocklists leak, so
 * the origin boundary is the guarantee.
 *
 * Markdown takes a different path: `react-markdown` with `rehype-sanitize` and
 * no raw-HTML passthrough, so markdown cannot smuggle elements in at all.
 */

import { useMemo, useState } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import rehypeSanitize from 'rehype-sanitize'
import type { Artifact } from '../lib/api'

const SANDBOX = 'allow-scripts'

const CSP =
  "default-src 'none'; " +
  "style-src 'unsafe-inline'; " +
  'img-src data:; ' +
  "font-src 'none'; " +
  "script-src 'unsafe-inline'; " +
  "connect-src 'none'; " +
  "form-action 'none'; " +
  "base-uri 'none'"

function buildFrameDocument(html: string): string {
  return `<!doctype html>
<html><head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="${CSP}">
<meta name="referrer" content="no-referrer">
<style>
  :root { color-scheme: light; }
  body {
    margin: 0; padding: 24px;
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    line-height: 1.6; color: #18181b; background: #fff;
  }
  img { max-width: 100%; height: auto; }
  table { border-collapse: collapse; width: 100%; }
  th, td { border: 1px solid #e4e4e7; padding: 8px 12px; text-align: left; }
</style>
</head><body>${html}</body></html>`
}

interface Props {
  artifact: Artifact | null
  onClose: () => void
}

export function ArtifactViewer({ artifact, onClose }: Props) {
  const [tab, setTab] = useState<'preview' | 'source'>('preview')
  const isHtml = artifact?.kind === 'html'

  const frameDoc = useMemo(
    () => (artifact && isHtml ? buildFrameDocument(artifact.content) : ''),
    [artifact, isHtml],
  )

  if (!artifact) {
    return (
      <aside
        className="hidden lg:flex lg:w-[44%] xl:w-[46%] shrink-0 flex-col items-center justify-center
                   border-l border-zinc-200 bg-zinc-50/60 p-8 text-center"
        aria-label="Artifact viewer"
      >
        <div className="max-w-xs">
          <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-xl bg-white shadow-sm ring-1 ring-zinc-200">
            <svg className="h-6 w-6 text-zinc-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.6} aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.6a2 2 0 011.4.6L18.4 8a2 2 0 01.6 1.4V19a2 2 0 01-2 2z" />
            </svg>
          </div>
          <h2 className="text-sm font-semibold text-zinc-700">No artifact yet</h2>
          <p className="mt-2 text-sm leading-relaxed text-zinc-500">
            Ask for an essay, a one-pager or a landing page and it will render here,
            beside the conversation.
          </p>
        </div>
      </aside>
    )
  }

  return (
    <aside
      className="flex w-full lg:w-[44%] xl:w-[46%] shrink-0 flex-col border-l border-zinc-200 bg-white"
      aria-label={`Artifact: ${artifact.title}`}
    >
      <header className="flex items-start gap-3 border-b border-zinc-200 px-4 py-3">
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <h2 className="truncate text-sm font-semibold text-zinc-900" title={artifact.title}>
              {artifact.title}
            </h2>
            {artifact.version > 1 && (
              <span className="shrink-0 rounded bg-zinc-100 px-1.5 py-0.5 text-[11px] font-medium text-zinc-600">
                v{artifact.version}
              </span>
            )}
          </div>
          <p className="mt-0.5 text-[11px] uppercase tracking-wide text-zinc-500">
            {artifact.kind}
            {artifact.word_count ? ` · ${artifact.word_count} words` : ''}
          </p>
        </div>

        <div className="flex shrink-0 items-center gap-1">
          <div className="flex rounded-lg bg-zinc-100 p-0.5" role="tablist">
            {(['preview', 'source'] as const).map((value) => (
              <button
                key={value}
                role="tab"
                aria-selected={tab === value}
                onClick={() => setTab(value)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium capitalize transition ${
                  tab === value ? 'bg-white text-zinc-900 shadow-sm' : 'text-zinc-600 hover:text-zinc-900'
                }`}
              >
                {value}
              </button>
            ))}
          </div>
          <button
            onClick={() => navigator.clipboard?.writeText(artifact.content)}
            className="rounded-md p-1.5 text-zinc-500 hover:bg-zinc-100 hover:text-zinc-900"
            title="Copy source"
            aria-label="Copy artifact source"
          >
            <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.7} aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" d="M8 5H6a2 2 0 00-2 2v12a2 2 0 002 2h8a2 2 0 002-2v-2M8 5a2 2 0 002 2h4a2 2 0 002-2M8 5a2 2 0 012-2h4a2 2 0 012 2m0 0h2a2 2 0 012 2v3" />
            </svg>
          </button>
          <button
            onClick={onClose}
            className="rounded-md p-1.5 text-zinc-500 hover:bg-zinc-100 hover:text-zinc-900 lg:hidden"
            aria-label="Close artifact viewer"
          >
            <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
            </svg>
          </button>
        </div>
      </header>

      {artifact.sanitized && artifact.scrub_notes.length > 0 && (
        <div className="border-b border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-900">
          <span className="font-semibold">Sanitised before rendering.</span> Removed:{' '}
          {artifact.scrub_notes.join(', ')}. This artifact runs in a sandboxed frame with no
          network access and no access to this page.
        </div>
      )}

      <div className="min-h-0 flex-1 overflow-auto">
        {tab === 'source' ? (
          <pre className="m-0 p-4 text-xs leading-relaxed text-zinc-800">
            <code>{artifact.content}</code>
          </pre>
        ) : isHtml ? (
          <iframe
            title={`Rendered artifact: ${artifact.title}`}
            sandbox={SANDBOX}
            srcDoc={frameDoc}
            referrerPolicy="no-referrer"
            className="h-full w-full border-0 bg-white"
          />
        ) : (
          <div className="prose-artifact px-5 py-4">
            <Markdown remarkPlugins={[remarkGfm]} rehypePlugins={[rehypeSanitize]}>
              {artifact.content}
            </Markdown>
          </div>
        )}
      </div>

      <footer className="border-t border-zinc-200 bg-zinc-50 px-4 py-2 text-[11px] text-zinc-500">
        {isHtml ? (
          <>Sandboxed frame · opaque origin · scripts allowed, network blocked</>
        ) : (
          <>Markdown sanitised · raw HTML disabled</>
        )}
      </footer>
    </aside>
  )
}
