import { useEffect, useRef, useState } from 'react'

interface Props {
  disabled: boolean
  busy: boolean
  onSend: (text: string, intent?: 'qa' | 'essay' | 'artifact') => void
  onStop: () => void
}

/**
 * Message composer.
 *
 * The essay and artifact buttons pass an explicit intent, which bypasses the
 * router. A user pressing "Essay" has already told us what they want; letting a
 * classifier overrule that would be a worse product than trusting the click.
 */
export function Composer({ disabled, busy, onSend, onStop }: Props) {
  const [text, setText] = useState('')
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  // Suggestion chips in the empty state prefill the box.
  useEffect(() => {
    const handler = (event: Event) => {
      const detail = (event as CustomEvent<string>).detail
      setText(detail)
      textareaRef.current?.focus()
    }
    document.addEventListener('lga:prefill', handler)
    return () => document.removeEventListener('lga:prefill', handler)
  }, [])

  useEffect(() => {
    const el = textareaRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`
  }, [text])

  const submit = (intent?: 'qa' | 'essay' | 'artifact') => {
    const value = text.trim()
    if (!value || disabled) return
    onSend(value, intent)
    setText('')
  }

  return (
    <div className="border-t border-zinc-200 bg-white/80 backdrop-blur">
      <div className="mx-auto w-full max-w-3xl px-4 py-3 sm:px-6">
        <div className="rounded-2xl border border-zinc-300 bg-white shadow-sm focus-within:border-zinc-400 focus-within:ring-2 focus-within:ring-zinc-900/5">
          <label htmlFor="composer" className="sr-only">
            Ask a question about product or growth
          </label>
          <textarea
            id="composer"
            ref={textareaRef}
            rows={1}
            value={text}
            disabled={disabled}
            placeholder="Ask about product, growth, design, AI…"
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                submit()
              }
            }}
            className="block max-h-52 w-full resize-none border-0 bg-transparent px-4 pt-3 text-sm
                       leading-relaxed text-zinc-900 placeholder:text-zinc-400 focus:outline-none
                       disabled:opacity-60"
          />

          <div className="flex items-center gap-2 px-3 pb-2.5 pt-1">
            <button
              type="button"
              onClick={() => submit('essay')}
              disabled={disabled || !text.trim()}
              title="Write a ~1250 word Ship 30 for 30 essay"
              className="rounded-lg border border-zinc-200 px-2.5 py-1 text-xs font-medium text-zinc-600
                         transition hover:bg-zinc-50 hover:text-zinc-900 disabled:opacity-40"
            >
              Essay
            </button>
            <button
              type="button"
              onClick={() => submit('artifact')}
              disabled={disabled || !text.trim()}
              title="Build a Markdown or HTML artifact"
              className="rounded-lg border border-zinc-200 px-2.5 py-1 text-xs font-medium text-zinc-600
                         transition hover:bg-zinc-50 hover:text-zinc-900 disabled:opacity-40"
            >
              Artifact
            </button>

            <span className="ml-auto hidden text-[11px] text-zinc-400 sm:inline">
              Enter to send · Shift+Enter for a new line
            </span>

            {busy ? (
              <button
                type="button"
                onClick={onStop}
                className="rounded-lg bg-zinc-200 px-3 py-1.5 text-xs font-semibold text-zinc-700 hover:bg-zinc-300"
              >
                Stop
              </button>
            ) : (
              <button
                type="button"
                onClick={() => submit()}
                disabled={!text.trim()}
                aria-label="Send message"
                className="rounded-lg bg-zinc-900 px-3 py-1.5 text-xs font-semibold text-white
                           transition hover:bg-zinc-800 disabled:opacity-40"
              >
                Send
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
