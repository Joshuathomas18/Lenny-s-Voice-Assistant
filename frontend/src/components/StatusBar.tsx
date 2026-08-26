import type { AppConfig, Readiness } from '../lib/api'

interface Props {
  config: AppConfig | null
  readiness: Readiness | null
  onToggleSidebar: () => void
}

/**
 * Header with the provider badge the brief asks for: which model is answering,
 * and whether it is running locally. Readiness problems surface here too, so a
 * missing model or an empty index is visible before the user hits it as a
 * mysterious failure mid-conversation.
 */
export function StatusBar({ config, readiness, onToggleSidebar }: Props) {
  const problems = readiness
    ? Object.entries(readiness.components).filter(
        ([, c]) => c.status !== 'up' && c.status !== 'ready',
      )
    : []

  return (
    <header className="z-20 border-b border-zinc-200 bg-white">
      <div className="flex items-center gap-3 px-3 py-2.5 sm:px-4">
        <button
          onClick={onToggleSidebar}
          className="rounded-lg p-1.5 text-zinc-600 hover:bg-zinc-100 lg:hidden"
          aria-label="Toggle conversations"
        >
          <svg className="h-5 w-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.8} aria-hidden="true">
            <path strokeLinecap="round" strokeLinejoin="round" d="M3.75 6.75h16.5M3.75 12h16.5M3.75 17.25h16.5" />
          </svg>
        </button>

        <div className="min-w-0">
          <h1 className="truncate text-sm font-semibold tracking-tight text-zinc-900">
            The Lenny Growth Assistant
          </h1>
          <p className="hidden text-[11px] text-zinc-500 sm:block">
            Grounded in Lenny&apos;s Podcast transcripts
          </p>
        </div>

        <div className="ml-auto flex items-center gap-2">
          {config && (
            <>
              <span
                title={`Agent runtime: ${config.agent_runtime}`}
                className="hidden rounded-lg border border-zinc-200 bg-zinc-50 px-2 py-1 font-mono text-[11px] text-zinc-600 sm:inline"
              >
                {config.agent_runtime}
              </span>
              <span
                title={
                  config.is_local
                    ? 'Inference is running on this machine via Ollama'
                    : `Inference is running on ${config.active_provider}`
                }
                className={`flex items-center gap-1.5 rounded-lg border px-2 py-1 text-[11px] font-medium ${
                  config.is_local
                    ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                    : 'border-sky-200 bg-sky-50 text-sky-800'
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    config.is_local ? 'bg-emerald-500' : 'bg-sky-500'
                  }`}
                  aria-hidden="true"
                />
                {config.is_local ? 'Local' : config.active_provider}
                <span className="font-mono text-zinc-500">{config.active_model}</span>
              </span>
            </>
          )}
        </div>
      </div>

      {problems.length > 0 && (
        <div className="border-t border-amber-200 bg-amber-50 px-4 py-2 text-xs text-amber-900" role="status">
          {problems.map(([name, component]) => (
            <div key={name}>
              <span className="font-semibold capitalize">{name.replace(/_/g, ' ')}</span>
              {': '}
              {String(component.hint ?? component.error ?? component.status)}
            </div>
          ))}
        </div>
      )}
    </header>
  )
}
