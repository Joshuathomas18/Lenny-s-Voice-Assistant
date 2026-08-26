import type { Session } from '../lib/api'

interface Props {
  sessions: Session[]
  activeId: string | null
  open: boolean
  onSelect: (id: string) => void
  onNew: () => void
  onDelete: (id: string) => void
  onClose: () => void
}

/**
 * Session list. Off-canvas below `lg`, persistent above it — the artifact viewer
 * needs the horizontal room on a laptop, so the sidebar yields first.
 */
export function Sidebar({ sessions, activeId, open, onSelect, onNew, onDelete, onClose }: Props) {
  return (
    <>
      {open && (
        <div
          className="fixed inset-0 z-30 bg-zinc-900/20 lg:hidden"
          onClick={onClose}
          aria-hidden="true"
        />
      )}

      <nav
        aria-label="Conversations"
        className={`fixed inset-y-0 left-0 z-40 flex w-72 flex-col border-r border-zinc-200 bg-white
                    transition-transform lg:static lg:z-auto lg:w-64 lg:translate-x-0 ${
                      open ? 'translate-x-0' : '-translate-x-full'
                    }`}
      >
        <div className="p-3">
          <button
            onClick={onNew}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-zinc-900 px-3 py-2.5
                       text-sm font-semibold text-white transition hover:bg-zinc-800
                       focus:outline-none focus-visible:ring-2 focus-visible:ring-zinc-900"
          >
            <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" d="M12 4.5v15m7.5-7.5h-15" />
            </svg>
            New chat
          </button>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-3">
          {sessions.length === 0 ? (
            <p className="px-3 py-4 text-xs leading-relaxed text-zinc-500">
              No conversations yet. Start one and it will be saved here.
            </p>
          ) : (
            <ul className="space-y-0.5">
              {sessions.map((session) => {
                const active = session.id === activeId
                return (
                  <li key={session.id} className="group relative">
                    <button
                      onClick={() => onSelect(session.id)}
                      aria-current={active ? 'true' : undefined}
                      className={`w-full rounded-lg py-2 pl-3 pr-8 text-left text-sm transition ${
                        active
                          ? 'bg-zinc-100 font-medium text-zinc-900'
                          : 'text-zinc-700 hover:bg-zinc-50'
                      }`}
                    >
                      <span className="block truncate">{session.title}</span>
                      <span className="block text-[11px] text-zinc-400">
                        {session.message_count} message{session.message_count === 1 ? '' : 's'}
                      </span>
                    </button>
                    <button
                      onClick={() => onDelete(session.id)}
                      aria-label={`Delete ${session.title}`}
                      className="absolute right-1.5 top-2 rounded p-1 text-zinc-400 opacity-0 transition
                                 hover:bg-zinc-200 hover:text-zinc-700 focus:opacity-100 group-hover:opacity-100"
                    >
                      <svg className="h-3.5 w-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
                        <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
                      </svg>
                    </button>
                  </li>
                )
              })}
            </ul>
          )}
        </div>
      </nav>
    </>
  )
}
