import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { useAppStore } from '../../store/useAppStore'

const EXAMPLES = [
  'Chain-of-thought reasoning in LLMs',
  'Efficient attention for long context',
  'Robustness of vision transformers',
]

export function ChatPanel() {
  const { messages, streaming, error, dismissError, sendMessage, graph } = useAppStore()
  const [draft, setDraft] = useState('')
  const scrollRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' })
  }, [messages, streaming.partialReply, streaming.label])

  const submit = async (event?: FormEvent) => {
    event?.preventDefault()
    const content = draft.trim()
    if (!content || streaming.active) return
    setDraft('')
    await sendMessage(content)
  }

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      void submit()
    }
  }

  const isLanding = messages.length === 0 && !streaming.active

  return (
    <section className="chat-panel">
      <div className="messages" ref={scrollRef}>
        {isLanding ? (
          <div className="landing">
            <h1>What are you researching?</h1>
            <p>
              Describe a topic, question, or paste an abstract. I'll search the
              literature and build a reading graph.
            </p>
            <div className="examples">
              {EXAMPLES.map((example) => (
                <button key={example} onClick={() => void sendMessage(example)}>
                  {example}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <>
            {messages.map((message) => (
              <div key={message.id} className={`message ${message.role}`}>
                {message.role === 'assistant' && message.stages.length > 0 && (
                  <StageList stages={message.stages} collapsed />
                )}
                <div className="bubble">{message.content}</div>
                {message.graph_version && (
                  <div style={{ fontSize: 11, color: 'var(--text-subtle)' }}>
                    Graph v{message.graph_version}
                  </div>
                )}
              </div>
            ))}

            {streaming.active && (
              <div className="message assistant">
                {streaming.stages.length > 0 && <StageList stages={streaming.stages} />}
                {streaming.partialReply && (
                  <div className="bubble">{streaming.partialReply}</div>
                )}
              </div>
            )}
          </>
        )}
      </div>

      {error && (
        <div className="error-banner">
          <span>{error}</span>
          <button className="ghost" style={{ padding: 0 }} onClick={dismissError}>
            ×
          </button>
        </div>
      )}

      <div className="composer">
        {streaming.active && (
          <div className="status-line">
            <span className="spinner" />
            <span>
              {streaming.label || 'Working…'}
              {streaming.total ? ` (${streaming.done ?? 0}/${streaming.total})` : ''}
            </span>
          </div>
        )}
        <form onSubmit={submit}>
          <textarea
            rows={2}
            value={draft}
            placeholder={
              graph ? 'Ask a follow-up, or refine the graph…' : 'Describe a research topic…'
            }
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={onKeyDown}
            disabled={streaming.active}
          />
          <button className="primary" type="submit" disabled={streaming.active || !draft.trim()}>
            Send
          </button>
        </form>
      </div>
    </section>
  )
}

function StageList({ stages, collapsed = false }: { stages: string[]; collapsed?: boolean }) {
  const [open, setOpen] = useState(!collapsed)
  if (!open) {
    return (
      <button
        className="ghost"
        style={{ alignSelf: 'flex-start', fontSize: 11.5, padding: '2px 6px' }}
        onClick={() => setOpen(true)}
      >
        Show {stages.length} steps
      </button>
    )
  }
  return (
    <div className="stages">
      {stages.map((stage, index) => (
        <div className="stage" key={`${stage}-${index}`}>
          <span className="tick">✓</span>
          <span>{stage}</span>
        </div>
      ))}
      {collapsed && (
        <button
          className="ghost"
          style={{ alignSelf: 'flex-start', fontSize: 11, padding: 0, marginTop: 2 }}
          onClick={() => setOpen(false)}
        >
          Hide
        </button>
      )}
    </div>
  )
}
