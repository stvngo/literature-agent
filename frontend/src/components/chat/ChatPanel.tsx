import {
  useEffect,
  useRef,
  useState,
  type ClipboardEvent,
  type DragEvent,
  type FormEvent,
  type KeyboardEvent,
} from 'react'
import { useAppStore } from '../../store/useAppStore'
import { AttachmentChips } from './AttachmentChips'

// Roughly where a paste stops being something you'd want to read back in a
// two-line textarea. Matches the behaviour of pasting into claude.ai.
const PASTE_TO_FILE_CHARS = 1500

const EXAMPLES = [
  'Chain-of-thought reasoning in LLMs',
  'Efficient attention for long context',
  'Robustness of vision transformers',
]

export function ChatPanel() {
  const {
    messages,
    streaming,
    error,
    dismissError,
    sendMessage,
    graph,
    attachments,
    uploading,
    attachFiles,
    attachPastedText,
    removeAttachment,
  } = useAppStore()
  const [draft, setDraft] = useState('')
  const [dragging, setDragging] = useState(false)
  const scrollRef = useRef<HTMLDivElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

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

  const onPaste = (event: ClipboardEvent<HTMLTextAreaElement>) => {
    const files = Array.from(event.clipboardData.files)
    if (files.length) {
      event.preventDefault()
      void attachFiles(files)
      return
    }
    const text = event.clipboardData.getData('text')
    if (text.length > PASTE_TO_FILE_CHARS) {
      // Long pastes become an attachment instead of burying the instruction.
      event.preventDefault()
      void attachPastedText(text)
    }
  }

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setDragging(false)
    const files = Array.from(event.dataTransfer.files)
    if (files.length) void attachFiles(files)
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
                {message.attachments?.length > 0 && (
                  <AttachmentChips attachments={message.attachments} />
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

      <div
        className={`composer${dragging ? ' dragging' : ''}`}
        onDragOver={(event) => {
          event.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        <AttachmentChips
          attachments={attachments}
          uploading={uploading}
          onRemove={(id) => void removeAttachment(id)}
        />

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
          <input
            ref={fileInputRef}
            type="file"
            multiple
            hidden
            accept=".pdf,.txt,.md,.csv,.json,.bib,.tex,.png,.jpg,.jpeg,.webp,.gif"
            onChange={(event) => {
              void attachFiles(Array.from(event.target.files ?? []))
              event.target.value = ''
            }}
          />
          <button
            type="button"
            title="Attach a paper, notes or a figure"
            aria-label="Attach files"
            onClick={() => fileInputRef.current?.click()}
            disabled={streaming.active}
          >
            +
          </button>
          <textarea
            rows={2}
            value={draft}
            placeholder={
              graph ? 'Ask a follow-up, or refine the graph…' : 'Describe a research topic…'
            }
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={onKeyDown}
            onPaste={onPaste}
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
