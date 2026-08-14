import type { AttachmentMeta } from '../../types/chat'

const ICONS: Record<string, string> = { pdf: '▤', image: '▣', text: '≡' }

function summarise(attachment: AttachmentMeta): string {
  const parts: string[] = []
  if (attachment.pages) parts.push(`${attachment.pages}p`)
  parts.push(`${Math.max(1, Math.round(attachment.chars / 1000))}k chars`)
  // Surface when a PDF had to be read visually — it explains the upload delay.
  if (attachment.method === 'claude-pdf') parts.push('read visually')
  if (attachment.method === 'claude-vision') parts.push('described')
  if (attachment.truncated) parts.push('truncated')
  return parts.join(' · ')
}

interface Props {
  attachments: AttachmentMeta[]
  uploading?: string[]
  onRemove?: (id: string) => void
}

export function AttachmentChips({ attachments, uploading = [], onRemove }: Props) {
  if (!attachments.length && !uploading.length) return null

  return (
    <div className="chips attachments">
      {attachments.map((attachment) => (
        <span
          className={`chip attachment${attachment.warning ? ' warned' : ''}`}
          key={attachment.id}
          title={attachment.warning ?? `${attachment.filename} — ${summarise(attachment)}`}
        >
          <span className="kind">{ICONS[attachment.kind] ?? '≡'}</span>
          <span className="name">{attachment.filename}</span>
          <span className="detail">{summarise(attachment)}</span>
          {onRemove && (
            <button
              className="ghost"
              aria-label={`Remove ${attachment.filename}`}
              onClick={() => onRemove(attachment.id)}
            >
              ×
            </button>
          )}
        </span>
      ))}

      {uploading.map((name) => (
        <span className="chip attachment pending" key={`up-${name}`}>
          <span className="spinner" />
          <span className="name">{name}</span>
          <span className="detail">reading…</span>
        </span>
      ))}
    </div>
  )
}
