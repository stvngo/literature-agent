import { EDGE_LABELS, NODE_COLORS, NODE_LABELS } from '../../palette'
import { useAppStore } from '../../store/useAppStore'
import type { GraphEdge, PaperNode, PaperSource } from '../../types/graph'

const SOURCE_LABELS: Record<string, string> = {
  semantic_scholar: 'Semantic Scholar',
  arxiv: 'arXiv',
  web: 'web search',
  openalex: 'OpenAlex',
  citation: 'citation snowballing',
} satisfies Record<PaperSource, string>

interface Props {
  node: PaperNode | null
  isRoot: boolean
  rootReason: string
  neighbours: GraphEdge[]
  allNodes: PaperNode[]
  onClose: () => void
}

export function PaperPanel({ node, isRoot, rootReason, neighbours, allNodes, onClose }: Props) {
  if (!node) return null

  const titleOf = (id: string) => allNodes.find((n) => n.id === id)?.title ?? id

  return (
    <div className="paper-panel">
      <button className="close ghost" onClick={onClose} aria-label="Close">
        ×
      </button>

      {isRoot && (
        <div className="root-callout">
          ★ Start here — {rootReason || 'the best entry point into this literature.'}
        </div>
      )}

      <h2>{node.title}</h2>

      <div className="meta">
        <span className="badge" style={{ background: NODE_COLORS[node.characterization] }}>
          {NODE_LABELS[node.characterization]}
        </span>
        {node.date && <span>{node.date}</span>}
        {!node.date && node.year && <span>{node.year}</span>}
        {node.venue && <span>{node.venue}</span>}
        {node.citation_count != null && (
          <span>{node.citation_count.toLocaleString()} citations</span>
        )}
        <span>via {SOURCE_LABELS[node.source] ?? node.source.replace('_', ' ')}</span>
      </div>

      {node.authors.length > 0 && <div className="meta">{node.authors.join(', ')}</div>}

      <p className="summary">{node.summary}</p>

      {node.keywords.length > 0 && (
        <div className="keywords">
          {node.keywords.map((keyword) => (
            <span className="keyword" key={keyword}>
              {keyword}
            </span>
          ))}
        </div>
      )}

      <div className="actions">
        <ScanAction node={node} />
        {node.url && (
          <a className="button" href={node.url} target="_blank" rel="noreferrer">
            Open paper ↗
          </a>
        )}
        {node.pdf_url && (
          <a className="button" href={node.pdf_url} target="_blank" rel="noreferrer">
            PDF ↗
          </a>
        )}
      </div>

      {node.relevance.explanation && (
        <p className="relevance">Why it's here: {node.relevance.explanation}</p>
      )}

      {node.abstract && (
        <details open>
          <summary style={{ cursor: 'pointer', marginTop: 16, fontSize: 12.5 }}>
            Abstract
          </summary>
          <p className="abstract">{node.abstract}</p>
        </details>
      )}

      {neighbours.length > 0 && (
        <>
          <h4 style={{ marginTop: 20, fontSize: 11, textTransform: 'uppercase', color: 'var(--text-subtle)' }}>
            Connections
          </h4>
          <ul style={{ paddingLeft: 16, margin: 0, fontSize: 12.5 }}>
            {neighbours.slice(0, 12).map((edge, index) => {
              const outgoing = edge.source === node.id
              const other = outgoing ? edge.target : edge.source
              return (
                <li key={`${edge.source}-${edge.target}-${index}`} style={{ marginBottom: 4 }}>
                  <span style={{ color: 'var(--text-muted)' }}>
                    {outgoing ? `${EDGE_LABELS[edge.type]} →` : `← ${EDGE_LABELS[edge.type]}`}{' '}
                  </span>
                  {titleOf(other)}
                </li>
              )
            })}
          </ul>
        </>
      )}
    </div>
  )
}

/**
 * The deep-scan control, as a small state machine:
 *
 *   no report        → "Deep scan"
 *   scanning         → progress label, disabled
 *   ready            → "Read report" (+ a quiet re-scan)
 *   error / no PDF   → the reason, and a retry
 *
 * A scan costs a real model call, so the button never silently re-runs one: a
 * cached report is opened, and re-scanning is a separate, explicit click.
 */
function ScanAction({ node }: { node: PaperNode }) {
  const reports = useAppStore((s) => s.reports)
  const scanning = useAppStore((s) => s.scanning)
  const scanPaper = useAppStore((s) => s.scanPaper)
  const openReport = useAppStore((s) => s.openReport)

  const report = reports[node.id]
  const active = scanning?.paperId === node.id

  if (active) {
    return (
      <button className="button" disabled>
        <span className="spinner" /> {scanning?.label ?? 'Scanning…'}
      </button>
    )
  }

  if (report?.status === 'ready') {
    return (
      <>
        <button className="button primary" onClick={() => openReport(node.id)}>
          Read report
        </button>
        <button
          className="ghost"
          title="Discard this report and scan the paper again"
          disabled={!!scanning}
          onClick={() => void scanPaper(node, true)}
        >
          Re-scan
        </button>
      </>
    )
  }

  return (
    <button
      className="button primary"
      disabled={!!scanning}
      title={
        node.pdf_url
          ? 'Read the PDF and write a condensed report with its figures'
          : 'No open-access PDF on file — the scan will try arXiv, then ask you to upload it'
      }
      onClick={() => void scanPaper(node)}
    >
      {report?.status === 'error' ? 'Try scan again' : 'Deep scan'}
    </button>
  )
}
