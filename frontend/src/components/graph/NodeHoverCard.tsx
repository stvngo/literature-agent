import { NODE_COLORS, NODE_LABELS } from '../../palette'
import type { PaperNode } from '../../types/graph'

interface Props {
  node: PaperNode
  x: number
  y: number
  isRoot: boolean
  container: { width: number; height: number }
}

export function NodeHoverCard({ node, x, y, isRoot, container }: Props) {
  const width = 330
  const left = Math.min(Math.max(12, x + 16), Math.max(12, container.width - width - 12))
  const top = Math.min(Math.max(12, y - 40), Math.max(12, container.height - 260))

  return (
    <div className="panel hover-card" style={{ left, top }}>
      {isRoot && <div className="root-callout">★ Start your reading here</div>}

      <h3>{node.title}</h3>

      <div className="meta">
        <span
          className="badge"
          style={{ background: NODE_COLORS[node.characterization] }}
        >
          {NODE_LABELS[node.characterization]}
        </span>
        {node.date && <span>{node.date}</span>}
        {!node.date && node.year && <span>{node.year}</span>}
        {node.venue && <span>{node.venue}</span>}
        {node.citation_count != null && (
          <span>{node.citation_count.toLocaleString()} citations</span>
        )}
      </div>

      {node.authors.length > 0 && (
        <div className="meta">{node.authors.join(', ')}</div>
      )}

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

      {node.relevance.explanation && (
        <div className="relevance">Relevance: {node.relevance.explanation}</div>
      )}

      <div className="hint">Click the node to open the full paper</div>
    </div>
  )
}
