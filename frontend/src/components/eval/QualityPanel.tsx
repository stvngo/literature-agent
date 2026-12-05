import { useEffect, useState } from 'react'
import { evalApi } from '../../api/eval'
import { EDGE_COLORS, EDGE_LABELS } from '../../palette'
import { useAppStore } from '../../store/useAppStore'
import type { EdgeType } from '../../types/graph'
import type { EdgeProblem, GraphQuality } from '../../types/eval'
import { MetricRow } from './MetricRow'
import { useEvalUi } from './useEvalUi'

const SECTIONS: { title: string; ids: string[] }[] = [
  {
    title: 'Structure',
    ids: [
      'node_count',
      'edge_count',
      'citation_edge_share',
      'layout_consistency',
      'largest_component_share',
      'isolated_nodes',
    ],
  },
  { title: 'Evidence for inferred edges', ids: ['inferred_edge_support', 'reference_coverage'] },
  {
    title: 'Metadata',
    ids: ['abstract_coverage', 'citation_count_coverage', 'year_coverage', 'pdf_coverage', 'year_span'],
  },
  { title: 'Starting paper', ids: ['root_citation_percentile', 'root_depth'] },
]

type Loaded = { key: string; data?: GraphQuality; error?: string }

/** Toolbar button that opens the panel. */
export function QualityButton() {
  const open = useEvalUi((s) => s.qualityOpen)
  const setOpen = useEvalUi((s) => s.setQualityOpen)
  return (
    <button
      className={`panel quality-toggle ${open ? 'active' : ''}`}
      onClick={() => setOpen(!open)}
      title="How good is this graph? Metrics for the version you are viewing."
    >
      Quality
    </button>
  )
}

function Paper({ id, title }: { id: string; title: string }) {
  const selectNode = useAppStore((s) => s.selectNode)
  return (
    <button className="paper-link" title="Select this paper in the graph" onClick={() => selectNode(id)}>
      {title}
    </button>
  )
}

function EdgeItem({ edge, depths }: { edge: EdgeProblem; depths?: boolean }) {
  return (
    <li>
      <Paper id={edge.source} title={edge.source_title} />
      <span className="edge-arrow">
        {' '}
        → <em>{EDGE_LABELS[edge.type as EdgeType] ?? edge.type}</em>
        {depths && ` (depth ${edge.source_depth} → ${edge.target_depth})`} →{' '}
      </span>
      <Paper id={edge.target} title={edge.target_title} />
      {edge.note && <div className="edge-note">“{edge.note}”</div>}
    </li>
  )
}

export function QualityPanel() {
  const graph = useAppStore((s) => s.graph)
  const paperOpen = useAppStore((s) => Boolean(s.selectedNodeId))
  const setOpen = useEvalUi((s) => s.setQualityOpen)
  const definitions = useEvalUi((s) => s.definitions)
  const loadDefinitions = useEvalUi((s) => s.loadDefinitions)
  const [loaded, setLoaded] = useState<Loaded | null>(null)
  // A refresh applies to the version it was requested for, not to later ones.
  const [refresh, setRefresh] = useState({ key: '', n: 0 })

  const key = graph ? `${graph.chat_id}:${graph.version}` : ''

  useEffect(() => {
    void loadDefinitions()
  }, [loadDefinitions])

  useEffect(() => {
    if (!graph) return
    let cancelled = false
    const requestKey = `${graph.chat_id}:${graph.version}`
    evalApi
      .quality(graph.chat_id, graph.version, refresh.key === requestKey)
      .then((data) => !cancelled && setLoaded({ key: requestKey, data }))
      .catch((error: Error) => !cancelled && setLoaded({ key: requestKey, error: error.message }))
    return () => {
      cancelled = true
    }
    // Keyed on chat + version (not the graph object) so unrelated store
    // updates don't refetch.
    // oxlint-disable-next-line react-hooks/exhaustive-deps
  }, [graph?.chat_id, graph?.version, refresh.n])

  if (!graph) return null
  const current = loaded?.key === key ? loaded : null
  const quality = current?.data
  const problems = quality?.problems

  return (
    <aside className={`panel quality-panel ${paperOpen ? 'beside-paper' : ''}`}>
      <div className="quality-head">
        <h4 style={{ margin: 0 }}>Graph quality · v{graph.version}</h4>
        <div>
          <button
            className="ghost"
            style={{ padding: '0 6px', fontSize: 12 }}
            disabled={!current}
            title="Re-fetch reference lists and recompute"
            onClick={() => {
              setLoaded(null)
              setRefresh((r) => ({ key, n: r.n + 1 }))
            }}
          >
            Recompute
          </button>
          <button className="ghost" style={{ padding: '0 6px' }} onClick={() => setOpen(false)}>
            ×
          </button>
        </div>
      </div>

      {!current && (
        <p className="quality-note">
          <span className="spinner" /> Measuring… the first look at a version fetches reference
          lists from Semantic Scholar, which takes a few seconds.
        </p>
      )}
      {current?.error && <p className="quality-note error">Could not measure: {current.error}</p>}

      {quality && definitions && (
        <>
          {quality.references_status !== 'ok' && (
            <p className="quality-note error">
              Semantic Scholar was unreachable, so edge support is unknown. Try Recompute in a
              minute.
            </p>
          )}
          {SECTIONS.map((section) => (
            <section key={section.title}>
              <h5>{section.title}</h5>
              {section.ids.map((id) => (
                <MetricRow
                  key={id}
                  def={definitions[id]}
                  value={quality.metrics[id]}
                  extra={
                    id === 'inferred_edge_support' ? (
                      <p className="metric-detail">
                        {quality.edge_support.inferred} inferred edges:{' '}
                        {quality.edge_support.via_citation} linked by citation,{' '}
                        {quality.edge_support.via_coupling} share a reference,{' '}
                        {quality.edge_support.unsupported} unsupported,{' '}
                        {quality.edge_support.unverifiable} could not be checked.
                      </p>
                    ) : id === 'year_span' && quality.years.min !== null ? (
                      <p className="metric-detail">
                        {quality.years.min}–{quality.years.max}, median {quality.years.median}
                      </p>
                    ) : id === 'root_citation_percentile' && quality.root.in_graph ? (
                      <p className="metric-detail">
                        Root: <Paper id={quality.root.id ?? ''} title={quality.root.title ?? ''} /> (
                        {quality.root.citation_count?.toLocaleString() ?? '?'} citations,{' '}
                        {quality.root.characterization?.replace('_', ' ')})
                      </p>
                    ) : undefined
                  }
                />
              ))}
              {section.title === 'Structure' && definitions.edge_type_mix && (
                <details className="metric-row">
                  <summary>
                    <span className="metric-label">{definitions.edge_type_mix.label}</span>
                    <span className="mix">
                      {Object.entries(quality.edge_types)
                        .filter(([, v]) => v.count > 0)
                        .map(([type, v]) => (
                          <span key={type} title={`${v.count} ${type} edges`}>
                            <span
                              className="line"
                              style={{ background: EDGE_COLORS[type as EdgeType] ?? '#999' }}
                            />
                            {v.count}
                          </span>
                        ))}
                    </span>
                  </summary>
                  <div className="metric-help">
                    <ul className="mix-list">
                      {Object.entries(quality.edge_types).map(([type, v]) => (
                        <li key={type}>
                          {EDGE_LABELS[type as EdgeType] ?? type} ({type}): {v.count}
                          {v.share !== null && ` · ${v.share}%`}
                        </li>
                      ))}
                    </ul>
                    <p>
                      <strong>How it's measured.</strong> {definitions.edge_type_mix.how}
                    </p>
                  </div>
                </details>
              )}
            </section>
          ))}

          <section>
            <h5>Problems to look at</h5>
            {problems &&
            problems.isolated.length +
              problems.unsupported_edges.length +
              problems.layout_violations.length ===
              0 ? (
              <p className="quality-note">None found.</p>
            ) : null}
            {problems && problems.isolated.length > 0 && (
              <details className="problem" open>
                <summary>Isolated papers ({problems.isolated.length})</summary>
                <ul>
                  {problems.isolated.map((p) => (
                    <li key={p.id}>
                      <Paper id={p.id} title={p.title} />
                    </li>
                  ))}
                </ul>
              </details>
            )}
            {problems && problems.layout_violations.length > 0 && (
              <details className="problem" open>
                <summary>Edges against the layout ({problems.layout_violations.length})</summary>
                <ul>
                  {problems.layout_violations.map((e) => (
                    <EdgeItem key={`${e.source}>${e.target}:${e.type}`} edge={e} depths />
                  ))}
                </ul>
              </details>
            )}
            {problems && problems.unsupported_edges.length > 0 && (
              <details className="problem">
                <summary>Unsupported inferred edges ({problems.unsupported_edges.length})</summary>
                <ul>
                  {problems.unsupported_edges.map((e) => (
                    <EdgeItem key={`${e.source}>${e.target}:${e.type}`} edge={e} />
                  ))}
                </ul>
              </details>
            )}
            <p className="hint">Click a paper to select it in the graph.</p>
          </section>
        </>
      )}
    </aside>
  )
}
