import { useState } from 'react'
import { useAppStore } from '../../store/useAppStore'
import type { CanonicalPaper, EvalRun, MetricDef, TopicResult } from '../../types/eval'
import { formatValue } from './format'
import { useEvalUi } from './useEvalUi'

const TOPIC_METRICS = [
  'canonical_recall',
  'citation_weighted_recall',
  'precision_proxy',
  'root_canonical',
  'layout_consistency',
  'inferred_edge_support',
  'largest_component_share',
  'isolated_nodes',
  'node_count',
  'edge_count',
  'citation_edge_share',
  'year_span',
]

function paperLink(p: CanonicalPaper): string | null {
  if (p.arxiv_id) return `https://arxiv.org/abs/${p.arxiv_id}`
  if (p.s2_id) return `https://www.semanticscholar.org/paper/${p.s2_id}`
  return null
}

function PaperList({ papers }: { papers: CanonicalPaper[] }) {
  return (
    <ol className="paper-list">
      {papers.map((p) => {
        const href = paperLink(p)
        return (
          <li key={p.s2_id ?? p.title}>
            {href ? (
              <a href={href} target="_blank" rel="noreferrer">
                {p.title}
              </a>
            ) : (
              p.title
            )}
            <span className="muted">
              {' '}
              · {p.year ?? '?'} · {p.citations?.toLocaleString() ?? '?'} cites
            </span>
          </li>
        )
      })}
    </ol>
  )
}

function TopicDetail({ result, defs }: { result: TopicResult; defs: Record<string, MetricDef> }) {
  const openChat = useAppStore((s) => s.openChat)
  const setPageOpen = useEvalUi((s) => s.setPageOpen)
  const metrics = { ...(result.intrinsic?.metrics ?? {}), ...(result.benchmark?.metrics ?? {}) }

  if (result.status !== 'ok') {
    return (
      <div className="topic-detail">
        <p className="quality-note error">This topic failed: {result.error}</p>
      </div>
    )
  }

  const bench = result.benchmark
  return (
    <div className="topic-detail">
      <div className="topic-meta">
        <span>
          Prompt: “{result.prompt}” → topic “{result.topic}” ({result.mode})
        </span>
        {result.chat_id && result.version && (
          <button
            onClick={() => {
              void openChat(result.chat_id as string)
              setPageOpen(false)
            }}
          >
            Open this graph
          </button>
        )}
      </div>

      <div className="stat-grid">
        {TOPIC_METRICS.filter((id) => defs[id]).map((id) => (
          <div key={id} className="stat" title={defs[id].how}>
            <span className="stat-label">{defs[id].label}</span>
            <span className="stat-value">{formatValue(metrics[id], defs[id].unit)}</span>
          </div>
        ))}
        <div className="stat">
          <span className="stat-label">Cost</span>
          <span className="stat-value">{formatValue(result.cost_usd, 'USD')}</span>
        </div>
        <div className="stat">
          <span className="stat-label">Duration</span>
          <span className="stat-value">{formatValue(result.duration_s, 's')}</span>
        </div>
      </div>

      {bench && (
        <div className="found-missed">
          <section>
            <h4>
              Found {bench.found.length} of {bench.canonical_total} canonical papers
            </h4>
            <PaperList papers={bench.found} />
          </section>
          <section>
            <h4>Missed ({bench.missed.length})</h4>
            <PaperList papers={bench.missed} />
          </section>
        </div>
      )}
      {bench && (
        <p className="muted">
          Precision proxy: {bench.precision.cited} of {bench.precision.eligible} graph papers
          published by {bench.cutoff_year} are cited by “{bench.survey.title}”.
          {bench.precision.uncited_papers.length > 0 &&
            ` Not cited: ${bench.precision.uncited_papers
              .slice(0, 8)
              .map((p) => p.title)
              .join('; ')}${bench.precision.uncited_papers.length > 8 ? '; …' : ''}`}
        </p>
      )}

      <div className="found-missed">
        {result.usage && (
          <section>
            <h4>Tokens and cost by model</h4>
            <table className="eval-table compact">
              <thead>
                <tr>
                  <th>Model</th>
                  <th className="num">Calls</th>
                  <th className="num">In</th>
                  <th className="num">Out</th>
                  <th className="num">Searches</th>
                  <th className="num">Cost</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(result.usage.by_model).map(([model, u]) => (
                  <tr key={model}>
                    <td>{model}</td>
                    <td className="num">{u.calls}</td>
                    <td className="num">{(u.input_tokens + u.cache_read_tokens + u.cache_write_tokens).toLocaleString()}</td>
                    <td className="num">{u.output_tokens.toLocaleString()}</td>
                    <td className="num">{u.web_searches}</td>
                    <td className="num">{formatValue(u.cost_usd, 'USD')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {result.usage.untracked.map((u) => (
              <p key={u} className="muted">
                Not counted: {u}
              </p>
            ))}
          </section>
        )}
        {result.node_timings && result.node_timings.length > 0 && (
          <section>
            <h4>Time per pipeline step</h4>
            <table className="eval-table compact">
              <tbody>
                {result.node_timings.map((n, i) => (
                  <tr key={`${n.node}-${i}`}>
                    <td>{n.node}</td>
                    <td className="num">{n.duration_s.toFixed(1)}s</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )}
      </div>
    </div>
  )
}

export function TopicDrilldown({ run, defs }: { run: EvalRun; defs: Record<string, MetricDef> }) {
  const [chosen, setChosen] = useState<string | null>(null)
  const results = run.results
  const active = results.find((r) => (r.topic_id ?? r.chat_id) === chosen) ?? results[0]
  if (!active) return <p className="muted">This run has no topics.</p>

  return (
    <div>
      <div className="topic-tabs" role="tablist">
        {results.map((r) => {
          const key = r.topic_id ?? r.chat_id ?? '?'
          return (
            <button
              key={key}
              role="tab"
              aria-selected={r === active}
              className={r === active ? 'active' : ''}
              onClick={() => setChosen(key)}
            >
              {key}
              {r.status !== 'ok' && ' (failed)'}
            </button>
          )
        })}
      </div>
      <TopicDetail result={active} defs={defs} />
    </div>
  )
}
