import { useEffect, useMemo, useRef, useState } from 'react'
import { evalApi } from '../../api/eval'
import { useAppStore } from '../../store/useAppStore'
import type {
  BenchmarkInfo,
  EvalRun,
  EvalRunSummary,
  MetricDef,
  MetricsResponse,
} from '../../types/eval'
import { compare, formatDate, formatDelta, formatValue } from './format'
import { HowWeMeasure } from './HowWeMeasure'
import { TopicDrilldown } from './TopicDrilldown'
import { TrendChart } from './TrendChart'
import { useEvalUi } from './useEvalUi'

/** Columns of the runs table and rows of the comparison, in reading order. */
const KEY_METRICS = [
  'canonical_recall',
  'citation_weighted_recall',
  'precision_proxy',
  'layout_consistency',
  'inferred_edge_support',
  'cost_usd',
  'duration_s',
]
const TREND_METRICS = [
  'canonical_recall',
  'citation_weighted_recall',
  'precision_proxy',
  'layout_consistency',
  'inferred_edge_support',
  'cost_usd',
]
const COMPARE_METRICS = [
  ...KEY_METRICS.slice(0, 5),
  'root_canonical',
  'largest_component_share',
  'isolated_nodes',
  'citation_edge_share',
  'reference_coverage',
  'node_count',
  'edge_count',
  'cost_usd',
  'duration_s',
]

const RUN_COMMAND = 'python scripts/run_eval.py --topics gnn,rag'

function gitLabel(run: EvalRunSummary): string {
  const sha = run.git.short_sha ?? run.git.sha?.slice(0, 7) ?? '?'
  return `${sha}${run.git.dirty ? '*' : ''}`
}

function EmptyState({ benchmarks }: { benchmarks: BenchmarkInfo[] }) {
  return (
    <div className="eval-empty">
      <h3>No evaluation runs yet</h3>
      <p>Run the agent on benchmark topics from the repository root (needs ANTHROPIC_API_KEY):</p>
      <pre>{RUN_COMMAND}</pre>
      <p>
        Each topic is a real agent run in a chat under the username <code>eval</code>, so it
        costs money. To score a graph you already have, for free:
      </p>
      <pre>python scripts/run_eval.py --from-chat &lt;chat_id&gt; --topics gnn</pre>
      {benchmarks.length > 0 && (
        <>
          <p>Benchmark topics available:</p>
          <ul>
            {benchmarks.map((b) => (
              <li key={b.id}>
                <code>{b.id}</code> — {b.survey.title} ({b.survey.year}), {b.references} references
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  )
}

function RunsTable({
  runs,
  defs,
  selectedId,
  onSelect,
}: {
  runs: EvalRunSummary[]
  defs: Record<string, MetricDef>
  selectedId: string | null
  onSelect: (id: string) => void
}) {
  return (
    <div className="table-scroll">
      <table className="eval-table runs">
        <thead>
          <tr>
            <th>Date</th>
            <th>Code</th>
            <th>Topics</th>
            {KEY_METRICS.map((id) => (
              <th key={id} className="num" title={defs[id]?.how}>
                {defs[id]?.label ?? id}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {runs.map((run) => (
            <tr
              key={run.id}
              className={run.id === selectedId ? 'selected' : ''}
              onClick={() => onSelect(run.id)}
            >
              <td>{formatDate(run.created_at)}</td>
              <td title={`${run.git.sha ?? ''}\n${run.git.subject ?? ''}`}>
                <code>{gitLabel(run)}</code> {run.git.branch}
                {run.kind === 'score_only' && <span className="tag">scored only</span>}
                {run.status !== 'ok' && <span className="tag warn">{run.status}</span>}
              </td>
              <td>
                {run.aggregates.topics_ok}/{run.aggregates.topics_total} · {run.topics.join(', ')}
              </td>
              {KEY_METRICS.map((id) => (
                <td key={id} className="num">
                  {formatValue(
                    id === 'cost_usd' ? run.cost.total_usd : id === 'duration_s' ? run.duration_s : run.aggregates[id],
                    defs[id]?.unit ?? '',
                  )}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function RunCompare({
  run,
  previous,
  defs,
}: {
  run: EvalRunSummary
  previous: EvalRunSummary | null
  defs: Record<string, MetricDef>
}) {
  const value = (r: EvalRunSummary, id: string) =>
    id === 'cost_usd' ? r.cost.total_usd : id === 'duration_s' ? r.duration_s : r.aggregates[id]
  const sameTopics = previous && previous.topics.join(',') === run.topics.join(',')

  return (
    <div>
      <p className="muted">
        {previous ? (
          <>
            Compared with the previous run ({formatDate(previous.created_at)},{' '}
            <code>{gitLabel(previous)}</code> {previous.git.branch}).
            {!sameTopics && ' The two runs cover different topics, so means are not directly comparable.'}
          </>
        ) : (
          'This is the earliest run, so there is nothing to compare it with.'
        )}{' '}
        Values are means over the topics that completed; cost and duration are run totals.
      </p>
      <table className="eval-table compare">
        <thead>
          <tr>
            <th>Metric</th>
            {previous && <th className="num">Previous</th>}
            <th className="num">This run</th>
            {previous && <th className="num">Change</th>}
          </tr>
        </thead>
        <tbody>
          {COMPARE_METRICS.filter((id) => defs[id]).map((id) => {
            const def = defs[id]
            const after = value(run, id)
            const before = previous ? value(previous, id) : null
            const { delta, verdict } = compare(def, before, after)
            return (
              <tr key={id}>
                <td title={def.how}>{def.label}</td>
                {previous && <td className="num">{formatValue(before, def.unit)}</td>}
                <td className="num">{formatValue(after, def.unit)}</td>
                {previous && (
                  <td className={`num delta ${verdict}`}>
                    {delta !== null && (
                      <>
                        {verdict === 'better' ? '▲ ' : verdict === 'worse' ? '▼ ' : ''}
                        {formatDelta(delta, def.unit)}
                        {verdict === 'better' ? ' better' : verdict === 'worse' ? ' worse' : ''}
                      </>
                    )}
                  </td>
                )}
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

export function EvalPage() {
  const setPageOpen = useEvalUi((s) => s.setPageOpen)
  const activeChatId = useAppStore((s) => s.activeChatId)
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null)
  const [benchmarks, setBenchmarks] = useState<BenchmarkInfo[]>([])
  const [runs, setRuns] = useState<EvalRunSummary[] | null>(null)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [detail, setDetail] = useState<EvalRun | null>(null)
  const [error, setError] = useState<string | null>(null)

  // Opening a chat from the sidebar leaves this page.
  const openedWith = useRef(activeChatId)
  useEffect(() => {
    if (activeChatId !== openedWith.current) setPageOpen(false)
  }, [activeChatId, setPageOpen])

  useEffect(() => {
    Promise.all([evalApi.metrics(), evalApi.runs(), evalApi.benchmarks()])
      .then(([m, r, b]) => {
        setMetrics(m)
        setRuns(r)
        setBenchmarks(b)
      })
      .catch((e: Error) => setError(e.message))
  }, [])

  const effectiveId = selectedId ?? runs?.[0]?.id ?? null
  useEffect(() => {
    if (!effectiveId) return
    let cancelled = false
    evalApi
      .run(effectiveId)
      .then((run) => !cancelled && setDetail(run))
      .catch((e: Error) => !cancelled && setError(e.message))
    return () => {
      cancelled = true
    }
  }, [effectiveId])

  const defs = useMemo(
    () => Object.fromEntries((metrics?.metrics ?? []).map((m) => [m.id, m])) as Record<string, MetricDef>,
    [metrics],
  )
  const chronological = useMemo(() => [...(runs ?? [])].reverse(), [runs])
  const selected = runs?.find((r) => r.id === effectiveId) ?? null
  const previous = useMemo(() => {
    if (!runs || !selected) return null
    const older = runs.slice(runs.indexOf(selected) + 1)
    return older.find((r) => r.kind === selected.kind) ?? older[0] ?? null
  }, [runs, selected])

  return (
    <div className="eval-page">
      <header className="eval-header">
        <div>
          <h2>Evaluation</h2>
          <p className="muted">
            How good are the graphs the agent builds, and did the last change help? Stored runs of{' '}
            <code>scripts/run_eval.py</code>.
          </p>
        </div>
        <button onClick={() => setPageOpen(false)}>Back to chats</button>
      </header>

      {error && <p className="quality-note error">{error}</p>}
      {!runs && !error && (
        <p className="muted">
          <span className="spinner" /> Loading runs…
        </p>
      )}

      {runs && runs.length === 0 && <EmptyState benchmarks={benchmarks} />}

      {runs && runs.length > 0 && metrics && (
        <>
          <section className="eval-section">
            <h3>Key metrics across runs</h3>
            <p className="muted">
              Means over each run’s topics. Hover a point for its run; click to select it.
            </p>
            <TrendChart
              runs={chronological}
              metrics={TREND_METRICS.map((id) => defs[id]).filter(Boolean)}
              selectedId={effectiveId}
              onSelect={setSelectedId}
            />
          </section>

          <section className="eval-section">
            <h3>Runs</h3>
            <RunsTable runs={runs} defs={defs} selectedId={effectiveId} onSelect={setSelectedId} />
          </section>

          {selected && (
            <section className="eval-section">
              <h3>
                Selected run · {formatDate(selected.created_at)} · <code>{gitLabel(selected)}</code>{' '}
                {selected.git.branch}
              </h3>
              {selected.note && <p className="muted">Note: {selected.note}</p>}
              <p className="muted">
                Models: {String(selected.settings.planner_model ?? '?')} (planner) /{' '}
                {String(selected.settings.worker_model ?? '?')} (worker). Cost{' '}
                {formatValue(selected.cost.total_usd, 'USD')} (estimate), duration{' '}
                {formatValue(selected.duration_s, 's')}.
                {selected.cost.untracked.length > 0 && ` Not counted: ${selected.cost.untracked.join('; ')}.`}
              </p>
              <RunCompare run={selected} previous={previous} defs={defs} />
            </section>
          )}

          {detail && detail.id === effectiveId && (
            <section className="eval-section">
              <h3>Per topic</h3>
              <TopicDrilldown key={detail.id} run={detail} defs={defs} />
            </section>
          )}
        </>
      )}

      {metrics && (
        <section className="eval-section">
          <h3>How we measure</h3>
          <HowWeMeasure metrics={metrics} />
        </section>
      )}
    </div>
  )
}
