import { useState } from 'react'
import type { EvalRunSummary, MetricDef } from '../../types/eval'
import { formatDate, formatValue } from './format'

/**
 * Small multiples: one panel per metric, runs oldest → newest along x.
 *
 * One panel per metric rather than one chart with many lines: the metrics sit
 * at very different levels (layout ~100%, recall ~20%), so overlaid lines would
 * crowd together, and each panel needs no legend because its title names it.
 * The runs table below is the accessible table view of the same numbers.
 */

const W = 260
const H = 132
const PAD = { top: 14, right: 14, bottom: 22, left: 34 }
const SERIES = '#257de0'
const GRID = '#e7e7e7'
const AXIS = '#c2c2c2'

interface Hover {
  metric: string
  index: number
}

function niceMax(value: number): number {
  if (value <= 0) return 1
  const power = 10 ** Math.floor(Math.log10(value))
  for (const step of [1, 2, 2.5, 5, 10]) {
    if (step * power >= value) return step * power
  }
  return 10 * power
}

function Panel({
  def,
  runs,
  selectedId,
  onSelect,
  hover,
  setHover,
}: {
  def: MetricDef
  runs: EvalRunSummary[]
  selectedId: string | null
  onSelect: (id: string) => void
  hover: Hover | null
  setHover: (hover: Hover | null) => void
}) {
  const values = runs.map((run) => {
    const v = run.aggregates[def.id]
    return typeof v === 'number' ? v : null
  })
  const percent = def.unit === '%' || def.unit === 'bool'
  const yMax = percent ? 100 : niceMax(Math.max(0, ...values.map((v) => v ?? 0)) * 1.1)
  const plotW = W - PAD.left - PAD.right
  const plotH = H - PAD.top - PAD.bottom
  const x = (i: number) => PAD.left + (runs.length === 1 ? plotW / 2 : (i / (runs.length - 1)) * plotW)
  const y = (v: number) => PAD.top + plotH - (v / yMax) * plotH
  const ticks = [0, yMax / 2, yMax]

  // Break the line where a run has no value for this metric.
  const segments: string[] = []
  let current = ''
  values.forEach((v, i) => {
    if (v === null) {
      if (current) segments.push(current)
      current = ''
      return
    }
    current += `${current ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`
  })
  if (current) segments.push(current)

  const latest = [...values].reverse().find((v) => v !== null) ?? null
  const hovered = hover?.metric === def.id ? hover.index : null

  return (
    <figure className="trend-panel">
      <figcaption>
        <span>{def.label}</span>
        <strong>{formatValue(latest, def.unit)}</strong>
      </figcaption>
      <div className="trend-plot">
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${def.label} across runs`}>
          {ticks.map((t, i) => (
            <g key={t}>
              <line
                x1={PAD.left}
                x2={W - PAD.right}
                y1={y(t)}
                y2={y(t)}
                stroke={i === 0 ? AXIS : GRID}
                strokeWidth={1}
              />
              <text x={PAD.left - 6} y={y(t) + 3.5} textAnchor="end" className="tick">
                {percent ? `${t}` : def.unit === 'USD' ? `$${+t.toFixed(2)}` : +t.toFixed(0)}
              </text>
            </g>
          ))}
          {segments.map((d) => (
            <path key={d} d={d} fill="none" stroke={SERIES} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
          ))}
          {hovered !== null && (
            <line
              x1={x(hovered)}
              x2={x(hovered)}
              y1={PAD.top}
              y2={PAD.top + plotH}
              stroke={AXIS}
              strokeWidth={1}
            />
          )}
          {values.map((v, i) =>
            v === null ? null : (
              <circle
                key={runs[i].id}
                cx={x(i)}
                cy={y(v)}
                r={runs[i].id === selectedId || hovered === i ? 5.5 : 4}
                fill={SERIES}
                stroke="#ffffff"
                strokeWidth={2}
              />
            ),
          )}
          {/* Hit targets: a full-height band per run, much bigger than the dot. */}
          {runs.map((run, i) => {
            const half = runs.length === 1 ? plotW / 2 : plotW / (runs.length - 1) / 2
            return (
              <rect
                key={run.id}
                x={x(i) - half}
                y={0}
                width={half * 2}
                height={H}
                fill="transparent"
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHover({ metric: def.id, index: i })}
                onMouseLeave={() => setHover(null)}
                onClick={() => onSelect(run.id)}
              />
            )
          })}
          <text x={PAD.left} y={H - 6} className="tick">
            oldest
          </text>
          <text x={W - PAD.right} y={H - 6} textAnchor="end" className="tick">
            newest
          </text>
        </svg>
        {hovered !== null && (
          <div
            className="trend-tooltip"
            style={{
              left: `${(x(hovered) / W) * 100}%`,
              top: `${((values[hovered] !== null ? y(values[hovered] as number) : PAD.top) / H) * 100}%`,
            }}
          >
            <strong>{formatValue(values[hovered], def.unit)}</strong>
            <span>
              {formatDate(runs[hovered].created_at)} · {runs[hovered].git.short_sha ?? '?'}
              {runs[hovered].git.branch ? ` · ${runs[hovered].git.branch}` : ''}
            </span>
            <span>{runs[hovered].topics.join(', ')}</span>
          </div>
        )}
      </div>
    </figure>
  )
}

export function TrendChart({
  runs,
  metrics,
  selectedId,
  onSelect,
}: {
  runs: EvalRunSummary[] // oldest first
  metrics: MetricDef[]
  selectedId: string | null
  onSelect: (id: string) => void
}) {
  const [hover, setHover] = useState<Hover | null>(null)
  return (
    <div className="trend-grid">
      {metrics.map((def) => (
        <Panel
          key={def.id}
          def={def}
          runs={runs}
          selectedId={selectedId}
          onSelect={onSelect}
          hover={hover}
          setHover={setHover}
        />
      ))}
    </div>
  )
}
