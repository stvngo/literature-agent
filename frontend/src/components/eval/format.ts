import type { MetricDef } from '../../types/eval'

export function formatValue(value: number | boolean | null | undefined, unit: string): string {
  if (value === null || value === undefined) return '—'
  if (typeof value === 'boolean') return value ? 'Yes' : 'No'
  switch (unit) {
    case '%':
      return `${value.toFixed(1)}%`
    case 'USD':
      return `$${value.toFixed(value < 1 ? 3 : 2)}`
    case 's':
      return value >= 90 ? `${(value / 60).toFixed(1)} min` : `${Math.round(value)}s`
    case 'years':
      return `${value} yr`
    case 'bool':
      // Aggregated booleans are stored as the share of topics where true.
      return `${value.toFixed(0)}%`
    default:
      return Number.isInteger(value) ? String(value) : value.toFixed(1)
  }
}

export type Verdict = 'better' | 'worse' | 'same' | 'neutral'

/** Whether moving from `before` to `after` is an improvement for this metric. */
export function compare(
  def: MetricDef | undefined,
  before: number | null | undefined,
  after: number | null | undefined,
): { delta: number | null; verdict: Verdict } {
  if (before === null || before === undefined || after === null || after === undefined) {
    return { delta: null, verdict: 'neutral' }
  }
  const delta = after - before
  if (Math.abs(delta) < 1e-9) return { delta: 0, verdict: 'same' }
  if (!def || def.direction === 'neutral') return { delta, verdict: 'neutral' }
  const better = def.direction === 'higher' ? delta > 0 : delta < 0
  return { delta, verdict: better ? 'better' : 'worse' }
}

export function formatDelta(delta: number | null, unit: string): string {
  if (delta === null) return ''
  if (delta === 0) return '±0'
  const sign = delta > 0 ? '+' : '−'
  const abs = Math.abs(delta)
  if (unit === '%' || unit === 'bool') return `${sign}${abs.toFixed(1)} pt`
  if (unit === 'USD') return `${sign}$${abs.toFixed(3)}`
  if (unit === 's') return `${sign}${Math.round(abs)}s`
  return `${sign}${Number.isInteger(abs) ? abs : abs.toFixed(1)}`
}

export function formatDate(iso: string): string {
  const date = new Date(iso.endsWith('Z') || iso.includes('+') ? iso : `${iso}Z`)
  return date.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}
