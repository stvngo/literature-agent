import type { ReactNode } from 'react'
import type { MetricDef } from '../../types/eval'
import { formatValue } from './format'

/** One metric with its explanation one click away. The explanation text comes
 *  from the server's definitions, so it always describes the code that ran. */
export function MetricRow({
  def,
  value,
  extra,
}: {
  def: MetricDef | undefined
  value: number | boolean | null | undefined
  extra?: ReactNode
}) {
  if (!def) return null
  return (
    <details className="metric-row">
      <summary>
        <span className="metric-label">{def.label}</span>
        <span className="metric-value">{formatValue(value, def.unit)}</span>
      </summary>
      <div className="metric-help">
        {extra}
        <p>
          <strong>How it's measured.</strong> {def.how}
        </p>
        <p>
          <strong>What good looks like.</strong> {def.good}
        </p>
      </div>
    </details>
  )
}
