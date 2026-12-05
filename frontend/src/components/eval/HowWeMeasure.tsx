import type { MetricsResponse } from '../../types/eval'

const GROUPS: { id: string; title: string; blurb: string }[] = [
  {
    id: 'benchmark',
    title: 'Against a benchmark',
    blurb:
      'Each benchmark topic is built from one well-known survey’s reference list in Semantic ' +
      'Scholar. Its canonical set is the 30 references the topic’s own literature cites most, ' +
      'damped so papers famous across all of ML don’t crowd out the topic’s landmarks. This is a proxy: ' +
      'one survey’s view, biased towards work published before the survey.',
  },
  {
    id: 'intrinsic',
    title: 'Intrinsic (any graph)',
    blurb:
      'Properties of the graph itself, needing no ground truth. These are also what the ' +
      'Quality panel shows for the graph you are viewing.',
  },
  {
    id: 'run',
    title: 'Cost of a run',
    blurb: 'What it took to build the graph.',
  },
]

export function HowWeMeasure({ metrics }: { metrics: MetricsResponse }) {
  return (
    <div className="how-we-measure">
      {GROUPS.map((group) => (
        <section key={group.id}>
          <h3>{group.title}</h3>
          <p className="muted">{group.blurb}</p>
          <dl>
            {metrics.metrics
              .filter((m) => m.group === group.id)
              .map((m) => (
                <div key={m.id} className="definition">
                  <dt>
                    {m.label}
                    <span className="unit">
                      {m.direction === 'higher'
                        ? 'higher is better'
                        : m.direction === 'lower'
                          ? 'lower is better'
                          : 'no direction'}
                    </span>
                  </dt>
                  <dd>
                    <p>{m.how}</p>
                    <p className="muted">{m.good}</p>
                  </dd>
                </div>
              ))}
          </dl>
        </section>
      ))}
      <section>
        <h3>Price table</h3>
        <p className="muted">{metrics.price_note}</p>
        <table className="eval-table compact">
          <thead>
            <tr>
              <th>Model prefix</th>
              <th className="num">Input $/M</th>
              <th className="num">Output $/M</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(metrics.price_table).map(([model, price]) => (
              <tr key={model}>
                <td>{model}</td>
                <td className="num">{price.input.toFixed(2)}</td>
                <td className="num">{price.output.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  )
}
