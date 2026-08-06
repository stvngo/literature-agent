import { EDGE_COLORS, EDGE_LABELS, NODE_COLORS, NODE_LABELS } from '../../palette'
import { useState } from 'react'
import {
  ALL_CHARACTERIZATIONS,
  ALL_EDGE_TYPES,
  useAppStore,
} from '../../store/useAppStore'

/**
 * Filters dim rather than remove: hiding nodes would reshuffle the layout and
 * lose the spatial memory the user has built up.
 */
export function GraphFilters() {
  const { filters, graph, toggleEdgeType, toggleCharacterization, setKeyword, resetFilters } =
    useAppStore()
  const [open, setOpen] = useState(false)

  const present = new Set(graph?.nodes.map((n) => n.characterization) ?? [])
  const presentEdges = new Set(graph?.edges.map((e) => e.type) ?? [])

  const activeCount =
    (filters.keyword.trim() ? 1 : 0) +
    (present.size - [...present].filter((c) => filters.characterizations.has(c)).length) +
    (presentEdges.size - [...presentEdges].filter((t) => filters.edgeTypes.has(t)).length)

  // Collapsed by default: expanded, the panel covers a sizeable part of the
  // canvas, and graphs with several clusters end up hidden behind it.
  if (!open) {
    return (
      <button className="panel filters-toggle" onClick={() => setOpen(true)}>
        Filters{activeCount > 0 ? ` · ${activeCount}` : ''}
      </button>
    )
  }

  return (
    <div className="panel filters">
      <div className="filters-head">
        <h4 style={{ margin: 0 }}>Filters</h4>
        <button className="ghost" style={{ padding: '0 4px' }} onClick={() => setOpen(false)}>
          ×
        </button>
      </div>

      <input
        placeholder="Highlight papers…"
        value={filters.keyword}
        onChange={(event) => setKeyword(event.target.value)}
      />

      <h4>Paper type</h4>
      <div className="chips">
        {ALL_CHARACTERIZATIONS.filter((value) => present.has(value)).map((value) => (
          <span
            key={value}
            className={`chip ${filters.characterizations.has(value) ? '' : 'off'}`}
            onClick={() => toggleCharacterization(value)}
          >
            <span className="dot" style={{ background: NODE_COLORS[value] }} />
            {NODE_LABELS[value]}
          </span>
        ))}
      </div>

      <h4 style={{ marginTop: 12 }}>Connection</h4>
      <div className="chips">
        {ALL_EDGE_TYPES.filter((type) => presentEdges.has(type)).map((type) => (
          <span
            key={type}
            className={`chip ${filters.edgeTypes.has(type) ? '' : 'off'}`}
            onClick={() => toggleEdgeType(type)}
          >
            <span className="line" style={{ background: EDGE_COLORS[type] }} />
            {EDGE_LABELS[type]}
          </span>
        ))}
      </div>

      <button
        className="ghost"
        style={{ marginTop: 10, fontSize: 12, padding: 0 }}
        onClick={resetFilters}
      >
        Reset filters
      </button>
    </div>
  )
}
