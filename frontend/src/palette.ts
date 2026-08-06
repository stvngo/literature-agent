import type { Characterization, EdgeType } from './types/graph'

/** Single source of truth for graph colours — consumed by the canvas and the legend. */

export const NODE_COLORS: Record<Characterization, string> = {
  foundational: '#1e3a8a',
  survey: '#0f766e',
  recent_advance: '#ea580c',
  different_method: '#7c3aed',
  similar_idea: '#16a34a',
  application: '#0284c7',
  benchmark: '#db2777',
}

export const NODE_LABELS: Record<Characterization, string> = {
  foundational: 'Foundational',
  survey: 'Survey',
  recent_advance: 'Recent advance',
  different_method: 'Different method',
  similar_idea: 'Similar idea',
  application: 'Application',
  benchmark: 'Benchmark',
}

export const EDGE_COLORS: Record<EdgeType, string> = {
  citation: '#334155',
  similarity: '#16a34a',
  topic: '#d97706',
  temporal: '#94a3b8',
}

export const EDGE_LABELS: Record<EdgeType, string> = {
  citation: 'Cites',
  similarity: 'Similar work',
  topic: 'Shared topic',
  temporal: 'Timeline link',
}

export const DIMMED = '#e2e8f0'
export const ROOT_RING = '#dc2626'
