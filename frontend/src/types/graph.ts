export type Characterization =
  | 'foundational'
  | 'survey'
  | 'recent_advance'
  | 'different_method'
  | 'similar_idea'
  | 'application'
  | 'benchmark'

export type EdgeType = 'citation' | 'similarity' | 'topic' | 'temporal'

export type ChangeType = 'initial' | 'expand' | 'partial_update' | 'rebuild'

export interface Relevance {
  score: number
  explanation: string
}

// Where a paper was found. 'citation' = added by citation snowballing (cited by
// several of the other candidates) rather than returned by a search.
export type PaperSource = 'semantic_scholar' | 'arxiv' | 'web' | 'openalex' | 'citation'

export interface PaperNode {
  id: string
  // Stable identifiers; absent on graphs saved before they existed.
  s2_id?: string | null
  arxiv_id?: string | null
  doi?: string | null
  title: string
  abstract: string | null
  summary: string
  keywords: string[]
  authors: string[]
  year: number | null
  date: string | null
  venue: string | null
  url: string | null
  pdf_url: string | null
  source: string
  citation_count: number | null
  characterization: Characterization
  relevance: Relevance
  depth: number
}

export interface GraphEdge {
  source: string
  target: string
  type: EdgeType
  weight: number
  note: string | null
}

export interface GraphStats {
  node_count: number
  edge_count: number
  papers_considered: number
}

export interface GraphVersion {
  chat_id: string
  version: number
  parent_version: number | null
  change_type: ChangeType
  created_at: string
  topic: string
  mode: 'broad_survey' | 'deep_dive'
  root_id: string | null
  root_reason: string
  nodes: PaperNode[]
  edges: GraphEdge[]
  stats: GraphStats
}

export interface GraphVersionMeta {
  version: number
  parent_version: number | null
  change_type: ChangeType
  created_at: string
  topic: string
  mode: string
  stats: GraphStats
}
