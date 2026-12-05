/** Shapes served by backend/app/routers/eval.py. Percentages are 0-100. */

export type MetricDirection = 'higher' | 'lower' | 'neutral'
export type MetricGroup = 'intrinsic' | 'benchmark' | 'run'

export interface MetricDef {
  id: string
  label: string
  group: MetricGroup
  unit: string // "%", "count", "years", "USD", "s", "bool", "mix"
  direction: MetricDirection
  how: string
  good: string
}

export interface MetricsResponse {
  metrics_version: number
  metrics: MetricDef[]
  price_table: Record<string, { input: number; output: number }>
  price_note: string
}

export interface BenchmarkInfo {
  id: string
  prompt: string
  mode: string
  survey: { s2_id: string; arxiv_id: string | null; title: string; year: number | null }
  cutoff_year: number | null
  references: number
  canonical: number
}

export type MetricValues = Record<string, number | boolean | null>

export interface PaperRef {
  id: string
  title: string
}

export interface EdgeProblem {
  source: string
  target: string
  type: string
  source_title: string
  target_title: string
  source_depth?: number
  target_depth?: number
  note?: string | null
}

export interface IntrinsicResult {
  metrics_version: number
  references_status: 'ok' | 'unavailable'
  references_error?: string
  metrics: MetricValues
  edge_types: Record<string, { count: number; share: number | null }>
  edge_support: {
    inferred: number
    supported: number
    via_citation: number
    via_coupling: number
    unsupported: number
    unverifiable: number
    share: number | null
  }
  components: number
  years: { min: number | null; max: number | null; median: number | null; span: number | null }
  root: {
    id: string | null
    in_graph: boolean
    title?: string
    year?: number | null
    citation_count?: number | null
    citation_percentile?: number | null
    depth?: number
    characterization?: string
    reason?: string
  }
  problems: {
    isolated: PaperRef[]
    unsupported_edges: EdgeProblem[]
    layout_violations: EdgeProblem[]
  }
}

export interface GraphQuality extends IntrinsicResult {
  chat_id: string
  version: number
  cached: boolean
  computed_at?: string
}

export interface CanonicalPaper {
  s2_id: string | null
  arxiv_id: string | null
  doi: string | null
  title: string
  year: number | null
  citations: number | null
  node_id?: string
}

export interface BenchmarkResult {
  topic_id: string
  survey: { s2_id: string; title: string; year: number | null }
  cutoff_year: number | null
  metrics: MetricValues
  canonical_total: number
  found: CanonicalPaper[]
  missed: CanonicalPaper[]
  precision: {
    eligible: number
    cited: number
    uncited_papers: { id: string; title: string; year: number | null }[]
  }
  root_in_references: boolean
}

export interface ModelUsage {
  calls: number
  input_tokens: number
  output_tokens: number
  cache_read_tokens: number
  cache_write_tokens: number
  web_searches: number
  calls_without_usage: number
  sources: string[]
  cost_usd: number | null
}

export interface TopicResult {
  topic_id: string | null
  prompt: string | null
  status: 'ok' | 'error'
  error?: string
  chat_id?: string
  version?: number
  topic?: string
  mode?: string
  action?: string
  duration_s?: number
  cost_usd?: number
  stages?: { stage: string; label: string; t: number; duration_s: number }[]
  node_timings?: { node: string; duration_s: number }[]
  usage?: { total_usd: number; by_model: Record<string, ModelUsage>; untracked: string[] }
  intrinsic?: IntrinsicResult
  benchmark?: BenchmarkResult | null
}

export interface GitInfo {
  sha?: string | null
  short_sha?: string | null
  branch?: string | null
  dirty?: boolean
  subject?: string | null
}

export interface EvalRunSummary {
  id: string
  created_at: string
  kind: 'agent' | 'score_only'
  note: string | null
  git: GitInfo
  settings: Record<string, string | number>
  metrics_version: number
  topics: (string | null)[]
  status: 'ok' | 'partial' | 'error'
  aggregates: Record<string, number | null>
  cost: {
    total_usd: number
    by_model: Record<string, Partial<ModelUsage>>
    untracked: string[]
    price_note: string
  }
  duration_s: number
}

export interface EvalRun extends EvalRunSummary {
  results: TopicResult[]
}
