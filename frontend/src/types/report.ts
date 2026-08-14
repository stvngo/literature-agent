export interface ReportFigure {
  label: string
  key: string
  page: number
  width: number
  height: number
  caption: string
  /** Filled in per request — a signed URL expires, so it is never stored. */
  url: string | null
}

export interface PaperReport {
  paper_id: string
  title: string
  status: 'pending' | 'running' | 'ready' | 'error'
  markdown: string
  figures: ReportFigure[]
  model: string
  source: string
  text_method: string
  created_at: string
  error: string | null
}
