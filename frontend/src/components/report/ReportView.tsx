import { useMemo } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { useAppStore } from '../../store/useAppStore'
import type { PaperReport } from '../../types/report'

/**
 * A report is a 2–3 page document, so it gets a wide overlay rather than the
 * 400px paper drawer.
 *
 * Figures are substituted at render time. The model emits `[[FIGURE:Figure 2]]`
 * placeholders and chooses where they go; the URL is resolved here, so a signed
 * URL's expiry never bakes itself into stored content.
 */
const PLACEHOLDER = /\[\[FIGURE:\s*([^\]]+?)\s*\]\]/g

function withFigures(report: PaperReport): string {
  return report.markdown.replace(PLACEHOLDER, (_match, label: string) => {
    const figure = report.figures.find((f) => f.label === label)
    if (!figure?.url) return ''
    const alt = `${figure.label}${figure.caption ? ` — ${figure.caption}` : ''}`
    return `![${alt.replace(/[[\]]/g, '')}](${figure.url})`
  })
}

export function ReportView() {
  const openReportId = useAppStore((s) => s.openReportId)
  const reports = useAppStore((s) => s.reports)
  const scanning = useAppStore((s) => s.scanning)
  const closeReport = useAppStore((s) => s.closeReport)

  const report = openReportId ? reports[openReportId] : undefined
  const live = scanning && scanning.paperId === openReportId ? scanning : null

  const body = useMemo(() => (report ? withFigures(report) : ''), [report])

  if (!openReportId) return null

  return (
    <div className="report-overlay" onClick={closeReport}>
      <article className="report" onClick={(event) => event.stopPropagation()}>
        <header>
          <div>
            <h2>{report?.title || live?.paperId || 'Deep scan'}</h2>
            {report?.status === 'ready' && (
              <div className="report-meta">
                {report.figures.length} figure{report.figures.length === 1 ? '' : 's'}
                {' · '}text via {report.text_method}
                {' · '}
                {report.model}
              </div>
            )}
          </div>
          <button className="ghost close" onClick={closeReport} aria-label="Close">
            ×
          </button>
        </header>

        <div className="report-body">
          {live ? (
            <>
              <div className="status-line">
                <span className="spinner" />
                <span>{live.label}</span>
              </div>
              {/* Streamed text is shown raw: figures are substituted only once
                  the finished report has been saved with its figure keys. */}
              {live.partial && <pre className="report-stream">{live.partial}</pre>}
            </>
          ) : report?.status === 'ready' ? (
            <Markdown remarkPlugins={[remarkGfm]}>{body}</Markdown>
          ) : report?.status === 'error' ? (
            <p className="report-error">{report.error}</p>
          ) : (
            <p className="report-error">No report for this paper yet.</p>
          )}
        </div>
      </article>
    </div>
  )
}
