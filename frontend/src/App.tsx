import { Suspense, lazy } from 'react'
import { useAppStore } from './store/useAppStore'
import { UsernameGate } from './components/auth/UsernameGate'
import { ChatList } from './components/sidebar/ChatList'
import { ChatPanel } from './components/chat/ChatPanel'
import { GraphPane } from './components/graph/GraphPane'

// The Markdown renderer is only needed once a report is opened, which most
// sessions never do.
const ReportView = lazy(() =>
  import('./components/report/ReportView').then((m) => ({ default: m.ReportView })),
)

export default function App() {
  const username = useAppStore((s) => s.username)
  const graph = useAppStore((s) => s.graph)
  const openReportId = useAppStore((s) => s.openReportId)

  if (!username) return <UsernameGate />

  // Chat-first until a graph exists; then the graph takes the main area and the
  // chat moves into a sidebar.
  const graphMode = Boolean(graph)

  return (
    <div className="app">
      <ChatList />
      <main className={`main ${graphMode ? 'graph-mode' : 'chat-mode'}`}>
        {graphMode && <GraphPane />}
        <ChatPanel />
      </main>
      {/* Above everything: a report is a document, not a panel. */}
      {openReportId && (
        <Suspense fallback={null}>
          <ReportView />
        </Suspense>
      )}
    </div>
  )
}
