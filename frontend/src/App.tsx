import { useAppStore } from './store/useAppStore'
import { UsernameGate } from './components/auth/UsernameGate'
import { ChatList } from './components/sidebar/ChatList'
import { ChatPanel } from './components/chat/ChatPanel'
import { GraphPane } from './components/graph/GraphPane'

export default function App() {
  const username = useAppStore((s) => s.username)
  const graph = useAppStore((s) => s.graph)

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
    </div>
  )
}
