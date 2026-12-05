import { Suspense, lazy, useEffect, useMemo, useState } from 'react'
import { useAppStore } from '../../store/useAppStore'
import { GraphView } from './GraphView'
import { GraphFilters } from './GraphFilters'
import { Graph3DBoundary, webglAvailable } from './Graph3DBoundary'
import { PaperPanel } from './PaperPanel'
import { VersionSelector } from './VersionSelector'
import { QualityButton, QualityPanel } from '../eval/QualityPanel'
import { useEvalUi } from '../eval/useEvalUi'

// three.js is heavy; users who stay in 2D never download it.
const Graph3DView = lazy(() =>
  import('./Graph3DView').then((m) => ({ default: m.Graph3DView })),
)

export function GraphPane() {
  const graph = useAppStore((s) => s.graph)
  const dimension = useAppStore((s) => s.dimension)
  const setDimension = useAppStore((s) => s.setDimension)
  const selectedNodeId = useAppStore((s) => s.selectedNodeId)
  const selectNode = useAppStore((s) => s.selectNode)
  const hasWebgl = useMemo(webglAvailable, [])
  const qualityOpen = useEvalUi((s) => s.qualityOpen)

  // three.js only loads once 3D is opened for the first time; after that the
  // scene stays mounted so switching back is instant and keeps the camera.
  const [mounted3d, setMounted3d] = useState(dimension === '3d')
  useEffect(() => {
    if (dimension === '3d') setMounted3d(true)
  }, [dimension])

  if (!graph) {
    return <div className="graph-empty">No graph yet — ask the agent for a topic.</div>
  }

  return (
    <div className="graph-view">
      <div className="graph-toolbar">
        <GraphFilters />
        <div className="toolbar-right">
          <div className="dim-toggle" role="group" aria-label="Graph dimension">
            <button
              className={dimension === '2d' ? 'active' : ''}
              onClick={() => setDimension('2d')}
            >
              2D
            </button>
            <button
              className={dimension === '3d' ? 'active' : ''}
              onClick={() => setDimension('3d')}
            >
              3D
            </button>
          </div>
          <VersionSelector />
          <QualityButton />
        </div>
      </div>

      {qualityOpen && <QualityPanel />}

      {/*
        Both scenes stay mounted once opened, hidden with CSS rather than
        unmounted: remounting the 3D view races the library's own start-up (its
        render loop can tick before the layout exists) and it also throws away
        the camera angle the user set. The hidden one has its engine parked.
      */}
      <div className={dimension === '2d' ? 'layer' : 'layer hidden'}>
        <GraphView active={dimension === '2d'} />
      </div>

      {hasWebgl && mounted3d && (
        <div className={dimension === '3d' ? 'layer' : 'layer hidden'}>
          <Graph3DBoundary onFallBackTo2D={() => setDimension('2d')}>
            <Suspense fallback={<div className="graph-empty">Loading the 3D view…</div>}>
              <Graph3DView active={dimension === '3d'} />
            </Suspense>
          </Graph3DBoundary>
        </div>
      )}

      {dimension === '3d' && !hasWebgl && (
        <div className="graph-empty">
          <div className="graph-error">
            <h4>3D needs WebGL</h4>
            <p>
              This browser has no WebGL context available. It is usually switched
              back on by enabling hardware acceleration in the browser's settings.
            </p>
            <div className="actions">
              <button onClick={() => setDimension('2d')}>Back to 2D</button>
            </div>
          </div>
        </div>
      )}

      {selectedNodeId && (
        <PaperPanel
          node={graph.nodes.find((n) => n.id === selectedNodeId) ?? null}
          isRoot={selectedNodeId === graph.root_id}
          rootReason={graph.root_reason}
          neighbours={graph.edges.filter(
            (e) => e.source === selectedNodeId || e.target === selectedNodeId,
          )}
          allNodes={graph.nodes}
          onClose={() => selectNode(null)}
        />
      )}
    </div>
  )
}
