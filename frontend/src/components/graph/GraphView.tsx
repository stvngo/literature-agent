import { useCallback, useEffect, useRef, useState } from 'react'
import ForceGraph2D, { type ForceGraphMethods } from 'react-force-graph-2d'
import { forceCollide, forceManyBody, forceX } from 'd3-force'
import { useAppStore } from '../../store/useAppStore'
import { ROOT_RING } from '../../palette'
import { NodeHoverCard } from './NodeHoverCard'
import {
  createDriftForce,
  LABEL_SIZE,
  labelHalfWidth,
  shortLabel,
  useGraphScene,
  type SceneLink,
  type SceneNode,
} from './useGraphScene'

interface Props {
  /** False while the 3D view is showing; the scene stays mounted but parked. */
  active: boolean
}

export function GraphView({ active }: Props) {
  const selectNode = useAppStore((s) => s.selectNode)
  const selectedNodeId = useAppStore((s) => s.selectedNodeId)
  const {
    graph,
    data,
    dense,
    alwaysLabelled,
    matchesFilters,
    nodeRadius,
    nodeColor,
    linkColor,
    anchorFor,
    componentCount,
  } = useGraphScene()

  const containerRef = useRef<HTMLDivElement>(null)
  const graphRef = useRef<ForceGraphMethods<SceneNode, SceneLink> | undefined>(undefined)
  const [size, setSize] = useState({ width: 800, height: 600 })
  const [hovered, setHovered] = useState<{ node: SceneNode; x: number; y: number } | null>(
    null,
  )

  useEffect(() => {
    const element = containerRef.current
    if (!element) return
    const observer = new ResizeObserver(([entry]) => {
      setSize({ width: entry.contentRect.width, height: entry.contentRect.height })
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  /**
   * dagMode pins each node's row, so only horizontal spread is left to the
   * simulation, and the stock forces are far too weak for it — citation chains
   * collapse into a single column. Repulsion spreads the rows; the collision
   * radius is what actually guarantees papers never overlap.
   */
  useEffect(() => {
    const fg = graphRef.current
    if (!fg || !data.nodes.length) return

    fg.d3Force(
      'charge',
      // Short range on dense graphs, or loosely-connected papers get flung so
      // far out that fitting them all zooms the rest into illegibility.
      forceManyBody().strength(dense ? -420 : -600).distanceMax(dense ? 420 : 700),
    )
    fg.d3Force(
      'collide',
      forceCollide<SceneNode>()
        // Reserve room for the label only when the label is actually drawn.
        .radius((node) =>
          dense ? nodeRadius(node) + 22 : labelHalfWidth(node) + 14,
        )
        .iterations(4),
    )
    // Each disconnected component is pulled to its own lane rather than all of
    // them to x=0, which is what stopped islands from tangling together.
    fg.d3Force(
      'x',
      forceX<SceneNode>((node) => anchorFor(node).x).strength(
        componentCount > 1 ? 0.14 : 0.05,
      ),
    )
    fg.d3Force('link')?.distance(dense ? 60 : 50).strength(dense ? 0.25 : 0.5)
    fg.d3Force('drift', createDriftForce(0.055))
    fg.d3ReheatSimulation()

    // warmupTicks lays the graph out before the first paint, so this fit is
    // already accurate and the user never sees the layout shuffling itself.
    // The padding keeps the topmost papers clear of the floating toolbar.
    const timer = setTimeout(() => fg.zoomToFit(600, 105), 250)
    return () => clearTimeout(timer)
  }, [data, dense, nodeRadius, anchorFor, componentCount])

  // Restart the engine that was parked while the other view was showing, and
  // re-fit in case the pane changed size while hidden.
  useEffect(() => {
    if (!active) return
    const fg = graphRef.current
    fg?.d3ReheatSimulation()
    const timer = setTimeout(() => fg?.zoomToFit(400, 105), 120)
    return () => clearTimeout(timer)
  }, [active])

  const drawNode = useCallback(
    (node: SceneNode, ctx: CanvasRenderingContext2D, scale: number) => {
      const visible = matchesFilters(node)
      const radius = nodeRadius(node)
      const isRoot = node.id === graph?.root_id

      ctx.beginPath()
      ctx.arc(node.x ?? 0, node.y ?? 0, radius, 0, 2 * Math.PI)
      ctx.fillStyle = nodeColor(node)
      ctx.fill()

      if (node.id === selectedNodeId) {
        ctx.strokeStyle = '#111827'
        ctx.lineWidth = 2 / scale
        ctx.stroke()
      }

      if (isRoot) {
        ctx.beginPath()
        ctx.arc(node.x ?? 0, node.y ?? 0, radius + 3.5, 0, 2 * Math.PI)
        ctx.strokeStyle = visible ? ROOT_RING : '#e2e8f0'
        ctx.lineWidth = 2 / scale
        ctx.stroke()
      }

      // Always label the root and the selection, the notable papers at normal
      // zoom, and everything once the user zooms in.
      const showLabel =
        isRoot ||
        node.id === selectedNodeId ||
        scale > 1.6 ||
        (scale > 0.55 && alwaysLabelled.has(node.id))
      if (!showLabel) return

      // Divide by scale so labels stay a constant size on screen rather than
      // growing to fill the viewport as the user zooms in.
      const fontSize = LABEL_SIZE / scale
      ctx.textAlign = 'center'
      ctx.textBaseline = 'top'
      let offset = radius + 3 / scale

      if (isRoot) {
        ctx.font = `700 ${fontSize}px Inter, sans-serif`
        ctx.fillStyle = visible ? ROOT_RING : '#cbd5e1'
        ctx.fillText('★ START HERE', node.x ?? 0, (node.y ?? 0) + offset)
        offset += fontSize + 1 / scale
      }

      ctx.font = `${node.id === selectedNodeId ? '600 ' : ''}${fontSize}px Inter, sans-serif`
      ctx.fillStyle = visible ? '#374151' : '#cbd5e1'
      ctx.fillText(shortLabel(node), node.x ?? 0, (node.y ?? 0) + offset)
    },
    [alwaysLabelled, graph?.root_id, matchesFilters, nodeColor, nodeRadius, selectedNodeId],
  )

  return (
    <div className="graph-canvas" ref={containerRef}>
      <ForceGraph2D<SceneNode, SceneLink>
        ref={graphRef}
        width={size.width}
        height={size.height}
        graphData={data}
        backgroundColor="#ffffff"
        dagMode="td"
        dagLevelDistance={dense ? 70 : 60}
        onDagError={() => undefined}
        // Settle the layout before the first frame, then keep the simulation
        // running forever so the graph stays live under the cursor instead of
        // freezing into a static picture.
        warmupTicks={260}
        // Parked while hidden so an off-screen canvas isn't burning frames.
        cooldownTicks={active ? Infinity : 0}
        cooldownTime={active ? Infinity : 0}
        d3AlphaDecay={0}
        d3AlphaMin={0}
        d3VelocityDecay={0.62}
        nodeRelSize={5}
        nodeCanvasObject={drawNode}
        nodePointerAreaPaint={(node, color, ctx) => {
          ctx.beginPath()
          ctx.arc(node.x ?? 0, node.y ?? 0, nodeRadius(node) + 3, 0, 2 * Math.PI)
          ctx.fillStyle = color
          ctx.fill()
        }}
        linkColor={linkColor}
        linkWidth={(link) => 0.6 + link.weight * 1.4}
        linkDirectionalArrowLength={4}
        linkDirectionalArrowRelPos={1}
        linkDirectionalArrowColor={linkColor}
        onNodeHover={(node) => {
          if (!node) {
            setHovered(null)
            return
          }
          const coords = graphRef.current?.graph2ScreenCoords(node.x ?? 0, node.y ?? 0)
          setHovered({ node, x: coords?.x ?? 0, y: coords?.y ?? 0 })
        }}
        onNodeClick={(node) => selectNode(node.id)}
        onBackgroundClick={() => selectNode(null)}
      />

      {hovered && !selectedNodeId && (
        <NodeHoverCard
          node={hovered.node}
          x={hovered.x}
          y={hovered.y}
          isRoot={hovered.node.id === graph?.root_id}
          container={size}
        />
      )}
    </div>
  )
}
