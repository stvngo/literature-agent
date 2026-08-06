import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import ForceGraph3D, { type ForceGraphMethods } from 'react-force-graph-3d'
// Must come from d3-force-3d, not d3-force: the 2D implementations only ever
// write vx/vy, so installing one here leaves nothing pushing nodes apart along
// z and the whole graph collapses onto a plane.
import { forceCollide, forceManyBody, forceX, forceZ } from 'd3-force-3d'
import SpriteText from 'three-spritetext'
import { Object3D } from 'three'
import { useAppStore } from '../../store/useAppStore'
import { ROOT_RING } from '../../palette'
import { NodeHoverCard } from './NodeHoverCard'
import {
  createDriftForce,
  shortLabel,
  useGraphScene,
  type SceneLink,
  type SceneNode,
} from './useGraphScene'

/**
 * The 3D view of the same graph. It shares data, filters and colours with the 2D
 * view via useGraphScene, and keeps `dagMode: 'td'` so the vertical axis still
 * reads as "foundational at the top" — the two extra dimensions just give dense
 * citation graphs somewhere to spread out instead of overlapping.
 *
 * Loaded lazily: three.js is a large dependency and users who never open 3D
 * should not download it.
 */
interface Props {
  /** False while the 2D view is showing; the scene stays mounted but parked. */
  active: boolean
}

export function Graph3DView({ active }: Props) {
  const selectNode = useAppStore((s) => s.selectNode)
  const selectedNodeId = useAppStore((s) => s.selectedNodeId)
  const { graph, data, dense, alwaysLabelled, matchesFilters, nodeRadius, nodeColor, linkColor, anchorFor } =
    useGraphScene()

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
   * Swapping graphs (switching chat, or a new version arriving) rebuilds the
   * renderer's layout in place, and its render loop can tick during that window
   * while the layout is momentarily undefined — which throws and leaves the
   * scene blank. Parking the engine over the swap avoids that path entirely,
   * since a stopped engine never calls tick.
   */
  const [settling, setSettling] = useState(true)
  useEffect(() => {
    setSettling(true)
    const timer = setTimeout(() => setSettling(false), 400)
    return () => clearTimeout(timer)
  }, [data])

  useEffect(() => {
    const fg = graphRef.current
    if (!fg || !data.nodes.length || settling) return
    // Repulsion needs a range limit: without one, components that share no
    // links keep pushing each other away indefinitely and the islands end up
    // drifting off into the distance.
    fg.d3Force(
      'charge',
      forceManyBody<SceneNode>()
        .strength(dense ? -160 : -220)
        .distanceMax(dense ? 320 : 260),
    )
    fg.d3Force('link')?.distance(dense ? 46 : 40)
    // Anchoring to the component's own point both bounds the spread and keeps
    // separate islands in separate places.
    fg.d3Force(
      'x',
      forceX<SceneNode>((node) => anchorFor(node).ringX).strength(0.07),
    )
    fg.d3Force(
      'z',
      forceZ<SceneNode>((node) => anchorFor(node).ringZ).strength(0.07),
    )
    fg.d3Force(
      'collide',
      forceCollide<SceneNode>()
        .radius((node) => nodeRadius(node) + 6)
        .iterations(2),
    )
    fg.d3Force('drift', createDriftForce(0.045, true))
    fg.d3ReheatSimulation()
    const timer = setTimeout(() => fg.zoomToFit(700, 130), 300)
    return () => clearTimeout(timer)
  }, [data, dense, nodeRadius, settling, anchorFor])

  // Coming back from 2D: restart the engine that was parked on the way out.
  useEffect(() => {
    if (active) graphRef.current?.d3ReheatSimulation()
  }, [active])

  const labelFor = useCallback(
    (node: SceneNode): Object3D => {
      const isRoot = node.id === graph?.root_id
      // The accessor must return an Object3D, so unlabelled nodes get an empty
      // one — with nodeThreeObjectExtend that adds nothing to the sphere.
      if (!isRoot && !alwaysLabelled.has(node.id) && node.id !== selectedNodeId) {
        return new Object3D()
      }

      const sprite = new SpriteText(
        isRoot ? `★ START HERE\n${shortLabel(node)}` : shortLabel(node),
      )
      sprite.color = matchesFilters(node) ? (isRoot ? ROOT_RING : '#374151') : '#cbd5e1'
      sprite.textHeight = isRoot ? 5 : 4
      sprite.fontWeight = isRoot ? '700' : '400'
      sprite.backgroundColor = 'rgba(255,255,255,0.72)'
      sprite.padding = 1.5
      sprite.borderRadius = 2
      // Sit the label below the sphere instead of inside it.
      sprite.position.set(0, -(nodeRadius(node) + 5), 0)
      return sprite
    },
    [alwaysLabelled, graph?.root_id, matchesFilters, nodeRadius, selectedNodeId],
  )

  // Volume-based sizing, so the sphere radius tracks the 2D circle radius.
  const nodeVal = useMemo(
    () => (node: SceneNode) => Math.pow(nodeRadius(node) / 4, 3),
    [nodeRadius],
  )

  return (
    <div className="graph-canvas" ref={containerRef}>
      <ForceGraph3D<SceneNode, SceneLink>
        ref={graphRef}
        width={size.width}
        height={size.height}
        graphData={data}
        backgroundColor="#ffffff"
        showNavInfo={false}
        controlType="orbit"
        // Every drag orbits the camera. Node dragging is off here both because
        // rotating is the point of the 3D view and because dragging a node in
        // dag mode throws inside the library's drag controls.
        enableNodeDrag={false}
        dagMode="td"
        dagLevelDistance={dense ? 34 : 30}
        onDagError={() => undefined}
        // Same treatment as 2D: pre-settle, then never freeze.
        warmupTicks={220}
        // Parked while hidden (an off-screen canvas shouldn't burn frames) and
        // while a new graph is being swapped in.
        cooldownTicks={active && !settling ? Infinity : 0}
        cooldownTime={active && !settling ? Infinity : 0}
        d3AlphaDecay={0}
        d3AlphaMin={0}
        d3VelocityDecay={0.6}
        nodeRelSize={4}
        nodeVal={nodeVal}
        nodeColor={nodeColor}
        nodeOpacity={0.95}
        nodeResolution={16}
        nodeThreeObject={labelFor}
        nodeThreeObjectExtend
        linkColor={linkColor}
        linkOpacity={0.5}
        linkWidth={(link) => 0.3 + link.weight * 0.7}
        linkDirectionalArrowLength={2.5}
        linkDirectionalArrowRelPos={1}
        linkDirectionalArrowColor={linkColor}
        onNodeHover={(node) => {
          if (!node) {
            setHovered(null)
            return
          }
          const coords = graphRef.current?.graph2ScreenCoords(
            node.x ?? 0,
            node.y ?? 0,
            node.z ?? 0,
          )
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
