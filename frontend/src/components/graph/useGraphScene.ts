import { useCallback, useMemo } from 'react'
import { useAppStore } from '../../store/useAppStore'
import { DIMMED, EDGE_COLORS, NODE_COLORS } from '../../palette'
import type { GraphEdge, PaperNode } from '../../types/graph'

export interface SceneNode extends PaperNode {
  x?: number
  y?: number
  z?: number
}

export interface SceneLink extends Omit<GraphEdge, 'source' | 'target'> {
  source: string | SceneNode
  target: string | SceneNode
}

export const MAX_LABEL = 32
export const LABEL_SIZE = 11 // screen pixels
export const DENSE_THRESHOLD = 24 // above this, label only the most-cited papers
export const TRANSPARENT = 'rgba(0,0,0,0)'

export const endpointId = (value: string | SceneNode) =>
  typeof value === 'string' ? value : value.id

export const shortLabel = (node: SceneNode) =>
  node.title.length > MAX_LABEL ? `${node.title.slice(0, MAX_LABEL - 1)}…` : node.title

/** Half the drawn label width — used as a collision radius when labels are shown. */
export const labelHalfWidth = (node: SceneNode) =>
  (shortLabel(node).length * LABEL_SIZE * 0.29) / 2 + 14

/**
 * A gentle, never-ending drift.
 *
 * Running the simulation forever isn't enough to keep the graph alive: once the
 * forces balance, every velocity decays to zero and the layout freezes into a
 * static picture. This nudges each node along its own slow sine wave so the
 * graph keeps breathing. The amplitude is deliberately tiny — enough to feel
 * live, small enough that nodes stay easy to hover and click.
 */
export function createDriftForce(amplitude = 0.05, in3d = false) {
  let nodes: SceneNode[] = []

  const force = () => {
    const t = performance.now() / 1000
    for (let i = 0; i < nodes.length; i++) {
      const node = nodes[i] as SceneNode & { vx?: number; vy?: number; vz?: number }
      const phase = i * 1.7
      node.vx = (node.vx ?? 0) + Math.sin(t * 0.55 + phase) * amplitude
      node.vy = (node.vy ?? 0) + Math.cos(t * 0.47 + phase * 1.3) * amplitude
      if (in3d) {
        node.vz = (node.vz ?? 0) + Math.sin(t * 0.41 + phase * 0.8) * amplitude
      }
    }
  }

  force.initialize = (suppliedNodes: SceneNode[]) => {
    nodes = suppliedNodes
  }

  return force
}

export interface Anchor {
  /** Lane position for 2D, where components sit side by side in a row. */
  x: number
  /** Ring position for 3D, which packs components far more compactly. */
  ringX: number
  ringZ: number
}

const ORIGIN: Anchor = { x: 0, ringX: 0, ringZ: 0 }

/**
 * Split the graph into connected components and give each one its own anchor
 * point to be pulled toward.
 *
 * Papers the agent found that cite nothing else in the graph form islands. With
 * a single shared centre they pile onto the same coordinates and tangle
 * together in 2D; in 3D, with nothing linking them, repulsion pushes them apart
 * without limit. Anchoring each component separately fixes both: islands sit in
 * their own lane, and none of them can drift away.
 */
function computeAnchors(
  nodes: SceneNode[],
  links: SceneLink[],
  dense: boolean,
): { anchors: Map<string, Anchor>; componentCount: number } {
  const anchors = new Map<string, Anchor>()
  if (!nodes.length) return { anchors, componentCount: 0 }

  const adjacency = new Map<string, string[]>()
  for (const node of nodes) adjacency.set(node.id, [])
  for (const link of links) {
    const a = endpointId(link.source)
    const b = endpointId(link.target)
    adjacency.get(a)?.push(b)
    adjacency.get(b)?.push(a)
  }

  const seen = new Set<string>()
  const components: string[][] = []
  for (const node of nodes) {
    if (seen.has(node.id)) continue
    const queue = [node.id]
    seen.add(node.id)
    const members: string[] = []
    while (queue.length) {
      const current = queue.pop() as string
      members.push(current)
      for (const neighbour of adjacency.get(current) ?? []) {
        if (!seen.has(neighbour)) {
          seen.add(neighbour)
          queue.push(neighbour)
        }
      }
    }
    components.push(members)
  }

  components.sort((a, b) => b.length - a.length)

  if (components.length === 1) {
    for (const id of components[0]) anchors.set(id, ORIGIN)
    return { anchors, componentCount: 1 }
  }

  /*
   * Lane width comes from the component's own shape rather than a guess from
   * its size. Rows are pinned by depth, so what a cluster actually needs
   * horizontally is set by its busiest level. Too wide and the fit zooms
   * everything down to specks; too narrow and neighbouring clusters overlap.
   */
  const depthOf = new Map(nodes.map((n) => [n.id, n.depth]))
  const spacing = dense ? 78 : 132

  const widths = components.map((members) => {
    const perLevel = new Map<number, number>()
    for (const id of members) {
      const depth = depthOf.get(id) ?? 0
      perLevel.set(depth, (perLevel.get(depth) ?? 0) + 1)
    }
    const busiest = Math.max(1, ...perLevel.values())
    return busiest * spacing + 40
  })
  const total = widths.reduce((sum, w) => sum + w, 0)
  const ringRadius = total / (2 * Math.PI)
  let cursor = -total / 2

  components.forEach((members, index) => {
    const width = widths[index]
    const centre = cursor + width / 2
    cursor += width
    const angle = (index / components.length) * Math.PI * 2
    const anchor: Anchor = {
      x: centre,
      ringX: Math.cos(angle) * ringRadius,
      ringZ: Math.sin(angle) * ringRadius,
    }
    for (const id of members) anchors.set(id, anchor)
  })

  return { anchors, componentCount: components.length }
}

/**
 * Everything the 2D and 3D views share: the cloned graph data, which nodes pass
 * the current filters, node sizing, and colours. Keeping it here means the two
 * renderers can never drift apart on what a paper looks like.
 */
export function useGraphScene() {
  const graph = useAppStore((s) => s.graph)
  const filters = useAppStore((s) => s.filters)

  // Fresh objects per version: the force engines mutate nodes with x/y/z.
  const data = useMemo(() => {
    if (!graph) return { nodes: [] as SceneNode[], links: [] as SceneLink[] }
    const ids = new Set(graph.nodes.map((n) => n.id))
    return {
      nodes: graph.nodes.map((node) => ({ ...node })) as SceneNode[],
      links: graph.edges
        .filter((edge) => ids.has(edge.source) && ids.has(edge.target))
        .map((edge) => ({ ...edge })) as SceneLink[],
    }
  }, [graph?.chat_id, graph?.version])

  const dense = data.nodes.length > DENSE_THRESHOLD

  const { anchors, componentCount } = useMemo(
    () => computeAnchors(data.nodes, data.links, dense),
    [data, dense],
  )

  const anchorFor = useCallback(
    (node: SceneNode): Anchor => anchors.get(node.id) ?? ORIGIN,
    [anchors],
  )

  /**
   * Large graphs can't show every label: spacing 50 titles apart forces the
   * camera so far out that nothing is readable. Above the threshold only the
   * most-cited papers stay labelled.
   */
  const alwaysLabelled = useMemo(() => {
    if (!dense) return new Set(data.nodes.map((n) => n.id))
    return new Set(
      [...data.nodes]
        .sort((a, b) => (b.citation_count ?? 0) - (a.citation_count ?? 0))
        .slice(0, 10)
        .map((n) => n.id),
    )
  }, [data.nodes, dense])

  const keyword = filters.keyword.trim().toLowerCase()

  const matchesFilters = useCallback(
    (node: SceneNode) => {
      if (!filters.characterizations.has(node.characterization)) return false
      if (!keyword) return true
      return (
        node.title.toLowerCase().includes(keyword) ||
        node.summary.toLowerCase().includes(keyword) ||
        node.keywords.some((k) => k.includes(keyword)) ||
        node.authors.some((a) => a.toLowerCase().includes(keyword))
      )
    },
    [filters.characterizations, keyword],
  )

  const nodeRadius = useCallback(
    (node: SceneNode) => {
      const base = 5 + Math.min(5, Math.log10((node.citation_count ?? 0) + 10) * 1.4)
      return node.id === graph?.root_id ? base + 3 : base
    },
    [graph?.root_id],
  )

  const nodeColor = useCallback(
    (node: SceneNode) =>
      matchesFilters(node) ? NODE_COLORS[node.characterization] : DIMMED,
    [matchesFilters],
  )

  const nodesById = useMemo(
    () => new Map(data.nodes.map((n) => [n.id, n])),
    [data.nodes],
  )

  const linkColor = useCallback(
    (link: SceneLink) => {
      if (!filters.edgeTypes.has(link.type)) return TRANSPARENT
      const source = nodesById.get(endpointId(link.source))
      const target = nodesById.get(endpointId(link.target))
      const active = source && target && matchesFilters(source) && matchesFilters(target)
      return active ? EDGE_COLORS[link.type] : DIMMED
    },
    [filters.edgeTypes, matchesFilters, nodesById],
  )

  return {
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
  }
}
