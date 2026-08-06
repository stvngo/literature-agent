/**
 * Minimal types for d3-force-3d, which ships no declarations of its own.
 *
 * Only the forces the 3D view installs are declared. These are the 3-dimensional
 * counterparts of the d3-force equivalents — they write vz as well as vx/vy,
 * which is what keeps the 3D layout from collapsing onto a plane.
 */
declare module 'd3-force-3d' {
  interface Force3D<N> {
    (alpha?: number): void
    initialize?: (nodes: N[], ...rest: unknown[]) => void
  }

  export interface ManyBodyForce3D<N> extends Force3D<N> {
    strength(strength: number | ((node: N, i: number, nodes: N[]) => number)): this
    distanceMin(distance: number): this
    distanceMax(distance: number): this
    theta(theta: number): this
  }

  export interface CollideForce3D<N> extends Force3D<N> {
    radius(radius: number | ((node: N, i: number, nodes: N[]) => number)): this
    strength(strength: number): this
    iterations(iterations: number): this
  }

  export interface PositionForce3D<N> extends Force3D<N> {
    x?(x: number | ((node: N, i: number, nodes: N[]) => number)): this
    z?(z: number | ((node: N, i: number, nodes: N[]) => number)): this
    strength(strength: number | ((node: N, i: number, nodes: N[]) => number)): this
  }

  export function forceManyBody<N = unknown>(): ManyBodyForce3D<N>
  export function forceCollide<N = unknown>(radius?: number): CollideForce3D<N>
  export function forceX<N = unknown>(
    x?: number | ((node: N, i: number, nodes: N[]) => number),
  ): PositionForce3D<N>
  export function forceZ<N = unknown>(
    z?: number | ((node: N, i: number, nodes: N[]) => number),
  ): PositionForce3D<N>
}
