import { Component, type ErrorInfo, type ReactNode } from 'react'

interface Props {
  children: ReactNode
  onFallBackTo2D: () => void
}

interface State {
  error: Error | null
}

/**
 * The 3D view is a lazily-loaded chunk that needs WebGL, so it has two failure
 * modes a plain Suspense boundary cannot show: the dynamic import failing (most
 * often a stale tab after the dev server restarted, where the chunk URL it
 * remembers no longer exists) and WebGL being unavailable in the browser.
 * Without this, either one leaves an empty pane with no explanation.
 */
export class Graph3DBoundary extends Component<Props, State> {
  state: State = { error: null }

  static getDerivedStateFromError(error: Error): State {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('3D view failed to render:', error, info.componentStack)
  }

  render() {
    const { error } = this.state
    if (!error) return this.props.children

    const isStaleChunk =
      /dynamically imported module|Importing a module script failed|Failed to fetch/i.test(
        error.message,
      )

    return (
      <div className="graph-empty">
        <div className="graph-error">
          <h4>The 3D view couldn't load</h4>
          <p>
            {isStaleChunk
              ? 'This tab is running an outdated version of the app — usually because the dev server restarted while the page was open. Reloading fetches the current build.'
              : error.message}
          </p>
          <div className="actions">
            <button className="primary" onClick={() => window.location.reload()}>
              Reload the page
            </button>
            <button onClick={this.props.onFallBackTo2D}>Back to 2D</button>
          </div>
        </div>
      </div>
    )
  }
}

/** Cheap capability probe so we can explain a missing WebGL context up front. */
export function webglAvailable(): boolean {
  try {
    const canvas = document.createElement('canvas')
    return Boolean(
      canvas.getContext('webgl2') ||
        canvas.getContext('webgl') ||
        canvas.getContext('experimental-webgl'),
    )
  } catch {
    return false
  }
}
