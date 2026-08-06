import { useAppStore } from '../../store/useAppStore'

const CHANGE_LABELS: Record<string, string> = {
  initial: 'built',
  expand: 'expanded',
  partial_update: 'refocused',
  rebuild: 'rebuilt',
}

export function VersionSelector() {
  const { versions, viewingVersion, graph, loadVersion } = useAppStore()
  if (!graph) return null

  return (
    <div className="panel version-bar" style={{ marginLeft: 'auto' }}>
      <strong style={{ color: 'var(--text)', fontWeight: 600 }}>{graph.topic}</strong>
      <span>
        {graph.stats.node_count} papers · {graph.stats.edge_count} links
      </span>
      {versions.length > 1 && (
        <select
          value={viewingVersion ?? graph.version}
          onChange={(event) => void loadVersion(Number(event.target.value))}
        >
          {versions.map((version) => (
            <option key={version.version} value={version.version}>
              v{version.version} ({CHANGE_LABELS[version.change_type] ?? version.change_type})
            </option>
          ))}
        </select>
      )}
    </div>
  )
}
