import { useState, type FormEvent } from 'react'
import { useAppStore } from '../../store/useAppStore'

export function UsernameGate() {
  const login = useAppStore((s) => s.login)
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    const trimmed = name.trim()
    if (!trimmed) return
    setBusy(true)
    try {
      await login(trimmed)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not sign in')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="gate">
      <form onSubmit={submit}>
        <h1>Literature Agent</h1>
        <p>Map any research topic into a graph of papers worth reading.</p>
        <input
          autoFocus
          placeholder="Your name"
          value={name}
          onChange={(e) => setName(e.target.value)}
        />
        <button className="primary" type="submit" disabled={busy || !name.trim()}>
          {busy ? 'Signing in…' : 'Continue'}
        </button>
        {error && <p style={{ color: 'var(--danger)', marginTop: 12 }}>{error}</p>}
      </form>
    </div>
  )
}
