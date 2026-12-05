import { useEvalUi } from './useEvalUi'

/** Sidebar entry point for the Evaluation page. */
export function EvalNavButton() {
  const open = useEvalUi((s) => s.pageOpen)
  const setOpen = useEvalUi((s) => s.setPageOpen)
  return (
    <button
      className={`eval-nav ${open ? 'active' : ''}`}
      onClick={() => setOpen(!open)}
      title="Graph-quality evaluation runs and how each metric is measured"
    >
      Evaluation
    </button>
  )
}
