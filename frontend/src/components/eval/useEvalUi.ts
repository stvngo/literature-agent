import { create } from 'zustand'
import { evalApi } from '../../api/eval'
import type { MetricDef } from '../../types/eval'

/**
 * View state for the evaluation features. Kept out of useAppStore on purpose:
 * it is unrelated to chat runs and has no reason to share their store.
 */
interface EvalUi {
  /** The Evaluation page replaces the chat/graph area while open. */
  pageOpen: boolean
  /** The quality panel floating over the graph. */
  qualityOpen: boolean
  definitions: Record<string, MetricDef> | null
  setPageOpen: (open: boolean) => void
  setQualityOpen: (open: boolean) => void
  loadDefinitions: () => Promise<void>
}

export const useEvalUi = create<EvalUi>((set, get) => ({
  pageOpen: false,
  qualityOpen: false,
  definitions: null,
  setPageOpen: (pageOpen) => set({ pageOpen }),
  setQualityOpen: (qualityOpen) => set({ qualityOpen }),
  loadDefinitions: async () => {
    if (get().definitions) return
    const response = await evalApi.metrics()
    set({ definitions: Object.fromEntries(response.metrics.map((m) => [m.id, m])) })
  },
}))
