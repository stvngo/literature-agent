import { create, type StoreApi } from 'zustand'
import { api } from '../api/client'
import {
  attachAgentRun,
  getRunStatus,
  streamAgentRun,
  type ProgressPayload,
  type StreamHandlers,
} from '../api/agentStream'
import { streamScan } from '../api/reportStream'
import type { AttachmentMeta, Chat, ChatMessage, ChatSummary } from '../types/chat'
import type { Characterization, EdgeType, GraphVersion, GraphVersionMeta, PaperNode } from '../types/graph'
import type { PaperReport } from '../types/report'

const USERNAME_KEY = 'literature-agent:username'
/** Remembered so a reload reopens the chat — and reattaches to its run. */
const ACTIVE_CHAT_KEY = 'literature-agent:active-chat'

export interface Filters {
  edgeTypes: Set<EdgeType>
  characterizations: Set<Characterization>
  keyword: string
}

const ALL_EDGE_TYPES: EdgeType[] = ['citation', 'similarity', 'topic', 'temporal']
const ALL_CHARACTERIZATIONS: Characterization[] = [
  'foundational',
  'survey',
  'recent_advance',
  'different_method',
  'similar_idea',
  'application',
  'benchmark',
]

interface Streaming {
  active: boolean
  label: string
  stage: string
  done: number | null
  total: number | null
  stages: string[]
  partialReply: string
}

const IDLE: Streaming = {
  active: false,
  label: '',
  stage: '',
  done: null,
  total: null,
  stages: [],
  partialReply: '',
}

interface Scanning {
  paperId: string
  label: string
  /** The report as it streams in, so the overlay can be read while it writes. */
  partial: string
}

export type Dimension = '2d' | '3d'

const DIMENSION_KEY = 'literature-agent:dimension'

interface AppState {
  username: string | null
  dimension: Dimension
  chats: ChatSummary[]
  activeChatId: string | null
  messages: ChatMessage[]
  graph: GraphVersion | null
  attachments: AttachmentMeta[]
  uploading: string[]
  versions: GraphVersionMeta[]
  viewingVersion: number | null
  streaming: Streaming
  error: string | null
  selectedNodeId: string | null
  filters: Filters
  /** Keyed on paper id, not on a graph node: nodes are re-created by every
   *  expand or rebuild, and a scan done in one chat is valid in all of them.
   *  `null` means "checked, none exists" — undefined means "not checked". */
  reports: Record<string, PaperReport | null>
  scanning: Scanning | null
  openReportId: string | null

  login: (username: string) => Promise<void>
  logout: () => void
  refreshChats: () => Promise<void>
  newChat: () => Promise<void>
  openChat: (chatId: string) => Promise<void>
  removeChat: (chatId: string) => Promise<void>
  sendMessage: (content: string) => Promise<void>
  attachFiles: (files: File[]) => Promise<void>
  attachPastedText: (text: string) => Promise<void>
  removeAttachment: (id: string) => Promise<void>
  loadVersion: (version: number) => Promise<void>
  setDimension: (dimension: Dimension) => void
  selectNode: (nodeId: string | null) => void
  toggleEdgeType: (type: EdgeType) => void
  toggleCharacterization: (value: Characterization) => void
  setKeyword: (keyword: string) => void
  resetFilters: () => void
  loadReport: (paperId: string) => Promise<void>
  scanPaper: (node: PaperNode, force?: boolean) => Promise<void>
  openReport: (paperId: string) => void
  closeReport: () => void
  dismissError: () => void
}

type SetState = StoreApi<AppState>['setState']
type GetState = StoreApi<AppState>['getState']

function rememberChat(chatId: string | null) {
  if (chatId) localStorage.setItem(ACTIVE_CHAT_KEY, chatId)
  else localStorage.removeItem(ACTIVE_CHAT_KEY)
}

/** The one stream currently driving the streaming UI. Switching chats stops
 *  following it; the run itself carries on server-side. */
let follower: AbortController | null = null

function stopFollowing() {
  follower?.abort()
  follower = null
}

/**
 * Drive the streaming UI from a run's events, whether the run was just started
 * (`sendMessage`) or is being reattached to (`openChat`). The run persists its
 * own reply, so every ending — done, failed, or lost — just reloads the chat.
 */
async function followRun(
  chatId: string,
  set: SetState,
  get: GetState,
  open: (handlers: StreamHandlers, signal: AbortSignal) => Promise<void>,
) {
  stopFollowing()
  const controller = new AbortController()
  follower = controller
  const current = () => !controller.signal.aborted && get().activeChatId === chatId
  let readyVersion: number | null = null

  const finish = async () => {
    if (!current()) return
    set({ streaming: IDLE })
    try {
      const chat = await api.getChat(chatId)
      if (get().activeChatId !== chatId) return
      set({ messages: chat.messages })
      if (readyVersion !== null) {
        const [graph, versions] = await Promise.all([
          api.getGraph(chatId),
          api.listGraphVersions(chatId),
        ])
        set({ graph, versions, viewingVersion: graph.version })
      }
      await get().refreshChats()
    } catch {
      // Server unreachable, or no graph after all (a lost run that never got
      // that far). The next openChat shows whatever was saved.
    }
  }

  await open(
    {
      onProgress: (payload: ProgressPayload) => {
        if (!current()) return
        set((state) => ({
          streaming: {
            ...state.streaming,
            active: true,
            stage: payload.stage,
            label: payload.label,
            done: payload.done,
            total: payload.total,
            stages: [...state.streaming.stages, payload.label],
          },
        }))
      },

      onToken: (text) => {
        if (!current()) return
        set((state) => ({
          streaming: {
            ...state.streaming,
            partialReply: state.streaming.partialReply + text,
          },
        }))
      },

      onGraphReady: ({ version }) => {
        readyVersion = version
        if (!current()) return
        set((state) => ({
          streaming: { ...state.streaming, label: 'Graph ready — rendering…' },
        }))
      },

      onDone: () => void finish(),

      onError: (message) => {
        if (!current()) return
        set({ error: message })
        // A failed run saves a reply saying so; reloading the chat shows it.
        void finish()
      },

      onReconnecting: () => {
        if (!current()) return
        set((state) => ({ streaming: { ...state.streaming, label: 'Reconnecting…' } }))
      },

      onLost: () => {
        // We can't know whether a graph landed, so look.
        readyVersion = readyVersion ?? 0
        void finish()
      },
    },
    controller.signal,
  )
  if (follower === controller) follower = null
}

/** If the chat has a run in progress, pick it up from the start of its log. */
async function resumeRun(chatId: string, set: SetState, get: GetState) {
  const status = await getRunStatus(chatId).catch(() => null)
  if (!status || status.state !== 'running' || !status.attachable) return
  if (get().activeChatId !== chatId) return
  set({ streaming: { ...IDLE, active: true, label: 'Reconnecting…' } })
  await followRun(chatId, set, get, (handlers, signal) =>
    attachAgentRun(chatId, 0, status.run_id, handlers, signal),
  )
}

export const useAppStore = create<AppState>((set, get) => ({
  username: localStorage.getItem(USERNAME_KEY),
  dimension: (localStorage.getItem(DIMENSION_KEY) as Dimension) || '2d',
  chats: [],
  activeChatId: null,
  messages: [],
  graph: null,
  attachments: [],
  uploading: [],
  versions: [],
  viewingVersion: null,
  streaming: IDLE,
  error: null,
  selectedNodeId: null,
  filters: {
    edgeTypes: new Set(ALL_EDGE_TYPES),
    characterizations: new Set(ALL_CHARACTERIZATIONS),
    keyword: '',
  },
  reports: {},
  scanning: null,
  openReportId: null,

  login: async (username) => {
    await api.login(username)
    localStorage.setItem(USERNAME_KEY, username)
    set({ username })
    await get().refreshChats()
  },

  logout: () => {
    stopFollowing()
    rememberChat(null)
    localStorage.removeItem(USERNAME_KEY)
    set({
      username: null,
      chats: [],
      activeChatId: null,
      messages: [],
      graph: null,
      attachments: [],
      versions: [],
    })
  },

  refreshChats: async () => {
    const { username } = get()
    if (!username) return
    set({ chats: await api.listChats(username) })
  },

  newChat: async () => {
    const { username } = get()
    if (!username) return
    const chat = await api.createChat(username)
    stopFollowing()
    rememberChat(chat.id)
    set({
      activeChatId: chat.id,
      streaming: IDLE,
      messages: [],
      graph: null,
      attachments: [],
      versions: [],
      viewingVersion: null,
      selectedNodeId: null,
    })
    await get().refreshChats()
  },

  openChat: async (chatId) => {
    stopFollowing()
    rememberChat(chatId)
    set({
      activeChatId: chatId,
      graph: null,
      versions: [],
      viewingVersion: null,
      selectedNodeId: null,
      streaming: IDLE,
    })
    const chat: Chat = await api.getChat(chatId)
    set({ messages: chat.messages, attachments: chat.attachments ?? [] })
    try {
      const [graph, versions] = await Promise.all([
        api.getGraph(chatId),
        api.listGraphVersions(chatId),
      ])
      set({ graph, versions, viewingVersion: graph.version })
    } catch {
      // No graph on this chat yet — the chat-first view stays.
    }
    // A run may be going on without us: started before a reload, or in a
    // chat we navigated away from. Pick its progress back up.
    await resumeRun(chatId, set, get)
  },

  removeChat: async (chatId) => {
    await api.deleteChat(chatId)
    const wasActive = get().activeChatId === chatId
    await get().refreshChats()
    if (wasActive) {
      stopFollowing()
      rememberChat(null)
      set({
        activeChatId: null,
        messages: [],
        graph: null,
        attachments: [],
        versions: [],
        viewingVersion: null,
      })
    }
  },

  sendMessage: async (content) => {
    let chatId = get().activeChatId
    if (!chatId) {
      const { username } = get()
      if (!username) return
      const chat = await api.createChat(username)
      chatId = chat.id
      rememberChat(chatId)
      set({ activeChatId: chatId, messages: [] })
    }

    const optimistic: ChatMessage = {
      id: `local-${Date.now()}`,
      role: 'user',
      content,
      created_at: new Date().toISOString(),
      graph_version: null,
      stages: [],
      attachments: get().attachments,
    }
    set((state) => ({
      messages: [...state.messages, optimistic],
      streaming: { ...IDLE, active: true, label: 'Thinking…' },
      error: null,
    }))

    const target = chatId
    await followRun(target, set, get, (handlers, signal) =>
      streamAgentRun(target, content, handlers, signal),
    )
  },

  attachFiles: async (files) => {
    if (!files.length) return
    let chatId = get().activeChatId
    if (!chatId) {
      const { username } = get()
      if (!username) return
      const chat = await api.createChat(username)
      chatId = chat.id
      rememberChat(chatId)
      set({ activeChatId: chatId, messages: [] })
      await get().refreshChats()
    }

    for (const file of files) {
      set((state) => ({ uploading: [...state.uploading, file.name] }))
      try {
        const attachment = await api.uploadAttachment(chatId, file)
        set((state) => ({ attachments: [...state.attachments, attachment] }))
        // Extraction problems are reported per file rather than thrown, so the
        // rest of a multi-file drop still lands.
        if (attachment.warning) set({ error: `${file.name}: ${attachment.warning}` })
      } catch (err) {
        set({ error: err instanceof Error ? err.message : `Could not attach ${file.name}` })
      } finally {
        set((state) => ({ uploading: state.uploading.filter((n) => n !== file.name) }))
      }
    }
  },

  attachPastedText: async (text) => {
    const stamp = new Date().toISOString().slice(11, 19).replace(/:/g, '')
    const file = new File([text], `pasted-text-${stamp}.txt`, { type: 'text/plain' })
    await get().attachFiles([file])
  },

  removeAttachment: async (id) => {
    const { activeChatId } = get()
    if (!activeChatId) return
    await api.deleteAttachment(activeChatId, id)
    set((state) => ({ attachments: state.attachments.filter((a) => a.id !== id) }))
  },

  loadVersion: async (version) => {
    const { activeChatId } = get()
    if (!activeChatId) return
    const graph = await api.getGraphVersion(activeChatId, version)
    set({ graph, viewingVersion: version, selectedNodeId: null })
  },

  setDimension: (dimension) => {
    localStorage.setItem(DIMENSION_KEY, dimension)
    set({ dimension })
  },

  selectNode: (nodeId) => {
    set({ selectedNodeId: nodeId })
    // Look up any existing report so the panel can offer "Read report" rather
    // than a scan the user has already paid for.
    if (nodeId && get().reports[nodeId] === undefined) void get().loadReport(nodeId)
  },

  toggleEdgeType: (type) =>
    set((state) => {
      const next = new Set(state.filters.edgeTypes)
      next.has(type) ? next.delete(type) : next.add(type)
      return { filters: { ...state.filters, edgeTypes: next } }
    }),

  toggleCharacterization: (value) =>
    set((state) => {
      const next = new Set(state.filters.characterizations)
      next.has(value) ? next.delete(value) : next.add(value)
      return { filters: { ...state.filters, characterizations: next } }
    }),

  setKeyword: (keyword) =>
    set((state) => ({ filters: { ...state.filters, keyword } })),

  resetFilters: () =>
    set({
      filters: {
        edgeTypes: new Set(ALL_EDGE_TYPES),
        characterizations: new Set(ALL_CHARACTERIZATIONS),
        keyword: '',
      },
    }),

  loadReport: async (paperId) => {
    try {
      const report = await api.getReport(paperId)
      set((state) => ({ reports: { ...state.reports, [paperId]: report } }))
    } catch {
      // 404 is the normal answer for a paper nobody has scanned.
      set((state) => ({ reports: { ...state.reports, [paperId]: null } }))
    }
  },

  scanPaper: async (node, force = false) => {
    if (get().scanning) return
    set({
      scanning: { paperId: node.id, label: 'Starting the scan…', partial: '' },
      openReportId: node.id,
      error: null,
    })

    await streamScan(
      node.id,
      {
        title: node.title,
        pdf_url: node.pdf_url,
        arxiv_id: node.id.startsWith('arxiv:') ? node.id.slice(6) : null,
        authors: node.authors,
        year: node.year,
        venue: node.venue,
        citation_count: node.citation_count,
        abstract: node.abstract,
        force,
      },
      {
        onProgress: (payload) =>
          set((state) =>
            state.scanning
              ? { scanning: { ...state.scanning, label: payload.label } }
              : {},
          ),

        onToken: (text) =>
          set((state) =>
            state.scanning
              ? { scanning: { ...state.scanning, partial: state.scanning.partial + text } }
              : {},
          ),

        onReportReady: (paperId) => void get().loadReport(paperId),

        onDone: () => set({ scanning: null }),

        onError: (message) => set({ error: message, scanning: null }),
      },
    )
    set({ scanning: null })
  },

  openReport: (paperId) => set({ openReportId: paperId }),

  closeReport: () => set({ openReportId: null }),

  dismissError: () => set({ error: null }),
}))

// Reopen the chat that was open before a reload. `openChat` reattaches to its
// run if one is still going, so a refresh mid-build resumes the progress UI.
const restoredChatId = localStorage.getItem(ACTIVE_CHAT_KEY)
if (useAppStore.getState().username && restoredChatId) {
  useAppStore
    .getState()
    .openChat(restoredChatId)
    .catch(() => {
      // Deleted elsewhere, or the server is down: start from the empty state.
      rememberChat(null)
      useAppStore.setState({ activeChatId: null, messages: [] })
    })
}

export { ALL_CHARACTERIZATIONS, ALL_EDGE_TYPES }
