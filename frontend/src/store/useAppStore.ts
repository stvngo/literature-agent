import { create } from 'zustand'
import { api } from '../api/client'
import { streamAgentRun, type ProgressPayload } from '../api/agentStream'
import type { Chat, ChatMessage, ChatSummary } from '../types/chat'
import type { Characterization, EdgeType, GraphVersion, GraphVersionMeta } from '../types/graph'

const USERNAME_KEY = 'literature-agent:username'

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

export type Dimension = '2d' | '3d'

const DIMENSION_KEY = 'literature-agent:dimension'

interface AppState {
  username: string | null
  dimension: Dimension
  chats: ChatSummary[]
  activeChatId: string | null
  messages: ChatMessage[]
  graph: GraphVersion | null
  versions: GraphVersionMeta[]
  viewingVersion: number | null
  streaming: Streaming
  error: string | null
  selectedNodeId: string | null
  filters: Filters

  login: (username: string) => Promise<void>
  logout: () => void
  refreshChats: () => Promise<void>
  newChat: () => Promise<void>
  openChat: (chatId: string) => Promise<void>
  removeChat: (chatId: string) => Promise<void>
  sendMessage: (content: string) => Promise<void>
  loadVersion: (version: number) => Promise<void>
  setDimension: (dimension: Dimension) => void
  selectNode: (nodeId: string | null) => void
  toggleEdgeType: (type: EdgeType) => void
  toggleCharacterization: (value: Characterization) => void
  setKeyword: (keyword: string) => void
  resetFilters: () => void
  dismissError: () => void
}

export const useAppStore = create<AppState>((set, get) => ({
  username: localStorage.getItem(USERNAME_KEY),
  dimension: (localStorage.getItem(DIMENSION_KEY) as Dimension) || '2d',
  chats: [],
  activeChatId: null,
  messages: [],
  graph: null,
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

  login: async (username) => {
    await api.login(username)
    localStorage.setItem(USERNAME_KEY, username)
    set({ username })
    await get().refreshChats()
  },

  logout: () => {
    localStorage.removeItem(USERNAME_KEY)
    set({
      username: null,
      chats: [],
      activeChatId: null,
      messages: [],
      graph: null,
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
    set({
      activeChatId: chat.id,
      messages: [],
      graph: null,
      versions: [],
      viewingVersion: null,
      selectedNodeId: null,
    })
    await get().refreshChats()
  },

  openChat: async (chatId) => {
    set({
      activeChatId: chatId,
      graph: null,
      versions: [],
      viewingVersion: null,
      selectedNodeId: null,
      streaming: IDLE,
    })
    const chat: Chat = await api.getChat(chatId)
    set({ messages: chat.messages })
    try {
      const [graph, versions] = await Promise.all([
        api.getGraph(chatId),
        api.listGraphVersions(chatId),
      ])
      set({ graph, versions, viewingVersion: graph.version })
    } catch {
      // No graph on this chat yet — the chat-first view stays.
    }
  },

  removeChat: async (chatId) => {
    await api.deleteChat(chatId)
    const wasActive = get().activeChatId === chatId
    await get().refreshChats()
    if (wasActive) {
      set({
        activeChatId: null,
        messages: [],
        graph: null,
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
      set({ activeChatId: chatId, messages: [] })
    }

    const optimistic: ChatMessage = {
      id: `local-${Date.now()}`,
      role: 'user',
      content,
      created_at: new Date().toISOString(),
      graph_version: null,
      stages: [],
    }
    set((state) => ({
      messages: [...state.messages, optimistic],
      streaming: { ...IDLE, active: true, label: 'Thinking…' },
      error: null,
    }))

    let readyVersion: number | null = null

    await streamAgentRun(chatId, content, {
      onProgress: (payload: ProgressPayload) =>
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
        })),

      onToken: (text) =>
        set((state) => ({
          streaming: {
            ...state.streaming,
            partialReply: state.streaming.partialReply + text,
          },
        })),

      onGraphReady: ({ version }) => {
        readyVersion = version
        set((state) => ({
          streaming: { ...state.streaming, label: 'Graph ready — rendering…' },
        }))
      },

      onDone: async () => {
        set({ streaming: IDLE })
        if (chatId) {
          const chat = await api.getChat(chatId)
          set({ messages: chat.messages })
          if (readyVersion !== null) {
            const [graph, versions] = await Promise.all([
              api.getGraph(chatId),
              api.listGraphVersions(chatId),
            ])
            set({ graph, versions, viewingVersion: graph.version })
          }
          await get().refreshChats()
        }
      },

      onError: (message) => set({ error: message, streaming: IDLE }),
    })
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

  selectNode: (nodeId) => set({ selectedNodeId: nodeId }),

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

  dismissError: () => set({ error: null }),
}))

export { ALL_CHARACTERIZATIONS, ALL_EDGE_TYPES }
