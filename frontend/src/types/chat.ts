export interface AttachmentMeta {
  id: string
  filename: string
  kind: 'text' | 'pdf' | 'image'
  method: string
  chars: number
  pages: number | null
  truncated: boolean
  warning: string | null
  created_at: string
}

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  created_at: string
  graph_version: number | null
  stages: string[]
  attachments: AttachmentMeta[]
}

export interface Chat {
  id: string
  username: string
  title: string
  created_at: string
  updated_at: string
  latest_version: number | null
  messages: ChatMessage[]
  attachments: AttachmentMeta[]
}

export interface ChatSummary {
  id: string
  title: string
  created_at: string
  updated_at: string
  latest_version: number | null
}

export interface AppSettings {
  planner_model: string
  worker_model: string
  max_nodes_broad: number
  max_nodes_deep: number
}
