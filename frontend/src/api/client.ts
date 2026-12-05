import type { AppSettings, AttachmentMeta, Chat, ChatSummary } from '../types/chat'
import type { GraphVersion, GraphVersionMeta } from '../types/graph'
import type { PaperReport } from '../types/report'

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
  })
  if (!response.ok) {
    const detail = await response.text()
    throw new Error(`${response.status}: ${detail}`)
  }
  return response.json() as Promise<T>
}

function settingsPath(username?: string): string {
  return username ? `/api/users/${encodeURIComponent(username)}/settings` : '/api/settings'
}

export const api = {
  login: (username: string) =>
    request<{ username: string }>('/api/users/login', {
      method: 'POST',
      body: JSON.stringify({ username }),
    }),

  listChats: (username: string) =>
    request<ChatSummary[]>(`/api/users/${encodeURIComponent(username)}/chats`),

  createChat: (username: string, title?: string) =>
    request<Chat>('/api/chats', {
      method: 'POST',
      body: JSON.stringify({ username, title }),
    }),

  getChat: (chatId: string) => request<Chat>(`/api/chats/${chatId}`),

  deleteChat: (chatId: string) =>
    request<{ deleted: boolean }>(`/api/chats/${chatId}`, { method: 'DELETE' }),

  getGraph: (chatId: string) =>
    request<GraphVersion>(`/api/chats/${chatId}/graph`),

  getGraphVersion: (chatId: string, version: number) =>
    request<GraphVersion>(`/api/chats/${chatId}/graph/versions/${version}`),

  listGraphVersions: (chatId: string) =>
    request<GraphVersionMeta[]>(`/api/chats/${chatId}/graph/versions`),

  uploadAttachment: async (chatId: string, file: File) => {
    const body = new FormData()
    body.append('file', file)
    // No Content-Type header: the browser must set the multipart boundary.
    const response = await fetch(`/api/chats/${chatId}/attachments`, { method: 'POST', body })
    if (!response.ok) {
      let detail = await response.text()
      try {
        detail = JSON.parse(detail).detail ?? detail
      } catch {
        /* plain-text error */
      }
      throw new Error(detail)
    }
    return (await response.json()) as AttachmentMeta
  },

  listAttachments: (chatId: string) =>
    request<AttachmentMeta[]>(`/api/chats/${chatId}/attachments`),

  deleteAttachment: (chatId: string, attachmentId: string) =>
    request<{ deleted: boolean }>(`/api/chats/${chatId}/attachments/${attachmentId}`, {
      method: 'DELETE',
    }),

  // Paper ids contain colons and, for DOIs, slashes, so they must be encoded.
  getReport: (paperId: string) =>
    request<PaperReport>(`/api/papers/${encodeURIComponent(paperId)}/report`),

  deleteReport: (paperId: string) =>
    request<{ deleted: boolean }>(`/api/papers/${encodeURIComponent(paperId)}/report`, {
      method: 'DELETE',
    }),

  // Settings resolve per user: the user's overrides, then the global ones, then
  // env defaults. Without a username these address the global layer.
  getSettings: (username?: string) => request<AppSettings>(settingsPath(username)),

  /** Override only the fields given; the rest keep inheriting. */
  saveSettings: (settings: Partial<AppSettings>, username?: string) =>
    request<AppSettings>(settingsPath(username), {
      method: 'PUT',
      body: JSON.stringify(settings),
    }),

  /** Drop a user's overrides so they inherit the global settings again. */
  resetSettings: (username: string) =>
    request<AppSettings>(settingsPath(username), { method: 'DELETE' }),
}
