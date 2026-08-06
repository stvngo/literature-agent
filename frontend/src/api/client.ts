import type { AppSettings, Chat, ChatSummary } from '../types/chat'
import type { GraphVersion, GraphVersionMeta } from '../types/graph'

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

  getSettings: () => request<AppSettings>('/api/settings'),

  saveSettings: (settings: AppSettings) =>
    request<AppSettings>('/api/settings', {
      method: 'PUT',
      body: JSON.stringify(settings),
    }),
}
