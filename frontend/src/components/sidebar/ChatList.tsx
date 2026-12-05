import { useEffect, useState } from 'react'
import { useAppStore } from '../../store/useAppStore'
import { EvalNavButton } from '../eval/EvalNavButton'

export function ChatList() {
  const { username, chats, activeChatId, refreshChats, newChat, openChat, removeChat, logout } =
    useAppStore()
  const [pendingDelete, setPendingDelete] = useState<{ id: string; title: string } | null>(null)

  useEffect(() => {
    void refreshChats()
  }, [refreshChats])

  return (
    <aside className="chat-list">
      <header>
        <div className="brand">Literature Agent</div>
        <button style={{ width: '100%' }} onClick={() => void newChat()}>
          + New chat
        </button>
        <EvalNavButton />
      </header>

      <ul>
        {chats.map((chat) => (
          <li
            key={chat.id}
            className={chat.id === activeChatId ? 'active' : ''}
            onClick={() => void openChat(chat.id)}
          >
            <span title={chat.title}>{chat.title}</span>
            <button
              className="ghost"
              title="Delete chat"
              style={{ padding: '2px 6px', fontSize: 13 }}
              onClick={(event) => {
                event.stopPropagation()
                setPendingDelete({ id: chat.id, title: chat.title })
              }}
            >
              ×
            </button>
          </li>
        ))}
        {chats.length === 0 && (
          <li style={{ color: 'var(--text-subtle)', cursor: 'default' }}>No chats yet</li>
        )}
      </ul>

      <footer>
        <span>{username}</span>
        <button className="ghost" onClick={logout} style={{ fontSize: 12 }}>
          Sign out
        </button>
      </footer>

      {pendingDelete && (
        <div className="modal-backdrop" onClick={() => setPendingDelete(null)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <h3>Delete this chat?</h3>
            <p>
              “{pendingDelete.title}” and every graph version saved under it will be
              permanently deleted. This cannot be undone.
            </p>
            <div className="actions">
              <button onClick={() => setPendingDelete(null)}>Cancel</button>
              <button
                className="danger"
                onClick={async () => {
                  await removeChat(pendingDelete.id)
                  setPendingDelete(null)
                }}
              >
                Delete
              </button>
            </div>
          </div>
        </div>
      )}
    </aside>
  )
}
