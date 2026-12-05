"""The agent run endpoint.

Returns an SSE stream so the UI can show what the agent is doing during a build
that typically takes 60-90 seconds. A per-run queue is injected into the
LangGraph config; the graph runs as a task while this generator drains the queue.
"""

import asyncio
import json
import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase
from sse_starlette.sse import EventSourceResponse

from app.agent.build_graph import get_agent
from app.agent.progress import ProgressReporter
from app.agent.state import AgentState
from app.db import get_db
from app.models.events import SSEMessage
from app.models.schemas import (
    AttachmentMeta,
    ChatMessage,
    GraphVersion,
    SendMessageRequest,
    utcnow,
)
from app.routers.settings import load_settings
from app.services import graph_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chats", tags=["agent"])

_run_locks: dict[str, asyncio.Lock] = {}


def _lock_for(chat_id: str) -> asyncio.Lock:
    if chat_id not in _run_locks:
        _run_locks[chat_id] = asyncio.Lock()
    return _run_locks[chat_id]


def _graph_summary(graph: GraphVersion | None) -> str | None:
    if not graph or not graph.nodes:
        return None
    root = next((n for n in graph.nodes if n.id == graph.root_id), None)
    titles = "; ".join(n.title for n in graph.nodes[:20])
    return (
        f"version {graph.version} on topic “{graph.topic}” ({graph.mode}), "
        f"{len(graph.nodes)} papers, {len(graph.edges)} edges.\n"
        f"Starting paper: {root.title if root else 'unknown'}.\n"
        f"Papers include: {titles}"
    )


@router.post("/{chat_id}/messages")
async def send_message(
    chat_id: str,
    body: SendMessageRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> EventSourceResponse:
    chat = await graph_store.get_chat(db, chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")

    lock = _lock_for(chat_id)
    if lock.locked():
        raise HTTPException(
            status_code=409, detail="This chat already has a run in progress"
        )

    latest = await graph_store.get_latest_graph(db, chat_id)
    settings_payload = await load_settings(db)

    user_message = ChatMessage(
        id=str(uuid.uuid4()),
        role="user",
        content=body.content,
        created_at=utcnow(),
        attachments=[AttachmentMeta.of(a) for a in chat.attachments],
    )
    await graph_store.append_message(db, chat_id, user_message)

    state = AgentState(
        chat_id=chat_id,
        user_message=body.content,
        chat_history=[
            {"role": m.role, "content": m.content} for m in chat.messages[-10:]
        ],
        attachments=[
            {"filename": a.filename, "kind": a.kind, "text": a.text}
            for a in chat.attachments
        ],
        existing_graph_summary=_graph_summary(latest),
        existing_version=latest.version if latest else None,
        existing_nodes=latest.nodes if latest else [],
        existing_edges=latest.edges if latest else [],
        existing_root_id=latest.root_id if latest else None,
        existing_root_reason=latest.root_reason if latest else "",
    )

    async def event_stream():
        queue: asyncio.Queue = asyncio.Queue()
        reporter = ProgressReporter(queue)
        stages: list[str] = []

        async with lock:
            task = asyncio.create_task(
                get_agent().ainvoke(
                    state,
                    config={
                        "configurable": {
                            "progress": reporter,
                            "settings": settings_payload.model_dump(),
                        },
                        "recursion_limit": 50,
                    },
                )
            )

            try:
                while True:
                    drain = asyncio.create_task(queue.get())
                    done, _ = await asyncio.wait(
                        {drain, task}, return_when=asyncio.FIRST_COMPLETED
                    )

                    if drain in done:
                        message: SSEMessage = drain.result()
                        if message.event == "progress" and message.data.get("label"):
                            stages.append(str(message.data["label"]))
                        yield {
                            "event": message.event,
                            "data": json.dumps(message.data),
                        }
                        continue

                    drain.cancel()
                    # The graph finished; flush anything still queued.
                    while not queue.empty():
                        message = queue.get_nowait()
                        if message.event == "progress" and message.data.get("label"):
                            stages.append(str(message.data["label"]))
                        yield {
                            "event": message.event,
                            "data": json.dumps(message.data),
                        }
                    break

                result = await task
            except asyncio.CancelledError:  # client disconnected
                task.cancel()
                raise
            except Exception as exc:
                logger.exception("agent run failed")
                task.cancel()
                yield {
                    "event": "error",
                    "data": json.dumps({"message": str(exc)}),
                }
                return

            reply = result.get("assistant_reply") or ""
            assistant_message = ChatMessage(
                id=str(uuid.uuid4()),
                role="assistant",
                content=reply,
                created_at=utcnow(),
                graph_version=result.get("graph_version"),
                stages=stages,
            )
            await graph_store.append_message(db, chat_id, assistant_message)

            yield {
                "event": "done",
                "data": json.dumps({"message_id": assistant_message.id}),
            }

    return EventSourceResponse(event_stream(), ping=15)
