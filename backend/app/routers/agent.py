"""The agent run endpoints.

A build takes 60-90 seconds, so the UI follows it over SSE. The run itself is a
background task in the run registry (`services/runs.py`), not part of the
request: `POST .../messages` starts it and streams its event log from the
start, and a client that drops — a refresh, a flaky network — reattaches with
`GET .../run/stream?after=<last id>` without the run ever noticing. The run
task, not the stream, persists the assistant's reply, so the user's message is
answered even if nobody is listening when it finishes.

"One run per chat" is a Mongo lease (`services/locks.py`), so it holds across
workers. The event log is per process: see the note in `services/runs.py`.
"""

import asyncio
import logging
import uuid

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from motor.motor_asyncio import AsyncIOMotorDatabase
from sse_starlette.sse import EventSourceResponse

from app.agent.build_graph import get_agent
from app.agent.progress import ProgressReporter
from app.agent.state import AgentState
from app.db import get_db
from app.models.schemas import (
    AttachmentMeta,
    ChatMessage,
    GraphVersion,
    SendMessageRequest,
    SettingsPayload,
    utcnow,
)
from app.routers.settings import load_settings
from app.services import graph_store, locks, runs
from app.services.runs import Run, RunState, RunStatus

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chats", tags=["agent"])


def _run_key(chat_id: str) -> str:
    """Names both the lease in Mongo and the run in the registry."""
    return f"chat:{chat_id}"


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


async def _answer(
    db: AsyncIOMotorDatabase,
    chat_id: str,
    run: Run,
    content: str,
    graph_version: int | None = None,
) -> ChatMessage:
    message = ChatMessage(
        id=str(uuid.uuid4()),
        role="assistant",
        content=content,
        created_at=utcnow(),
        graph_version=graph_version,
        stages=run.labels(),
    )
    await graph_store.append_message(db, chat_id, message)
    return message


def _failure_text(reason: str) -> str:
    return (
        f"Sorry — this run failed before it could finish ({reason}). "
        "Your message is saved; send it again to retry."
    )


async def _execute(
    run: Run,
    db: AsyncIOMotorDatabase,
    chat_id: str,
    state: AgentState,
    settings_payload: SettingsPayload,
    lease: locks.Lease,
) -> RunState:
    """The run task. Persists the reply — or a failure notice — itself."""
    lease.start_heartbeat()
    try:
        try:
            result = await get_agent().ainvoke(
                state,
                config={
                    "configurable": {
                        "progress": ProgressReporter(run.sink),
                        "settings": settings_payload.model_dump(),
                    },
                    "recursion_limit": 50,
                },
            )
        except asyncio.CancelledError:
            # Only server shutdown cancels a run; a client disconnect never
            # does. Answer the user anyway so the message isn't left hanging.
            await asyncio.shield(
                _answer(db, chat_id, run, _failure_text("the server restarted"))
            )
            raise
        except Exception as exc:
            logger.exception("agent run failed for chat %s", chat_id)
            failed = await _answer(db, chat_id, run, _failure_text(str(exc)))
            terminal = ("error", {"message": str(exc), "message_id": failed.id})
        else:
            reply = await _answer(
                db,
                chat_id,
                run,
                result.get("assistant_reply") or "",
                result.get("graph_version"),
            )
            terminal = ("done", {"message_id": reply.id})
    finally:
        # Released before the terminal event goes out, so a client that sends
        # its next message the instant it sees `done` never gets a stale 409.
        await lease.release()

    run.publish(*terminal)
    return "done" if terminal[0] == "done" else "error"


@router.post("/{chat_id}/messages")
async def send_message(
    chat_id: str,
    body: SendMessageRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> EventSourceResponse:
    chat = await graph_store.get_chat(db, chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")

    # Taken before the user message is saved, so a 409 leaves no trace. If
    # anything below fails before the run starts, the lease is never
    # heartbeated and lapses on its own within one TTL.
    lease = await locks.acquire(db, _run_key(chat_id))
    if lease is None:
        raise HTTPException(
            status_code=409, detail="This chat already has a run in progress"
        )

    latest = await graph_store.get_latest_graph(db, chat_id)
    settings_payload = await load_settings(db, chat.username)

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
    )

    run = runs.start(
        _run_key(chat_id),
        lambda run: _execute(run, db, chat_id, state, settings_payload, lease),
    )
    return EventSourceResponse(
        runs.sse_frames(run), ping=15, headers={"X-Run-Id": run.id}
    )


@router.get("/{chat_id}/run", response_model=RunStatus | None)
async def run_status(
    chat_id: str, db: AsyncIOMotorDatabase = Depends(get_db)
) -> RunStatus | None:
    """The chat's active or most recent run, or null if there is none.

    "Most recent" lasts `run_retention_seconds` after the run ends; after that
    the persisted messages are the record and this returns null.
    """
    if not await graph_store.get_chat(db, chat_id):
        raise HTTPException(status_code=404, detail="Chat not found")
    run = runs.get(_run_key(chat_id))
    if run:
        return RunStatus.of(run)
    if await locks.is_held(db, _run_key(chat_id)):
        return RunStatus(
            run_id=None, state="running", last_event_id=0, attachable=False
        )
    return None


@router.get("/{chat_id}/run/stream")
async def follow_run(
    chat_id: str,
    after: int = Query(0, ge=0),
    run_id: str | None = Query(None),
    last_event_id: str | None = Header(None),
) -> EventSourceResponse:
    """Replay the run's events after `after`, then follow it live to the end.

    `Last-Event-ID` (what `EventSource` sends when it reconnects) takes
    precedence over `after`. Pass `run_id` to get a 404 rather than another
    run's events if the run you were following is gone.
    """
    run = runs.get(_run_key(chat_id))
    if not run or (run_id and run.id != run_id):
        raise HTTPException(status_code=404, detail="No run to follow")
    if last_event_id and last_event_id.strip().isdigit():
        after = int(last_event_id)
    return EventSourceResponse(
        runs.sse_frames(run, after), ping=15, headers={"X-Run-Id": run.id}
    )
