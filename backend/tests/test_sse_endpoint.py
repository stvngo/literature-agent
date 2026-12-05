"""Verifies the SSE contract the frontend parses.

Covers event names, JSON payload shapes, ordering (progress before graph_ready
before done), event ids and replay, message persistence (including when the run
fails), the 409 for a chat that is already running, and 404 handling.

These tests are synchronous: TestClient drives the app on its own event loop, so
each database interaction runs in its own loop with a fresh Motor client rather
than sharing one across loops.
"""

import asyncio
import json
from typing import Any, Callable, Coroutine

import pytest
from fastapi.testclient import TestClient

from app import db as db_module
from app.agent import build_graph as build_graph_module
from app.agent.progress import ProgressReporter
from app.main import app
from app.services import graph_store, locks


def run_db(operation: Callable[[Any], Coroutine]) -> Any:
    """Run one DB operation on a private event loop with a fresh client."""

    async def wrapper():
        db_module._client = None
        db = db_module.get_db()
        try:
            return await operation(db)
        finally:
            if db_module._client is not None:
                db_module._client.close()
                db_module._client = None

    return asyncio.run(wrapper())


class FakeAgent:
    """Emits the event sequence a real run produces, without any model calls."""

    async def ainvoke(self, state, config=None):
        reporter: ProgressReporter = config["configurable"]["progress"]
        await reporter.stage("analyzing", "Analyzing your request…")
        await reporter.stage("searching_arxiv", "Fetching articles from arXiv…")
        await reporter.stage("papers_found", "Found 12 candidate papers", count=12)
        await reporter.stage("enriching", "Summarizing papers…", done=0, total=12)
        await reporter.stage("building_edges", "Building the graph…")
        await reporter.graph_ready(state.chat_id, 1)
        for token in ("Here ", "is ", "your graph."):
            await reporter.token(token)
        return {"assistant_reply": "Here is your graph.", "graph_version": 1}


@pytest.fixture
def stub_agent(monkeypatch):
    monkeypatch.setattr("app.routers.agent.get_agent", lambda: FakeAgent())
    monkeypatch.setattr(build_graph_module, "get_agent", lambda: FakeAgent())


def parse_frames(raw: str) -> list[tuple[int | None, str, dict]]:
    """Mirror of the frontend parser — sse-starlette frames are CRLF-terminated."""
    frames: list[tuple[int | None, str, dict]] = []
    for block in raw.replace("\r\n", "\n").split("\n\n"):
        fid, name, data = None, None, None
        for line in block.split("\n"):
            if line.startswith("id:"):
                fid = int(line[3:].strip())
            elif line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data = line[5:].strip()
        if name and data:
            try:
                frames.append((fid, name, json.loads(data)))
            except json.JSONDecodeError:
                pass
    return frames


def parse_sse(raw: str) -> list[tuple[str, dict]]:
    return [(name, data) for _, name, data in parse_frames(raw)]


def test_sse_stream_shape_and_persistence(stub_agent):
    chat = run_db(lambda db: graph_store.create_chat(db, "sse_user", "SSE test"))

    try:
        with TestClient(app) as client:
            response = client.post(
                f"/api/chats/{chat.id}/messages", json={"content": "chain of thought"}
            )
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            frames = parse_frames(response.text)
            events = [(name, data) for _, name, data in frames]
            run_id = response.headers["x-run-id"]

            # Every event carries an id, 1..N, so a dropped client can resume.
            ids = [fid for fid, _, _ in frames]
            assert ids == list(range(1, len(frames) + 1))

            # The finished run is still reported, so a reload sees it ended...
            status = client.get(f"/api/chats/{chat.id}/run").json()
            assert status["run_id"] == run_id
            assert status["state"] == "done"
            assert status["last_event_id"] == len(frames)

            # ...and its log can be replayed from any point, by query or by the
            # header EventSource sends when it reconnects.
            tail = parse_frames(
                client.get(f"/api/chats/{chat.id}/run/stream?after={len(frames) - 3}").text
            )
            assert tail == frames[-3:]
            by_header = parse_frames(
                client.get(
                    f"/api/chats/{chat.id}/run/stream",
                    headers={"Last-Event-ID": str(len(frames) - 1)},
                ).text
            )
            assert by_header == frames[-1:]

        names = [name for name, _ in events]
        assert "progress" in names
        assert "token" in names
        assert names.count("graph_ready") == 1
        assert names[-1] == "done", f"stream must end with done, got {names[-1]}"

        # Ordering the UI depends on.
        assert names.index("progress") < names.index("graph_ready") < names.index("done")

        progress = [payload for name, payload in events if name == "progress"]
        assert all({"stage", "label"} <= payload.keys() for payload in progress)
        assert progress[0]["label"] == "Analyzing your request…"
        assert any(p.get("count") == 12 for p in progress)
        assert any(p.get("total") == 12 for p in progress)

        graph_ready = next(p for n, p in events if n == "graph_ready")
        assert graph_ready == {"chat_id": chat.id, "version": 1}

        tokens = "".join(p["text"] for n, p in events if n == "token")
        assert tokens == "Here is your graph."

        # Both turns must be persisted, with the stage list attached.
        saved = run_db(lambda db: graph_store.get_chat(db, chat.id))
        assert [m.role for m in saved.messages] == ["user", "assistant"]
        assert saved.messages[0].content == "chain of thought"
        assert saved.messages[1].content == "Here is your graph."
        assert saved.messages[1].graph_version == 1
        assert len(saved.messages[1].stages) == len(progress)
    finally:
        run_db(lambda db: graph_store.delete_chat(db, chat.id))


def test_missing_chat_returns_404(stub_agent):
    with TestClient(app) as client:
        response = client.post(
            "/api/chats/does-not-exist/messages", json={"content": "hi"}
        )
    assert response.status_code == 404


class FailingAgent:
    async def ainvoke(self, state, config=None):
        reporter: ProgressReporter = config["configurable"]["progress"]
        await reporter.stage("analyzing", "Analyzing your request…")
        raise RuntimeError("arXiv is down")


def test_a_failed_run_still_answers_the_user(monkeypatch):
    monkeypatch.setattr("app.routers.agent.get_agent", lambda: FailingAgent())
    chat = run_db(lambda db: graph_store.create_chat(db, "sse_user", "failure"))

    try:
        with TestClient(app) as client:
            events = parse_sse(
                client.post(
                    f"/api/chats/{chat.id}/messages", json={"content": "hello"}
                ).text
            )
            assert [n for n, _ in events] == ["progress", "error"]
            assert "arXiv is down" in events[-1][1]["message"]
            assert client.get(f"/api/chats/{chat.id}/run").json()["state"] == "error"

        saved = run_db(lambda db: graph_store.get_chat(db, chat.id))
        assert [m.role for m in saved.messages] == ["user", "assistant"]
        assert "failed" in saved.messages[1].content
        assert saved.messages[1].id == events[-1][1]["message_id"]
        assert saved.messages[1].stages == ["Analyzing your request…"]
        # The lease was released, so the user can simply try again.
        assert run_db(lambda db: db.locks.find_one({"_id": f"chat:{chat.id}"})) is None
    finally:
        run_db(lambda db: graph_store.delete_chat(db, chat.id))


def test_409_while_a_run_holds_the_chat(stub_agent):
    """The lease is in Mongo, so a run on *another worker* blocks this one too."""
    chat = run_db(lambda db: graph_store.create_chat(db, "sse_user", "busy"))
    key = f"chat:{chat.id}"
    run_db(lambda db: locks.acquire(db, key))

    try:
        with TestClient(app) as client:
            response = client.post(
                f"/api/chats/{chat.id}/messages", json={"content": "hi"}
            )
            assert response.status_code == 409

            # Not followable from here, but reported, so the UI can say so.
            status = client.get(f"/api/chats/{chat.id}/run").json()
            assert status["state"] == "running" and status["attachable"] is False
            assert client.get(f"/api/chats/{chat.id}/run/stream").status_code == 404

        # A refused message leaves no trace.
        saved = run_db(lambda db: graph_store.get_chat(db, chat.id))
        assert saved.messages == []
    finally:
        run_db(lambda db: db.locks.delete_one({"_id": key}))
        run_db(lambda db: graph_store.delete_chat(db, chat.id))


def test_run_status_is_null_for_a_chat_that_never_ran():
    chat = run_db(lambda db: graph_store.create_chat(db, "sse_user", "idle"))
    try:
        with TestClient(app) as client:
            response = client.get(f"/api/chats/{chat.id}/run")
            assert response.status_code == 200
            assert response.json() is None
            assert client.get("/api/chats/nope/run").status_code == 404
    finally:
        run_db(lambda db: graph_store.delete_chat(db, chat.id))
