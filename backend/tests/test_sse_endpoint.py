"""Verifies the SSE contract the frontend parses.

Covers event names, JSON payload shapes, ordering (progress before graph_ready
before done), message persistence, and 404 handling.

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
from app.services import graph_store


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


def parse_sse(raw: str) -> list[tuple[str, dict]]:
    """Mirror of the frontend parser — sse-starlette frames are CRLF-terminated."""
    events: list[tuple[str, dict]] = []
    for block in raw.replace("\r\n", "\n").split("\n\n"):
        name, data = None, None
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data = line[5:].strip()
        if name and data:
            try:
                events.append((name, json.loads(data)))
            except json.JSONDecodeError:
                pass
    return events


def test_sse_stream_shape_and_persistence(stub_agent):
    chat = run_db(lambda db: graph_store.create_chat(db, "sse_user", "SSE test"))

    try:
        with TestClient(app) as client:
            response = client.post(
                f"/api/chats/{chat.id}/messages", json={"content": "chain of thought"}
            )
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            events = parse_sse(response.text)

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
