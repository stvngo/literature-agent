"""Background runs, reattach, and lease locks.

The disconnect tests drive the ASGI app directly rather than through
TestClient: TestClient buffers a whole streamed response before returning it
and only reports a disconnect once the response is complete, so it cannot
model a client that goes away mid-stream. Calling the app with our own
`receive` can — and because everything here then runs on the test's own event
loop, these tests are async (unlike the TestClient tests, which must be sync).
"""

import asyncio
import json
from datetime import timedelta
from typing import Any

import pytest

from app import db as db_module
from app.agent.progress import ProgressReporter
from app.main import app
from app.models.schemas import PaperReport
from app.services import graph_store, locks, report_store, runs
from app.services.locks import _now


def parse_frames(raw: str) -> list[tuple[int, str, dict]]:
    """(id, event, data) per frame. sse-starlette frames are CRLF-terminated."""
    frames = []
    for block in raw.replace("\r\n", "\n").split("\n\n"):
        fid = name = data = None
        for line in block.split("\n"):
            if line.startswith("id:"):
                fid = int(line[3:].strip())
            elif line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data = line[5:].strip()
        if name and data:
            frames.append((fid, name, json.loads(data)))
    return frames


class Response:
    def __init__(self) -> None:
        self.status: int | None = None
        self.headers: dict[str, str] = {}
        self.body = ""


async def call(
    method: str,
    path: str,
    *,
    body: Any = None,
    query: str = "",
    headers: dict[str, str] | None = None,
    disconnect_when: str | None = None,
) -> Response:
    """One request against the ASGI app.

    With `disconnect_when`, the client "goes away" as soon as that text has
    appeared in the streamed body — the way a refreshed tab drops its fetch.
    """
    payload = json.dumps(body).encode() if body is not None else b""
    raw_headers = [(b"host", b"test"), (b"content-type", b"application/json")]
    raw_headers += [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": query.encode(),
        "headers": raw_headers,
        "client": ("test", 1),
        "server": ("test", 80),
    }
    response = Response()
    gone = asyncio.Event()
    sent_body = False

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            response.status = message["status"]
            response.headers = {
                k.decode().lower(): v.decode() for k, v in message.get("headers", [])
            }
        elif message["type"] == "http.response.body":
            response.body += message.get("body", b"").decode()
            if disconnect_when and disconnect_when in response.body:
                gone.set()
            if not message.get("more_body"):
                gone.set()

    await asyncio.wait_for(app(scope, receive, send), timeout=10)
    return response


class GatedAgent:
    """Emits two stages, then waits for the test to let it finish."""

    def __init__(self) -> None:
        self.gate = asyncio.Event()
        self.cancelled = False

    async def ainvoke(self, state, config=None):
        reporter: ProgressReporter = config["configurable"]["progress"]
        await reporter.stage("analyzing", "Analyzing your request…")
        await reporter.stage("searching_arxiv", "Fetching articles from arXiv…")
        try:
            await self.gate.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        await reporter.graph_ready(state.chat_id, 1)
        for token in ("Here ", "is ", "your graph."):
            await reporter.token(token)
        return {"assistant_reply": "Here is your graph.", "graph_version": 1}


async def wait_until(predicate, timeout: float = 5.0) -> None:
    async def poll():
        while not predicate():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout)


# ---------- the run survives its client ----------


async def test_disconnect_does_not_cancel_and_reattach_follows_to_the_end(monkeypatch):
    agent = GatedAgent()
    monkeypatch.setattr("app.routers.agent.get_agent", lambda: agent)
    db = db_module.get_db()
    chat = await graph_store.create_chat(db, "runs_user", "disconnect test")
    key = f"chat:{chat.id}"

    try:
        # The tab drops as soon as the first stage has arrived.
        first = await call(
            "POST",
            f"/api/chats/{chat.id}/messages",
            body={"content": "chain of thought"},
            disconnect_when="event: progress",
        )
        assert first.status == 200
        run_id = first.headers["x-run-id"]
        seen = parse_frames(first.body)
        assert seen[0][:2] == (1, "progress")

        # The request is over; the run is not.
        run = runs.get(key)
        assert run is not None and run.id == run_id
        await wait_until(lambda: run.last_event_id >= 2)
        assert run.state == "running"
        assert not agent.cancelled

        # The status endpoint reports it, so a reloaded page knows to reattach.
        status = await call("GET", f"/api/chats/{chat.id}/run")
        assert status.status == 200
        body = json.loads(status.body)
        assert (body["run_id"], body["state"], body["attachable"]) == (
            run_id,
            "running",
            True,
        )
        assert body["last_event_id"] == 2

        # A second message while it runs is refused — and not saved.
        conflict = await call(
            "POST", f"/api/chats/{chat.id}/messages", body={"content": "again"}
        )
        assert conflict.status == 409

        # Reattach after the last event the client saw, then let the run finish.
        last_seen = seen[-1][0]
        follower = asyncio.create_task(
            call(
                "GET",
                f"/api/chats/{chat.id}/run/stream",
                query=f"after={last_seen}&run_id={run_id}",
            )
        )
        await asyncio.sleep(0.05)
        assert not follower.done(), "the follower must wait for live events"
        agent.gate.set()
        resumed = await follower

        frames = parse_frames(resumed.body)
        ids = [fid for fid, _, _ in frames]
        assert ids == list(range(last_seen + 1, last_seen + 1 + len(frames)))
        names = [name for _, name, _ in frames]
        assert names[-1] == "done"
        assert "graph_ready" in names
        assert "".join(d["text"] for _, n, d in frames if n == "token") == "Here is your graph."

        # The run task persisted the reply, nobody's stream did.
        saved = await graph_store.get_chat(db, chat.id)
        assert [m.role for m in saved.messages] == ["user", "assistant"]
        assert saved.messages[1].content == "Here is your graph."
        assert saved.messages[1].graph_version == 1
        assert saved.messages[1].stages == [
            "Analyzing your request…",
            "Fetching articles from arXiv…",
        ]
        assert frames[-1][2] == {"message_id": saved.messages[1].id}

        # Finished: the lease is gone and the status says so.
        await wait_until(lambda: run.finished)
        assert await db.locks.find_one({"_id": key}) is None
        status = json.loads((await call("GET", f"/api/chats/{chat.id}/run")).body)
        assert status["state"] == "done"
        assert status["last_event_id"] == run.last_event_id

        # Following a run that is no longer current is a 404, not its events.
        stale = await call(
            "GET", f"/api/chats/{chat.id}/run/stream", query="run_id=someone-else"
        )
        assert stale.status == 404
    finally:
        agent.gate.set()
        await graph_store.delete_chat(db, chat.id)
        await db.locks.delete_one({"_id": key})


class GatedScanner:
    def __init__(self) -> None:
        self.gate = asyncio.Event()

    async def ainvoke(self, state, config=None):
        reporter: ProgressReporter = config["configurable"]["progress"]
        db = config["configurable"]["db"]
        await reporter.stage("ensure_pdf", "Fetching the paper…")
        await self.gate.wait()
        await report_store.save_report(
            db,
            PaperReport(
                paper_id=state.paper_id, title=state.title, status="ready", markdown="ok"
            ),
        )
        await reporter.report_ready(state.paper_id)
        return {}


async def test_a_scan_outlives_its_client_and_holds_the_paper(monkeypatch):
    scanner = GatedScanner()
    monkeypatch.setattr("app.routers.reports.get_scanner", lambda: scanner)
    db = db_module.get_db()
    paper_id = "test:scan-disconnect"
    path = f"/api/papers/{paper_id}/scan"

    try:
        first = await call(
            "POST", path, body={"title": "T"}, disconnect_when="event: progress"
        )
        assert first.status == 200
        run = runs.get(f"scan:{paper_id}")
        assert run is not None and run.state == "running"
        assert (await report_store.get_report(db, paper_id)).status == "running"

        assert (await call("POST", path, body={"title": "T"})).status == 409

        scanner.gate.set()
        await asyncio.wait_for(run.task, 5)
        assert run.state == "done"
        assert (await report_store.get_report(db, paper_id)).status == "ready"
        assert await db.locks.find_one({"_id": f"scan:{paper_id}"}) is None
    finally:
        scanner.gate.set()
        await report_store.delete_report(db, paper_id)
        await db.locks.delete_one({"_id": f"scan:{paper_id}"})


# ---------- the event log ----------


async def test_follow_replays_after_n_then_waits_for_live_events():
    run = runs.Run(key="test:follow")
    for i in range(3):
        run.publish("progress", {"label": f"step {i}"})

    received: list[int] = []

    async def consume():
        async for event in run.follow(after=1):
            received.append(event.id)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.01)
    assert received == [2, 3]
    assert not task.done()

    run.publish("done", {})
    run.finish("done")
    await asyncio.wait_for(task, 1)
    assert received == [2, 3, 4]
    assert run.labels() == ["step 0", "step 1", "step 2"]


async def test_a_crashing_run_still_ends_its_log():
    async def body(run):
        run.publish("progress", {"label": "about to fail"})
        raise RuntimeError("boom")

    run = runs.start("test:crash", body)
    events = [e async for e in run.follow()]
    assert [e.event for e in events] == ["progress", "error"]
    assert events[-1].data == {"message": "boom"}
    await asyncio.wait_for(run.task, 1)
    assert run.state == "error"


# ---------- lease locks ----------


async def test_lease_conflict_takeover_after_expiry_and_owner_checks():
    db = db_module.get_db()
    key = "test:lease"
    await db.locks.delete_one({"_id": key})
    try:
        first = await locks.acquire(db, key, ttl=30)
        assert first is not None
        assert await locks.acquire(db, key) is None
        assert await locks.is_held(db, key)
        assert await first.renew()

        # The holder dies: its lease lapses and the next caller takes over.
        await db.locks.update_one(
            {"_id": key}, {"$set": {"expires_at": _now() - timedelta(seconds=1)}}
        )
        assert not await locks.is_held(db, key)
        second = await locks.acquire(db, key, ttl=30)
        assert second is not None and second.owner != first.owner

        # The old holder can neither renew nor release its successor's lease.
        assert not await first.renew()
        await first.release()
        assert (await db.locks.find_one({"_id": key}))["owner"] == second.owner

        await second.release()
        assert await db.locks.find_one({"_id": key}) is None
    finally:
        await db.locks.delete_one({"_id": key})


async def test_heartbeat_keeps_a_short_lease_alive():
    db = db_module.get_db()
    key = "test:heartbeat"
    await db.locks.delete_one({"_id": key})
    try:
        lease = await locks.acquire(db, key, ttl=0.3)
        assert lease is not None
        lease.start_heartbeat(interval=0.05)
        await asyncio.sleep(0.8)  # well past the original expiry
        assert await locks.acquire(db, key) is None, "heartbeat must renew"

        await lease.release()
        taken = await locks.acquire(db, key)
        assert taken is not None
        await taken.release()
    finally:
        await db.locks.delete_one({"_id": key})


async def test_without_heartbeat_a_lease_lapses():
    db = db_module.get_db()
    key = "test:lapse"
    await db.locks.delete_one({"_id": key})
    try:
        lease = await locks.acquire(db, key, ttl=0.1)
        assert lease is not None
        await asyncio.sleep(0.2)
        taken = await locks.acquire(db, key)
        assert taken is not None
        await taken.release()
    finally:
        await db.locks.delete_one({"_id": key})


@pytest.fixture(autouse=True)
def forget_runs():
    yield
    runs.clear()
