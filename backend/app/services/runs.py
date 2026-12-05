"""Background runs that outlive the HTTP request that started them.

A graph build takes 60-90 seconds and a deep scan minutes; a tab refresh used to
cancel either one mid-flight. Here a run is an `asyncio.Task` owned by this
module's registry rather than by any request, and it records everything it
emits in an ordered event log:

- every event gets an incrementing integer id, starting at 1;
- any number of followers can read the log from any point (`follow(after=n)`)
  and then wait for new events, so a client that drops simply reconnects with
  the last id it saw and the stream resumes with nothing lost or repeated;
- a client disconnecting ends only its follower, never the run.

Finished runs stay in memory for `run_retention_seconds` so a client that
reconnects just after the end still sees the terminal event, then are evicted.

**The log is per process.** A run started on one worker cannot be followed from
another; reattaching needs sticky routing (or a shared broker such as Redis
streams in place of the in-memory list). The *lock* that makes "one run per
chat" hold is in Mongo (`services/locks.py`) and does work across workers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel

from app.config import get_settings
from app.models.events import SSEMessage
from app.models.schemas import utcnow

logger = logging.getLogger(__name__)

RunState = Literal["running", "done", "error"]
TERMINAL_EVENTS = frozenset({"done", "error"})


@dataclass(frozen=True)
class RunEvent:
    id: int
    event: str
    data: dict[str, Any]


class RunSink(asyncio.Queue):
    """Queue-shaped adapter so `ProgressReporter` can publish into a run.

    The reporter only ever calls `put`; routing that into the log means the
    agent and scan pipelines need no knowledge of runs at all.
    """

    def __init__(self, run: Run) -> None:
        super().__init__()
        self._run = run

    async def put(self, item: SSEMessage) -> None:  # type: ignore[override]
        self._run.publish(item.event, item.data)

    def put_nowait(self, item: SSEMessage) -> None:  # type: ignore[override]
        self._run.publish(item.event, item.data)


@dataclass
class Run:
    key: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    state: RunState = "running"
    started_at: datetime = field(default_factory=utcnow)
    finished_at: datetime | None = None
    events: list[RunEvent] = field(default_factory=list)
    task: asyncio.Task | None = None
    _changed: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def last_event_id(self) -> int:
        return len(self.events)

    @property
    def finished(self) -> bool:
        return self.state != "running"

    @property
    def ended(self) -> bool:
        """Whether a terminal event has been published (the run may still be
        tidying up — `finished` is set a moment later)."""
        return bool(self.events) and self.events[-1].event in TERMINAL_EVENTS

    @property
    def sink(self) -> RunSink:
        return RunSink(self)

    def _wake(self) -> None:
        # Swap in a fresh Event so every current waiter wakes exactly once and
        # later waiters block until the next change.
        changed, self._changed = self._changed, asyncio.Event()
        changed.set()

    def publish(self, event: str, data: dict[str, Any]) -> RunEvent:
        if self.finished:
            raise RuntimeError(f"run {self.id} already finished")
        record = RunEvent(id=len(self.events) + 1, event=event, data=data)
        self.events.append(record)
        self._wake()
        return record

    def finish(self, state: RunState) -> None:
        self.state = state
        self.finished_at = utcnow()
        self._wake()

    def labels(self) -> list[str]:
        """Progress labels so far — the stage list stored on the reply."""
        return [
            str(e.data["label"])
            for e in self.events
            if e.event == "progress" and e.data.get("label")
        ]

    async def follow(self, after: int = 0) -> AsyncIterator[RunEvent]:
        """Yield events with id > `after`, then live ones until the run ends."""
        position = max(0, after)
        while True:
            waiter = self._changed
            while position < len(self.events):
                yield self.events[position]
                position += 1
            if self.finished:
                return
            await waiter.wait()


async def sse_frames(run: Run, after: int = 0) -> AsyncIterator[dict[str, str]]:
    """`follow`, framed for sse-starlette, with each event's id on the wire.

    When the client goes away sse-starlette cancels this generator — which
    stops following and leaves the run itself untouched.
    """
    async for record in run.follow(after):
        yield {
            "id": str(record.id),
            "event": record.event,
            "data": json.dumps(record.data),
        }


_runs: dict[str, Run] = {}


def get(key: str) -> Run | None:
    """The active or most recent run for `key` in this process, if retained."""
    return _runs.get(key)


def start(key: str, body: Callable[[Run], Awaitable[RunState]]) -> Run:
    """Start `body(run)` as a background task and register it under `key`.

    `body` returns the final state. It is responsible for publishing its own
    terminal event (`done` or `error`) — a raised exception is still recorded
    as an `error` event here, so a follower is never left waiting.

    The caller must already hold the lease for `key`: the registry assumes at
    most one live run per key and simply replaces any finished predecessor.
    """
    run = Run(key=key)
    _runs[key] = run

    async def runner() -> None:
        state: RunState = "error"
        try:
            state = await body(run)
        except asyncio.CancelledError:
            if not run.ended:
                run.publish("error", {"message": "The run was interrupted."})
            raise
        except Exception as exc:
            logger.exception("run %s (%s) failed", run.id, key)
            if not run.ended:
                run.publish("error", {"message": str(exc)})
        finally:
            if not run.finished:
                run.finish(state)
            _schedule_eviction(run)

    run.task = asyncio.create_task(runner(), name=f"run:{key}")
    return run


def _schedule_eviction(run: Run) -> None:
    def evict() -> None:
        if _runs.get(run.key) is run:
            del _runs[run.key]

    try:
        asyncio.get_running_loop().call_later(
            get_settings().run_retention_seconds, evict
        )
    except RuntimeError:  # no loop: the process is shutting down anyway
        evict()


def clear() -> None:
    """Forget every run. For tests."""
    _runs.clear()


class RunStatus(BaseModel):
    """What `GET /api/chats/{id}/run` reports."""

    run_id: str | None
    state: RunState
    last_event_id: int
    started_at: datetime | None = None
    finished_at: datetime | None = None
    # False when only the Mongo lease shows a run in progress — it is on
    # another worker, so its event log cannot be followed from this one.
    attachable: bool = True

    @classmethod
    def of(cls, run: Run) -> RunStatus:
        return cls(
            run_id=run.id,
            state=run.state,
            last_event_id=run.last_event_id,
            started_at=run.started_at,
            finished_at=run.finished_at,
        )
