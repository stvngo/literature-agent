"""Per-stage wall time, from the progress events nodes already emit.

`TimingReporter` stands in for the SSE reporter during an eval run: it keeps a
timestamp for each `stage()` call instead of queueing events for a browser.
A stage's duration is the gap to the next event (the last runs to the end).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from app.agent.progress import ProgressReporter


class TimingReporter(ProgressReporter):
    def __init__(self) -> None:
        super().__init__(asyncio.Queue())
        self.started = time.monotonic()
        self.events: list[dict[str, Any]] = []
        self.tokens = 0
        self.graph: tuple[str, int] | None = None
        self.errors: list[str] = []

    def _now(self) -> float:
        return round(time.monotonic() - self.started, 3)

    async def stage(self, stage: str, label: str, **kwargs: Any) -> None:
        self.events.append({"stage": stage, "label": label, "t": self._now()})

    async def token(self, text: str) -> None:
        self.tokens += 1

    async def graph_ready(self, chat_id: str, version: int) -> None:
        self.graph = (chat_id, version)
        self.events.append({"stage": "graph_ready", "label": f"Graph v{version} saved", "t": self._now()})

    async def report_ready(self, paper_id: str) -> None:
        return None

    async def error(self, message: str) -> None:
        self.errors.append(message)

    def stages(self, end: float | None = None) -> list[dict[str, Any]]:
        """Events with durations, plus a per-stage-name total."""
        end = self._now() if end is None else end
        out = []
        for i, event in enumerate(self.events):
            nxt = self.events[i + 1]["t"] if i + 1 < len(self.events) else end
            out.append({**event, "duration_s": round(max(nxt - event["t"], 0.0), 3)})
        return out


def node_timings(updates: list[tuple[str, float]], start: float) -> list[dict[str, Any]]:
    """Durations of pipeline nodes from (node name, completion time) pairs.

    LangGraph runs these nodes in sequence, so a node's time is the gap since the
    previous node finished.
    """
    out, previous = [], start
    for name, finished in updates:
        out.append({"node": name, "duration_s": round(finished - previous, 3)})
        previous = finished
    return out
