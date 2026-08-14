"""Bridge between agent nodes and the SSE stream.

Each run creates a queue that is injected into the LangGraph config. Nodes push
typed events; the SSE endpoint drains the queue while the graph runs, so the
chat bar can show what the agent is doing during long steps.
"""

import asyncio
from typing import Any

from langchain_core.runnables import RunnableConfig

from app.models.events import SSEMessage

SENTINEL = object()


class ProgressReporter:
    def __init__(self, queue: asyncio.Queue) -> None:
        self.queue = queue

    async def stage(
        self,
        stage: str,
        label: str,
        *,
        detail: str | None = None,
        count: int | None = None,
        done: int | None = None,
        total: int | None = None,
    ) -> None:
        await self.queue.put(
            SSEMessage(
                event="progress",
                data={
                    "stage": stage,
                    "label": label,
                    "detail": detail,
                    "count": count,
                    "done": done,
                    "total": total,
                },
            )
        )

    async def token(self, text: str) -> None:
        await self.queue.put(SSEMessage(event="token", data={"text": text}))

    async def graph_ready(self, chat_id: str, version: int) -> None:
        await self.queue.put(
            SSEMessage(
                event="graph_ready", data={"chat_id": chat_id, "version": version}
            )
        )

    async def report_ready(self, paper_id: str) -> None:
        await self.queue.put(
            SSEMessage(event="report_ready", data={"paper_id": paper_id})
        )

    async def error(self, message: str) -> None:
        await self.queue.put(SSEMessage(event="error", data={"message": message}))


class NullReporter(ProgressReporter):
    """Used when the pipeline runs outside an HTTP request (scripts, tests)."""

    def __init__(self) -> None:  # noqa: D107
        super().__init__(asyncio.Queue())

    async def stage(self, *args: Any, **kwargs: Any) -> None:
        return None

    async def token(self, text: str) -> None:
        return None

    async def graph_ready(self, chat_id: str, version: int) -> None:
        return None

    async def report_ready(self, paper_id: str) -> None:
        return None

    async def error(self, message: str) -> None:
        return None


def get_reporter(config: RunnableConfig | None) -> ProgressReporter:
    configurable = (config or {}).get("configurable") or {}
    reporter = configurable.get("progress")
    return reporter if isinstance(reporter, ProgressReporter) else NullReporter()


def get_settings_override(config: RunnableConfig | None) -> dict[str, Any]:
    configurable = (config or {}).get("configurable") or {}
    return configurable.get("settings") or {}
