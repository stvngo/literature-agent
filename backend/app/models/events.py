"""SSE event payloads emitted during an agent run.

The frontend renders `progress` events in two places: an inline stage checklist
in the message list, and a live status line in the chat bar. Every agent node
emits a stage-start event so the status line is never stale during long steps.
"""

from typing import Any, Literal

from pydantic import BaseModel


class ProgressEvent(BaseModel):
    stage: str
    label: str
    detail: str | None = None
    count: int | None = None
    done: int | None = None
    total: int | None = None


class TokenEvent(BaseModel):
    text: str


class GraphReadyEvent(BaseModel):
    chat_id: str
    version: int


class ReportReadyEvent(BaseModel):
    paper_id: str


class DoneEvent(BaseModel):
    message_id: str


class ErrorEvent(BaseModel):
    message: str


EventName = Literal[
    "progress", "token", "graph_ready", "report_ready", "done", "error"
]


class SSEMessage(BaseModel):
    event: EventName
    data: dict[str, Any]
