from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

Characterization = Literal[
    "foundational",
    "survey",
    "recent_advance",
    "different_method",
    "similar_idea",
    "application",
    "benchmark",
]

EdgeType = Literal["citation", "similarity", "topic", "temporal"]
ChangeType = Literal["initial", "expand", "partial_update", "rebuild"]
Mode = Literal["broad_survey", "deep_dive"]
Action = Literal["build", "expand", "partial_update", "rebuild", "chat_only"]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Relevance(BaseModel):
    score: float = 0.5
    explanation: str = ""


class PaperNode(BaseModel):
    """A paper in the knowledge graph. `id` is prefixed: s2:<id> | arxiv:<id> | doi:<doi>."""

    id: str
    title: str
    abstract: str | None = None
    summary: str = ""
    keywords: list[str] = Field(default_factory=list)
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    date: str | None = None
    venue: str | None = None
    url: str | None = None
    pdf_url: str | None = None
    source: str = "semantic_scholar"
    citation_count: int | None = None
    characterization: Characterization = "recent_advance"
    relevance: Relevance = Field(default_factory=Relevance)
    depth: int = 0


class RawPaper(BaseModel):
    """A normalized search hit, before ranking and enrichment.

    Lives here (not in agent/state) so the API clients can produce it without
    importing agent internals.
    """

    source: Literal["semantic_scholar", "arxiv", "web"] = "semantic_scholar"
    s2_id: str | None = None
    arxiv_id: str | None = None
    doi: str | None = None
    title: str = ""
    abstract: str | None = None
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    date: str | None = None
    venue: str | None = None
    url: str | None = None
    pdf_url: str | None = None
    citation_count: int | None = None
    reference_ids: list[str] = Field(default_factory=list)

    @property
    def node_id(self) -> str:
        if self.s2_id:
            return f"s2:{self.s2_id}"
        if self.arxiv_id:
            return f"arxiv:{self.arxiv_id}"
        if self.doi:
            return f"doi:{self.doi}"
        return f"title:{normalize_title(self.title)[:80]}"


def normalize_title(title: str) -> str:
    """Lowercase, strip punctuation and collapse whitespace — the dedup fallback key."""
    lowered = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in title.lower())
    return " ".join(lowered.split())


class GraphEdge(BaseModel):
    source: str
    target: str
    type: EdgeType
    weight: float = 1.0
    note: str | None = None


class GraphStats(BaseModel):
    node_count: int = 0
    edge_count: int = 0
    papers_considered: int = 0


class GraphVersion(BaseModel):
    chat_id: str
    version: int
    parent_version: int | None = None
    change_type: ChangeType = "initial"
    created_at: datetime = Field(default_factory=utcnow)
    topic: str = ""
    mode: Mode = "broad_survey"
    root_id: str | None = None
    root_reason: str = ""
    nodes: list[PaperNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    stats: GraphStats = Field(default_factory=GraphStats)


class GraphVersionMeta(BaseModel):
    """Version list entry — no nodes/edges, cheap to fetch."""

    version: int
    parent_version: int | None = None
    change_type: ChangeType
    created_at: datetime
    topic: str
    mode: Mode
    stats: GraphStats


class ChatMessage(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime = Field(default_factory=utcnow)
    graph_version: int | None = None
    stages: list[str] = Field(default_factory=list)


class Chat(BaseModel):
    id: str
    username: str
    title: str = "New chat"
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    latest_version: int | None = None
    messages: list[ChatMessage] = Field(default_factory=list)


class ChatSummary(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    latest_version: int | None = None


class User(BaseModel):
    username: str
    created_at: datetime = Field(default_factory=utcnow)


# ---- request bodies ----


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)


class CreateChatRequest(BaseModel):
    username: str
    title: str | None = None


class SendMessageRequest(BaseModel):
    content: str = Field(min_length=1)


class SettingsPayload(BaseModel):
    planner_model: str
    worker_model: str
    max_nodes_broad: int
    max_nodes_deep: int
