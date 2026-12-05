from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, model_validator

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
ReportStatus = Literal["pending", "running", "ready", "error"]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Relevance(BaseModel):
    score: float = 0.5
    explanation: str = ""


PaperSource = Literal["semantic_scholar", "arxiv", "web", "openalex", "citation"]


class PaperNode(BaseModel):
    """A paper in the knowledge graph. `id` is prefixed: s2:<id> | arxiv:<id> | doi:<doi>.

    `id` is stable for the life of a chat: once a paper is in a graph it keeps
    that id across expands and rebuilds, because reports are keyed on it. The
    identity fields below are what match a paper across sources instead. Graphs
    saved before they existed lack them, so they are recovered from the id
    prefix on load.
    """

    id: str
    s2_id: str | None = None
    arxiv_id: str | None = None
    doi: str | None = None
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

    @model_validator(mode="after")
    def _identity_from_id(self) -> "PaperNode":
        prefix, _, rest = self.id.partition(":")
        if rest:
            if prefix == "s2" and not self.s2_id:
                self.s2_id = rest
            elif prefix == "arxiv" and not self.arxiv_id:
                self.arxiv_id = rest
            elif prefix == "doi" and not self.doi:
                self.doi = rest
        return self

    def identity_keys(self) -> list[str]:
        return identity_keys(self.s2_id, self.arxiv_id, self.doi, self.title)


class RawPaper(BaseModel):
    """A normalized search hit, before ranking and enrichment.

    Lives here (not in agent/state) so the API clients can produce it without
    importing agent internals.
    """

    # "citation" marks a paper added by citation snowballing: it was cited by
    # several candidates rather than returned by any search.
    source: PaperSource = "semantic_scholar"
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

    def identity_keys(self) -> list[str]:
        return identity_keys(self.s2_id, self.arxiv_id, self.doi, self.title)


def normalize_title(title: str) -> str:
    """Lowercase, strip punctuation and collapse whitespace — the dedup fallback key."""
    lowered = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in title.lower())
    return " ".join(lowered.split())


def identity_keys(
    s2_id: str | None, arxiv_id: str | None, doi: str | None, title: str | None
) -> list[str]:
    """Every key a paper can be recognised by, strongest first.

    Two records are the same paper if they share any one of these.
    """
    keys = []
    if doi:
        keys.append(f"doi:{doi.lower()}")
    if arxiv_id:
        keys.append(f"arxiv:{arxiv_id.lower()}")
    if s2_id:
        keys.append(f"s2:{s2_id}")
    normalized = normalize_title(title or "")
    if normalized:
        keys.append(f"title:{normalized}")
    return keys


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


class Attachment(BaseModel):
    """A file the user attached, already converted to text at upload time."""

    id: str
    filename: str
    kind: Literal["text", "pdf", "image"] = "text"
    method: str = "direct"  # direct | pypdf | claude-pdf | claude-vision
    chars: int = 0
    pages: int | None = None
    truncated: bool = False
    warning: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    text: str = ""


class AttachmentMeta(BaseModel):
    """What the API returns — the extracted text stays server-side."""

    id: str
    filename: str
    kind: str
    method: str
    chars: int
    pages: int | None = None
    truncated: bool = False
    warning: str | None = None
    created_at: datetime

    @classmethod
    def of(cls, attachment: "Attachment") -> "AttachmentMeta":
        return cls(**attachment.model_dump(exclude={"text"}))


class ChatMessage(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime = Field(default_factory=utcnow)
    graph_version: int | None = None
    stages: list[str] = Field(default_factory=list)
    attachments: list[AttachmentMeta] = Field(default_factory=list)


class Chat(BaseModel):
    id: str
    username: str
    title: str = "New chat"
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    latest_version: int | None = None
    messages: list[ChatMessage] = Field(default_factory=list)
    attachments: list[Attachment] = Field(default_factory=list)


class ChatSummary(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    latest_version: int | None = None


class User(BaseModel):
    username: str
    created_at: datetime = Field(default_factory=utcnow)


# ---- deep-scan reports ----


class ReportFigure(BaseModel):
    """A figure cropped out of the paper's PDF.

    Only `key` is persisted. `url` is filled in per-request by the router,
    because an R2 presigned URL expires and must never be baked into a document.
    """

    label: str
    key: str
    page: int
    width: int
    height: int
    caption: str = ""
    url: str | None = None


class PaperReport(BaseModel):
    """A condensation of one paper. Keyed on the paper, not on a graph node —
    nodes are embedded in each GraphVersion, so an expand or rebuild would
    discard every report. Keying on the paper also makes a scan done in one chat
    free in every other chat containing the same paper."""

    paper_id: str
    title: str = ""
    status: ReportStatus = "pending"
    markdown: str = ""
    figures: list[ReportFigure] = Field(default_factory=list)
    model: str = ""
    source: str = ""  # pdf_url | arxiv | attachment | cache
    text_method: str = ""  # pypdf | claude-pdf
    created_at: datetime = Field(default_factory=utcnow)
    error: str | None = None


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


class ScanRequest(BaseModel):
    """What the clicked node already knows, so the scan skips a graph lookup."""

    title: str = ""
    pdf_url: str | None = None
    arxiv_id: str | None = None
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    citation_count: int | None = None
    abstract: str | None = None
    attachment_chat_id: str | None = None
    attachment_id: str | None = None
    force: bool = False
