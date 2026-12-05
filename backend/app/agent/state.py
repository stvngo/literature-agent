from typing import Any

from pydantic import BaseModel, Field

from app.models.schemas import (
    Action,
    GraphEdge,
    Mode,
    PaperNode,
    RawPaper,
)


class SearchQuery(BaseModel):
    text: str
    source: str = "arxiv"  # arxiv | semantic_scholar | web


class AgentState(BaseModel):
    """State threaded through the LangGraph pipeline."""

    model_config = {"arbitrary_types_allowed": True}

    chat_id: str
    user_message: str
    chat_history: list[dict[str, str]] = Field(default_factory=list)

    # Files the user attached to this chat, already extracted to text.
    attachments: list[dict[str, Any]] = Field(default_factory=list)
    # Papers identified from those attachments. These bypass the relevance cut —
    # a paper the user supplied must appear in the graph.
    seed_papers: list[RawPaper] = Field(default_factory=list)
    pinned_ids: list[str] = Field(default_factory=list)

    # Context about the graph that already exists on this chat (if any).
    existing_graph_summary: str | None = None
    existing_version: int | None = None
    existing_nodes: list[PaperNode] = Field(default_factory=list)
    existing_edges: list[GraphEdge] = Field(default_factory=list)
    # The existing graph's starting paper, so a chat_only answer ("which should
    # I read first?") knows it without re-running root selection.
    existing_root_id: str | None = None
    existing_root_reason: str = ""

    # Decisions from analyze_intent
    action: Action | None = None
    mode: Mode | None = None
    topic: str | None = None
    focus_hint: str | None = None

    # Pipeline data
    queries: list[SearchQuery] = Field(default_factory=list)
    raw_papers: list[RawPaper] = Field(default_factory=list)
    # node_id -> {"score": float, "reason": str}, produced by rank_filter
    scores: dict[str, dict[str, Any]] = Field(default_factory=dict)
    papers: list[PaperNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    root_id: str | None = None
    root_reason: str = ""
    papers_considered: int = 0

    # Outputs
    graph_version: int | None = None
    assistant_reply: str = ""
    error: str | None = None
    settings: dict[str, Any] = Field(default_factory=dict)
