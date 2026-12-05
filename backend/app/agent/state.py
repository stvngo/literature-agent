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

    # Decisions from analyze_intent
    action: Action | None = None
    mode: Mode | None = None
    topic: str | None = None
    focus_hint: str | None = None

    # Pipeline data
    queries: list[SearchQuery] = Field(default_factory=list)
    raw_papers: list[RawPaper] = Field(default_factory=list)
    # node_id -> {"score": float, "reason": str, "rank_score": float},
    # produced by rank_filter. "score" is the LLM relevance alone.
    scores: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # SPECTER2 vectors (768 floats) keyed by node id. Filled by resolve_metadata
    # and snowball_citations for every candidate, then pruned by enrich_papers to
    # exactly the final node set — new papers and carried-forward existing ones.
    # Kept here, not on PaperNode, so stored graph versions stay small. A node
    # S2 has no embedding for is simply absent.
    embeddings: dict[str, list[float]] = Field(default_factory=dict)
    # S2 paperId -> S2 paperIds it cites, for every resolved paper (candidates,
    # snowballed papers and existing nodes). Pruned with `embeddings`.
    references: dict[str, list[str]] = Field(default_factory=dict)
    # node_id -> how many other candidates cite it (in-candidate co-citation),
    # computed by snowball_citations and used by rank_filter.
    cocitations: dict[str, int] = Field(default_factory=dict)
    # existing node id -> S2 paperId, for carried-forward nodes whose stored
    # record lacked one (e.g. saved under an arxiv: id). Applied on merge.
    existing_s2_ids: dict[str, str] = Field(default_factory=dict)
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
