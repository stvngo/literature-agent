"""Pick the paper the user should read first.

A cheap heuristic builds a shortlist (how many in-graph papers build on it, raw
citation count, whether it reads as foundational, and age); the planner model
makes the final call and explains why.
"""

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from app.agent.llm import planner_llm
from app.agent.progress import get_reporter, get_settings_override
from app.agent.state import AgentState
from app.models.schemas import GraphEdge, PaperNode

logger = logging.getLogger(__name__)

SYSTEM = """You choose the single best starting point in a literature-review graph.

Pick the paper a researcher new to this topic should read FIRST. Prefer a paper that
gives the conceptual foundation or the clearest overview, over a narrow recent result.
For a broad survey, a good survey paper or the origin paper is usually right.
For a deep dive, prefer the foundational method paper the rest builds on.

Return the id of the chosen paper and one sentence explaining why to start there."""


class RootChoice(BaseModel):
    paper_id: str
    reason: str


def shortlist(nodes: list[PaperNode], edges: list[GraphEdge], limit: int = 5) -> list[PaperNode]:
    downstream: dict[str, int] = {}
    for edge in edges:
        if edge.type in ("citation", "topic"):
            downstream[edge.source] = downstream.get(edge.source, 0) + 1

    def score(node: PaperNode) -> float:
        value = downstream.get(node.id, 0) * 3.0
        value += min((node.citation_count or 0) / 2000.0, 8.0)
        if node.characterization == "foundational":
            value += 5.0
        elif node.characterization == "survey":
            value += 4.0
        value += node.relevance.score * 3.0
        if node.year:
            value += max(0.0, (2015 - node.year) / 5.0)  # nudge toward older work
        return value

    return sorted(nodes, key=score, reverse=True)[:limit]


async def select_root(state: AgentState, config: RunnableConfig) -> dict:
    reporter = get_reporter(config)
    nodes = state.papers
    if not nodes:
        return {"root_id": None}

    await reporter.stage("selecting_root", "Choosing where you should start reading…")

    candidates = shortlist(nodes, state.edges)
    fallback = candidates[0]

    rendered = "\n\n".join(
        f"id: {n.id}\n  title: {n.title}\n  year: {n.year or 'unknown'}\n"
        f"  type: {n.characterization}\n  citations: {n.citation_count or 'unknown'}\n"
        f"  summary: {n.summary}"
        for n in candidates
    )

    llm = planner_llm(get_settings_override(config), max_tokens=2000).with_structured_output(RootChoice)
    try:
        choice: RootChoice = await llm.ainvoke(
            [
                SystemMessage(SYSTEM),
                HumanMessage(
                    f"Topic: {state.topic}\nMode: {state.mode}\n\nCandidates:\n\n{rendered}"
                ),
            ]
        )
        valid_ids = {n.id for n in nodes}
        root_id = choice.paper_id if choice.paper_id in valid_ids else fallback.id
        reason = choice.reason
    except Exception as exc:
        logger.warning("root selection failed, using heuristic top pick: %s", exc)
        root_id, reason = fallback.id, "Highest-impact foundational paper in this graph."

    return {"root_id": root_id, "root_reason": reason}
