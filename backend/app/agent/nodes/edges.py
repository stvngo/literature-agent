"""Build the directed edges between papers.

Edge types:
  citation   - A cites B, so the edge runs B -> A. Because B is the older work,
               citation edges naturally point from foundational papers toward
               newer ones, which is what puts foundations near the root.
  topic      - papers sharing 3+ keywords (no LLM needed).
  similarity - LLM-judged, only for pairs sharing exactly 2 keywords, so the
               expensive judgement is spent where the cheap heuristic is unsure.
  temporal   - a fallback link that attaches otherwise-isolated papers to the
               nearest older related work, keeping the graph connected.

The result must be a DAG for the hierarchical layout, so cycles are broken.
"""

import asyncio
import logging
from itertools import combinations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from app.agent.llm import worker_llm
from app.agent.progress import get_reporter, get_settings_override
from app.agent.state import AgentState
from app.db import get_db
from app.models.schemas import GraphEdge, PaperNode
from app.services import paper_cache

logger = logging.getLogger(__name__)

MAX_SIMILARITY_PAIRS = 80
SIMILARITY_BATCH = 20

SYSTEM = """You judge whether pairs of research papers are meaningfully related.

For each pair return:
- pair_id: the id shown for the pair
- similar: true only if a researcher reading one would benefit from reading the other
- weight: 0.0-1.0 confidence
- note: a short clause naming the shared idea (max 12 words)

Papers that merely share a generic term are NOT similar."""


class PairJudgement(BaseModel):
    pair_id: int
    similar: bool
    weight: float = 0.5
    note: str = ""


class PairBatch(BaseModel):
    judgements: list[PairJudgement]


def _year(node: PaperNode) -> int:
    return node.year or 9999


def citation_edges(nodes: list[PaperNode], references: dict[str, list[str]]) -> list[GraphEdge]:
    """B -> A when A cites B and both are in the graph.

    `references` maps S2 paperId -> cited S2 paperIds. Nodes are matched on
    `node.s2_id`, not the id prefix: a node keeps its original id (say
    arxiv:...) after resolution has learned its S2 id.
    """
    by_s2: dict[str, str] = {}
    for node in nodes:
        if node.s2_id:
            by_s2[node.s2_id] = node.id

    edges: list[GraphEdge] = []
    seen: set[tuple[str, str]] = set()
    for node in nodes:
        if not node.s2_id:
            continue
        for referenced in references.get(node.s2_id, []):
            target_node = by_s2.get(referenced)
            if not target_node or target_node == node.id:
                continue
            pair = (target_node, node.id)
            if pair in seen:
                continue
            seen.add(pair)
            edges.append(
                GraphEdge(source=target_node, target=node.id, type="citation", weight=1.0)
            )
    return edges


def topic_edges(nodes: list[PaperNode], existing: set[tuple[str, str]]) -> tuple[list[GraphEdge], list[tuple[PaperNode, PaperNode]]]:
    """Strong keyword overlap becomes a topic edge; weak overlap becomes an LLM candidate."""
    edges: list[GraphEdge] = []
    candidates: list[tuple[PaperNode, PaperNode]] = []

    for a, b in combinations(nodes, 2):
        if (a.id, b.id) in existing or (b.id, a.id) in existing:
            continue
        shared = set(a.keywords) & set(b.keywords)
        if not shared:
            continue
        older, newer = (a, b) if _year(a) <= _year(b) else (b, a)
        if len(shared) >= 3:
            edges.append(
                GraphEdge(
                    source=older.id,
                    target=newer.id,
                    type="topic",
                    weight=min(1.0, len(shared) / 4),
                    note=", ".join(sorted(shared)[:3]),
                )
            )
        elif len(shared) == 2:
            candidates.append((older, newer))
    return edges, candidates


async def _judge_batch(llm, batch: list[tuple[int, PaperNode, PaperNode]]) -> list[PairJudgement]:
    rendered = "\n\n".join(
        f"[{pair_id}]\n  A: {a.title} — {a.summary}\n  B: {b.title} — {b.summary}"
        for pair_id, a, b in batch
    )
    try:
        result: PairBatch = await llm.ainvoke(
            [SystemMessage(SYSTEM), HumanMessage(f"Pairs:\n\n{rendered}")]
        )
        return result.judgements
    except Exception as exc:
        logger.warning("similarity batch failed: %s", exc)
        return []


async def similarity_edges(
    candidates: list[tuple[PaperNode, PaperNode]], overrides: dict
) -> list[GraphEdge]:
    if not candidates:
        return []
    capped = candidates[:MAX_SIMILARITY_PAIRS]
    indexed = [(i, a, b) for i, (a, b) in enumerate(capped)]
    llm = worker_llm(overrides).with_structured_output(PairBatch)
    batches = [
        indexed[i : i + SIMILARITY_BATCH] for i in range(0, len(indexed), SIMILARITY_BATCH)
    ]
    results = await asyncio.gather(*(_judge_batch(llm, b) for b in batches))

    edges: list[GraphEdge] = []
    for judgements in results:
        for judgement in judgements:
            if not judgement.similar or not (0 <= judgement.pair_id < len(capped)):
                continue
            older, newer = capped[judgement.pair_id]
            edges.append(
                GraphEdge(
                    source=older.id,
                    target=newer.id,
                    type="similarity",
                    weight=max(0.1, min(1.0, judgement.weight)),
                    note=judgement.note or None,
                )
            )
    return edges


def temporal_edges(nodes: list[PaperNode], edges: list[GraphEdge]) -> list[GraphEdge]:
    """Attach isolated papers to the nearest older paper that shares a keyword."""
    connected = {e.source for e in edges} | {e.target for e in edges}
    isolated = [n for n in nodes if n.id not in connected]
    if not isolated or len(nodes) < 2:
        return []

    ordered = sorted(nodes, key=_year)
    extra: list[GraphEdge] = []
    for node in isolated:
        older = [n for n in ordered if _year(n) <= _year(node) and n.id != node.id]
        if not older:
            continue
        best = max(
            older,
            key=lambda other: (
                len(set(other.keywords) & set(node.keywords)),
                other.citation_count or 0,
            ),
        )
        extra.append(
            GraphEdge(source=best.id, target=node.id, type="temporal", weight=0.3)
        )
    return extra


def break_cycles(nodes: list[PaperNode], edges: list[GraphEdge]) -> list[GraphEdge]:
    """Drop back-edges so the layout has a valid DAG to lay out."""
    years = {n.id: _year(n) for n in nodes}
    # Data errors show up as an edge pointing from a newer paper to an older one.
    forward = [
        e for e in edges if years.get(e.source, 0) <= years.get(e.target, 0)
    ]

    adjacency: dict[str, list[int]] = {}
    for index, edge in enumerate(forward):
        adjacency.setdefault(edge.source, []).append(index)

    WHITE, GREY, BLACK = 0, 1, 2
    color: dict[str, int] = {n.id: WHITE for n in nodes}
    removed: set[int] = set()

    def visit(node_id: str) -> None:
        color[node_id] = GREY
        for index in adjacency.get(node_id, []):
            if index in removed:
                continue
            target = forward[index].target
            state = color.get(target, WHITE)
            if state == GREY:
                removed.add(index)  # back edge closes a cycle
            elif state == WHITE:
                visit(target)
        color[node_id] = BLACK

    for node in nodes:
        if color.get(node.id, WHITE) == WHITE:
            visit(node.id)

    return [e for i, e in enumerate(forward) if i not in removed]


async def build_edges(state: AgentState, config: RunnableConfig) -> dict:
    reporter = get_reporter(config)
    nodes = state.papers
    if len(nodes) < 2:
        return {"edges": []}

    await reporter.stage("building_edges", "Building the graph…")

    # References were fetched with the metadata in resolve_metadata; anything
    # missing from state is looked up in the paper cache (no network call).
    references = dict(state.references)
    missing = [n.s2_id for n in nodes if n.s2_id and n.s2_id not in references]
    if missing:
        references.update(await paper_cache.references_for(get_db(), missing))

    edges = citation_edges(nodes, references)
    existing = {(e.source, e.target) for e in edges}
    await reporter.stage(
        "citation_edges",
        f"Found {len(edges)} citation links",
        count=len(edges),
    )

    topic, candidates = topic_edges(nodes, existing)
    edges.extend(topic)

    if candidates:
        await reporter.stage(
            "similarity_edges",
            f"Comparing {min(len(candidates), MAX_SIMILARITY_PAIRS)} related pairs…",
        )
        edges.extend(await similarity_edges(candidates, get_settings_override(config)))

    edges.extend(temporal_edges(nodes, edges))
    edges = break_cycles(nodes, edges)

    await reporter.stage(
        "edges_built", f"Connected {len(edges)} relationships", count=len(edges)
    )
    return {"edges": edges}
