"""Build the directed edges between papers.

Edge types:
  citation   - A cites B, so the edge runs B -> A. Because B is the older work,
               citation edges naturally point from foundational papers toward
               newer ones, which is what puts foundations near the root.
  topic      - papers sharing 3+ keywords (no LLM needed).
  similarity - LLM-judged, only for pairs sharing exactly 2 keywords, so the
               expensive judgement is spent where the cheap heuristic is unsure.
  temporal   - a fallback link that attaches otherwise-isolated papers to the
               nearest older work sharing at least one keyword; a paper with
               no such neighbour stays isolated rather than get a made-up link.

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
from app.clients import semantic_scholar as s2
from app.models.schemas import GraphEdge, PaperNode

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
    """B -> A when A cites B and both are in the graph."""
    by_s2: dict[str, str] = {}
    for node in nodes:
        if node.id.startswith("s2:"):
            by_s2[node.id[3:]] = node.id

    edges: list[GraphEdge] = []
    seen: set[tuple[str, str]] = set()
    for node in nodes:
        if not node.id.startswith("s2:"):
            continue
        citing_id = node.id[3:]
        for referenced in references.get(citing_id, []):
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
    """Attach isolated papers to the nearest older paper that shares a keyword.

    A paper that shares no keyword with any older paper stays isolated: an
    edge with nothing behind it would assert a relationship that does not
    exist, and the renderers anchor disconnected components on their own.
    """
    connected = {e.source for e in edges} | {e.target for e in edges}
    isolated = [n for n in nodes if n.id not in connected]
    if not isolated or len(nodes) < 2:
        return []

    ordered = sorted(nodes, key=_year)
    extra: list[GraphEdge] = []
    for node in isolated:
        mine = set(node.keywords)
        older = [
            (len(set(n.keywords) & mine), n)
            for n in ordered
            if _year(n) <= _year(node) and n.id != node.id
        ]
        related = [(shared, n) for shared, n in older if shared > 0]
        if not related:
            continue
        _, best = max(
            related, key=lambda item: (item[0], item[1].citation_count or 0)
        )
        extra.append(
            GraphEdge(source=best.id, target=node.id, type="temporal", weight=0.3)
        )
    return extra


def break_cycles(nodes: list[PaperNode], edges: list[GraphEdge]) -> list[GraphEdge]:
    """Return a DAG subset of `edges`, preserving their order.

    Citation edges are facts from Semantic Scholar, so they are never dropped
    for pointing from a later year to an earlier one: an arXiv preprint citing
    a paper that S2 dates by its later venue year is common, and an unknown year
    says nothing either way. Non-citation edges are inferred, so one that runs
    newer -> older is dropped — but only when both years are known.

    Cycles are then broken greedily: edges are admitted in priority order
    (citation first, then year-consistent before inverted, then by weight) and
    any edge that would close a cycle among those already admitted is skipped.
    Graphs are capped at ~150 nodes, so a reachability check per edge is cheap.
    """
    years = {n.id: n.year for n in nodes}

    def inverted(edge: GraphEdge) -> bool:
        source, target = years.get(edge.source), years.get(edge.target)
        return source is not None and target is not None and source > target

    candidates = [
        (index, edge)
        for index, edge in enumerate(edges)
        if edge.source != edge.target
        and (edge.type == "citation" or not inverted(edge))
    ]
    candidates.sort(
        key=lambda item: (
            item[1].type != "citation",
            inverted(item[1]),
            -item[1].weight,
            item[0],
        )
    )

    adjacency: dict[str, set[str]] = {}

    def reaches(start: str, goal: str) -> bool:
        stack, seen = [start], {start}
        while stack:
            current = stack.pop()
            if current == goal:
                return True
            for nxt in adjacency.get(current, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False

    kept: set[int] = set()
    for index, edge in candidates:
        if reaches(edge.target, edge.source):
            continue  # would close a cycle
        adjacency.setdefault(edge.source, set()).add(edge.target)
        kept.add(index)

    return [edge for index, edge in enumerate(edges) if index in kept]


async def build_edges(state: AgentState, config: RunnableConfig) -> dict:
    reporter = get_reporter(config)
    nodes = state.papers
    if len(nodes) < 2:
        return {"edges": []}

    await reporter.stage("building_edges", "Building the graph…")

    s2_ids = [n.id[3:] for n in nodes if n.id.startswith("s2:")]
    references = await s2.fetch_references(s2_ids) if s2_ids else {}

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
