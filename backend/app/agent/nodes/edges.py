"""Build the directed edges between papers.

Edge types:
  citation   - A cites B, so the edge runs B -> A. Because B is the older work,
               citation edges naturally point from foundational papers toward
               newer ones, which is what puts foundations near the root.
  similarity - SPECTER2 cosine similarity between the two papers' embeddings.
               Above SIM_OUTRIGHT the edge is added with no model call; pairs
               in [SIM_JUDGE_FLOOR, SIM_OUTRIGHT) go to the LLM judge, best
               first; nothing below. See the calibration note on the constants.
  topic      - papers sharing 3+ canonical keywords. With embeddings, only for
               pairs where at least one paper has no vector: there the keywords
               are the only signal, and elsewhere cosine already decides.
  temporal   - a fallback link that attaches otherwise-isolated papers to the
               nearest older related work, keeping the graph connected.

Similarity and topic edges together are capped per node (greedily, strongest
first) so a dense neighbourhood does not turn into a hairball, and never
duplicate a pair that already has a citation edge.

When fewer than half the nodes have embeddings the keyword logic runs instead:
3+ shared keywords is a topic edge, exactly 2 is an LLM candidate.

The result must be a DAG for the hierarchical layout, so cycles are broken.
"""

import asyncio
import logging
import math
from itertools import combinations
from operator import mul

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

# --- Embedding thresholds -------------------------------------------------
# Calibrated on SPECTER2 vectors fetched from S2 for 264 papers in 8 real
# graphs (7 topics: GNNs, efficient attention, RAG, VAEs x2, chain-of-thought,
# token-level reasoning, cell tracking). Raw cosine, measured per pair class:
#
#   class                          n     p10    p50    p90
#   cross-topic (different graphs) 5000  0.784  0.842  0.886
#   same graph, no edge            4456  0.848  0.889  0.927
#   LLM-judged similar (old pass)  191   0.878  0.913  0.946
#   citation edge                  405   0.890  0.925  0.950
#
# SPECTER2 cosines are compressed into a narrow, high band, so these numbers
# look large; what matters is where the classes separate. Share of each class
# at or above a threshold:
#
#   t       cross-topic  same-graph-no-edge  LLM-similar  citation
#   0.920   0.60%        15.7%               41.9%        57.3%
#   0.945   0.00%         2.0%               10.5%        17.3%
#
# SIM_OUTRIGHT = 0.945: no cross-topic pair reaches it and only 2% of
# unconnected same-graph pairs do (spot-checked: those are genuinely close,
# e.g. two ELBO-decomposition VAEs, two sparse-attention kernels).
# SIM_JUDGE_FLOOR = 0.92: below it a pair is about as similar as two papers
# from different topics (0.6% of cross-topic pairs exceed it), so it is not
# worth a judgement. The band between them is where cosine is unsure: in a
# 50-node graph it holds a few hundred pairs, so the judge's 80-pair cap
# always takes the highest-cosine ones. Mean-centring the vectors per graph
# was tried and separated related from unrelated pairs worse (ROC AUC 0.69 vs
# 0.79 for raw cosine), so raw cosine is used.
SIM_OUTRIGHT = 0.945
SIM_JUDGE_FLOOR = 0.92
# Cosine at which an outright edge gets full weight (link width in the UI).
SIM_FULL_WEIGHT = 0.97
# Most similarity + topic edges any one node may have.
MAX_SOFT_EDGES_PER_NODE = 4
# Below this share of nodes with embeddings, fall back to keyword overlap.
MIN_EMBEDDING_COVERAGE = 0.5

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


def _oriented(a: PaperNode, b: PaperNode) -> tuple[PaperNode, PaperNode]:
    """(older, newer), so soft edges run the same way citation edges do."""
    return (a, b) if _year(a) <= _year(b) else (b, a)


def _unit(vector: list[float] | None) -> list[float] | None:
    if not vector:
        return None
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm > 0 else None


def cosine(a: list[float], b: list[float]) -> float:
    ua, ub = _unit(a), _unit(b)
    if ua is None or ub is None:
        return 0.0
    return sum(map(mul, ua, ub))


def embedding_coverage(nodes: list[PaperNode], embeddings: dict[str, list[float]]) -> float:
    if not nodes:
        return 0.0
    return sum(1 for n in nodes if embeddings.get(n.id)) / len(nodes)


def _outright_weight(similarity: float) -> float:
    span = SIM_FULL_WEIGHT - SIM_JUDGE_FLOOR
    return round(max(0.1, min(1.0, (similarity - SIM_JUDGE_FLOOR) / span)), 3)


def embedding_edges(
    nodes: list[PaperNode],
    embeddings: dict[str, list[float]],
    existing: set[tuple[str, str]],
    *,
    per_node: int = MAX_SOFT_EDGES_PER_NODE,
) -> tuple[list[GraphEdge], list[tuple[PaperNode, PaperNode]]]:
    """Similarity edges from SPECTER2 cosine, plus LLM candidates best-first.

    Pairs are walked strongest first and each node accepts at most `per_node`
    soft edges, so every node keeps its nearest neighbours and nothing more.
    A pair at or above SIM_OUTRIGHT becomes a similarity edge immediately; a
    pair in the judge band becomes a candidate and *reserves* its slot, so a
    rejection leaves the node with fewer edges rather than re-filling the slot
    with a weaker pair. Candidates are therefore already in cosine order and
    capped at MAX_SIMILARITY_PAIRS.

    A pair where either paper has no vector falls back to keywords: 3+ shared
    is a topic edge, exactly 2 a candidate (after all the cosine ones).
    Pairs already joined by a citation edge are skipped in either direction.
    """
    units = {n.id: u for n in nodes if (u := _unit(embeddings.get(n.id))) is not None}
    linked = {frozenset(pair) for pair in existing}

    scored: list[tuple[float, PaperNode, PaperNode]] = []
    keyword_pairs: list[tuple[set[str], PaperNode, PaperNode]] = []
    for a, b in combinations(nodes, 2):
        if a.id == b.id or frozenset((a.id, b.id)) in linked:
            continue
        ua, ub = units.get(a.id), units.get(b.id)
        if ua is not None and ub is not None:
            similarity = sum(map(mul, ua, ub))
            if similarity >= SIM_JUDGE_FLOOR:
                scored.append((similarity, a, b))
            continue
        shared = set(a.keywords) & set(b.keywords)
        if len(shared) >= 2:
            keyword_pairs.append((shared, a, b))

    scored.sort(key=lambda t: (-t[0], t[1].id, t[2].id))
    keyword_pairs.sort(key=lambda t: (-len(t[0]), t[1].id, t[2].id))

    degree: dict[str, int] = {}

    def claim(a: PaperNode, b: PaperNode) -> bool:
        if degree.get(a.id, 0) >= per_node or degree.get(b.id, 0) >= per_node:
            return False
        degree[a.id] = degree.get(a.id, 0) + 1
        degree[b.id] = degree.get(b.id, 0) + 1
        return True

    edges: list[GraphEdge] = []
    candidates: list[tuple[PaperNode, PaperNode]] = []
    for similarity, a, b in scored:
        outright = similarity >= SIM_OUTRIGHT
        if not outright and len(candidates) >= MAX_SIMILARITY_PAIRS:
            continue
        if not claim(a, b):
            continue
        older, newer = _oriented(a, b)
        if outright:
            shared = sorted(set(a.keywords) & set(b.keywords))
            edges.append(
                GraphEdge(
                    source=older.id,
                    target=newer.id,
                    type="similarity",
                    weight=_outright_weight(similarity),
                    note=", ".join(shared[:3]) or None,
                )
            )
        else:
            candidates.append((older, newer))

    for shared, a, b in keyword_pairs:
        strong = len(shared) >= 3
        if not strong and len(candidates) >= MAX_SIMILARITY_PAIRS:
            continue
        if not claim(a, b):
            continue
        older, newer = _oriented(a, b)
        if strong:
            edges.append(
                GraphEdge(
                    source=older.id,
                    target=newer.id,
                    type="topic",
                    weight=min(1.0, len(shared) / 4),
                    note=", ".join(sorted(shared)[:3]),
                )
            )
        else:
            candidates.append((older, newer))
    return edges, candidates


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
    """Keyword fallback, used when too few nodes have embeddings.

    Strong keyword overlap becomes a topic edge; weak overlap becomes an LLM
    candidate.
    """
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
    """LLM-judge (older, newer) pairs. Callers pass them best first: only the
    first MAX_SIMILARITY_PAIRS are judged."""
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

    coverage = embedding_coverage(nodes, state.embeddings)
    if coverage >= MIN_EMBEDDING_COVERAGE:
        soft, candidates = embedding_edges(nodes, state.embeddings, existing)
    else:
        soft, candidates = topic_edges(nodes, existing)
    edges.extend(soft)

    judged: list[GraphEdge] = []
    if candidates:
        await reporter.stage(
            "similarity_edges",
            f"Comparing {min(len(candidates), MAX_SIMILARITY_PAIRS)} related pairs…",
        )
        judged = await similarity_edges(candidates, get_settings_override(config))
        edges.extend(judged)
    logger.info(
        "soft edges (%s, embedding coverage %.0f%%): %s outright similarity, %s topic, "
        "%s/%s judged similar",
        "embeddings" if coverage >= MIN_EMBEDDING_COVERAGE else "keywords",
        coverage * 100,
        sum(e.type == "similarity" for e in soft),
        sum(e.type == "topic" for e in soft),
        len(judged),
        min(len(candidates), MAX_SIMILARITY_PAIRS),
    )

    edges.extend(temporal_edges(nodes, edges))
    edges = break_cycles(nodes, edges)

    await reporter.stage(
        "edges_built", f"Connected {len(edges)} relationships", count=len(edges)
    )
    return {"edges": edges}
