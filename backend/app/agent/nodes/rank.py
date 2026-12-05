"""Score candidate papers and cut to the graph size cap.

Relevance is judged by the worker model, 15 papers per call — this is what
keeps enrichment and edge building affordable, since everything downstream only
sees survivors. The final order combines that judgement with two structural
signals resolve_metadata and snowball_citations made available: how cited a
paper is overall, and how many of the other candidates cite it.

Calibration across batches: candidates are dealt round-robin into batches
after sorting by those structural signals, so every batch sees a similar mix
of well-known and obscure papers (contiguous slices put one query's or one
source's results together), and the prompt scores against fixed anchors
rather than relative to the batch.

For a broad survey the cut then applies MMR over SPECTER2 embeddings, so the
cap is not spent on twenty near-duplicates of the same sub-direction.
"""

import asyncio
import logging
import math
from operator import mul

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from app.agent.existing import kept_existing_nodes
from app.agent.llm import worker_llm
from app.agent.progress import get_reporter, get_settings_override
from app.agent.state import AgentState
from app.config import get_settings
from app.models.schemas import RawPaper, normalize_title

logger = logging.getLogger(__name__)

BATCH_SIZE = 15

# Final order = weighted sum of three signals, each in [0, 1]. Relevance
# dominates so that an off-topic classic cannot ride its citation count into
# the graph; the structural signals mostly reorder papers the model judged
# about equally relevant. Co-citation is weighted like global citations
# because it is the more specific of the two: it says *this* literature builds
# on the paper, not just that someone does.
W_RELEVANCE = 0.70
W_CITATIONS = 0.15
W_COCITATION = 0.15

# MMR trade-off for broad surveys: 1.0 = pure score order, 0.0 = pure novelty.
MMR_LAMBDA = 0.75
# Below this share of candidates with embeddings, MMR would mostly be comparing
# missing vectors, so plain order is used instead.
MMR_MIN_COVERAGE = 0.5

SYSTEM = """You score how relevant each paper is to a research topic.

Use this fixed scale. Pick the nearest anchor; use values between anchors only
when a paper clearly falls between two descriptions.

1.0  Directly about the topic: the topic is the paper's main contribution.
0.8  Central to the topic: a foundational method it builds on, a survey of it,
     or a major result within it.
0.6  Substantially relevant: a significant sub-direction, close variant,
     or important application of the topic.
0.4  Related area: shares methods or problem setting, but the topic is not its focus.
0.2  Tangential: mentions the topic or shares a buzzword only.
0.0  Unrelated.

Scores from different batches are compared directly, so judge each paper
against the scale, never relative to the other papers shown with it.

For each paper return:
- index: the number shown before the paper
- relevance: a number from 0.0 to 1.0 on the scale above
- reason: one short clause explaining the paper's relationship to the topic"""


class PaperScore(BaseModel):
    index: int
    relevance: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class ScoreBatch(BaseModel):
    scores: list[PaperScore]


def _render(papers: list[tuple[int, RawPaper]]) -> str:
    lines = []
    for idx, paper in papers:
        abstract = (paper.abstract or "")[:600]
        cites = f" | citations: {paper.citation_count}" if paper.citation_count is not None else ""
        lines.append(
            f"[{idx}] {paper.title}\n"
            f"    year: {paper.year or 'unknown'} | venue: {paper.venue or 'unknown'}{cites}\n"
            f"    abstract: {abstract or '(no abstract available)'}"
        )
    return "\n\n".join(lines)


def citation_signal(papers: list[RawPaper]) -> list[float]:
    """log(1 + citations), scaled so the most-cited candidate is 1.0."""
    logs = [math.log1p(max(0, p.citation_count or 0)) for p in papers]
    top = max(logs, default=0.0)
    return [v / top if top > 0 else 0.0 for v in logs]


def cocitation_signal(papers: list[RawPaper], cocitations: dict[str, int]) -> list[float]:
    counts = [cocitations.get(p.node_id, 0) for p in papers]
    top = max(counts, default=0)
    return [c / top if top > 0 else 0.0 for c in counts]


def combined_score(relevance: float, citations: float, cocitation: float) -> float:
    return W_RELEVANCE * relevance + W_CITATIONS * citations + W_COCITATION * cocitation


def stratified_batches(
    indexed: list[tuple[int, RawPaper]], priors: list[float], size: int = BATCH_SIZE
) -> list[list[tuple[int, RawPaper]]]:
    """Deal candidates round-robin, strongest prior first, into ceil(n/size) batches."""
    if not indexed:
        return []
    count = math.ceil(len(indexed) / size)
    order = sorted(range(len(indexed)), key=lambda i: priors[i], reverse=True)
    batches: list[list[tuple[int, RawPaper]]] = [[] for _ in range(count)]
    for position, i in enumerate(order):
        batches[position % count].append(indexed[i])
    return [b for b in batches if b]


def _unit(vector: list[float]) -> list[float] | None:
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm > 0 else None


def mmr_select(
    ranked: list[tuple[str, float]],
    embeddings: dict[str, list[float]],
    k: int,
    lam: float = MMR_LAMBDA,
) -> list[str]:
    """Maximal marginal relevance over (id, score) pairs, best score first.

    A candidate without an embedding has no measured similarity to anything,
    so it competes on score alone. Falls back to plain score order when too
    few candidates have embeddings for diversity to mean much.
    """
    if k <= 0:
        return []
    ids = [i for i, _ in ranked]
    with_vectors = {i: _unit(embeddings[i]) for i in ids if embeddings.get(i)}
    with_vectors = {i: v for i, v in with_vectors.items() if v}
    if len(with_vectors) < MMR_MIN_COVERAGE * len(ids):
        return ids[:k]

    score = dict(ranked)
    max_sim = {i: 0.0 for i in ids}
    remaining = list(ids)
    chosen: list[str] = []
    while remaining and len(chosen) < k:
        best = max(remaining, key=lambda i: lam * score[i] - (1 - lam) * max_sim[i])
        chosen.append(best)
        remaining.remove(best)
        vector = with_vectors.get(best)
        if vector is None:
            continue
        for other in remaining:
            other_vector = with_vectors.get(other)
            if other_vector is not None:
                sim = sum(map(mul, vector, other_vector))
                if sim > max_sim[other]:
                    max_sim[other] = sim
    return chosen


def new_paper_budget(state: AgentState, cap: int, max_total: int) -> int:
    """How many new papers this run may add.

    A fresh build gets the mode's cap. An expand or partial update gets the
    smaller of that and the room left under max_nodes_total, so a graph that
    has been expanded several times stops growing instead of sprawling.
    """
    kept = kept_existing_nodes(state)
    if not kept:
        return cap
    return max(0, min(cap, max_total - len(kept)))


async def _score_batch(
    llm, topic: str, batch: list[tuple[int, RawPaper]]
) -> list[PaperScore]:
    try:
        result: ScoreBatch = await llm.ainvoke(
            [
                SystemMessage(SYSTEM),
                HumanMessage(f"Topic: {topic}\n\nPapers:\n\n{_render(batch)}"),
            ]
        )
        return result.scores
    except Exception as exc:
        logger.warning("scoring batch failed: %s", exc)
        # Neutral score keeps the pipeline alive rather than dropping papers.
        return [PaperScore(index=i, relevance=0.5, reason="") for i, _ in batch]


async def rank_filter(state: AgentState, config: RunnableConfig) -> dict:
    reporter = get_reporter(config)
    papers = state.raw_papers
    if not papers:
        return {"raw_papers": []}

    settings = get_settings()
    overrides = get_settings_override(config)
    cap = (
        overrides.get("max_nodes_deep", settings.max_nodes_deep)
        if state.mode == "deep_dive"
        else overrides.get("max_nodes_broad", settings.max_nodes_broad)
    )
    max_total = int(overrides.get("max_nodes_total", settings.max_nodes_total))
    budget = new_paper_budget(state, int(cap), max_total)

    await reporter.stage(
        "ranking", f"Scoring {len(papers)} papers for relevance…", total=len(papers)
    )

    citations = citation_signal(papers)
    cocitation = cocitation_signal(papers, state.cocitations)
    priors = [c + k for c, k in zip(citations, cocitation)]

    llm = worker_llm(overrides).with_structured_output(ScoreBatch)
    batches = stratified_batches(list(enumerate(papers)), priors)
    results = await asyncio.gather(
        *(_score_batch(llm, state.topic or "", b) for b in batches)
    )

    scores: dict[int, PaperScore] = {}
    for batch_scores in results:
        for score in batch_scores:
            if 0 <= score.index < len(papers):
                scores[score.index] = score

    relevance = [
        scores.get(i, PaperScore(index=i, relevance=0.5)) for i in range(len(papers))
    ]
    combined = [
        combined_score(relevance[i].relevance, citations[i], cocitation[i])
        for i in range(len(papers))
    ]

    # Papers the user attached are pinned: they must survive the cut regardless
    # of score. Match on normalised title as well as id, because dedup can merge
    # a seed with a search hit and change its id in the process.
    pinned_ids = set(state.pinned_ids)
    pinned_titles = {normalize_title(p.title) for p in state.seed_papers if p.title}

    def is_pinned(paper: RawPaper) -> bool:
        return paper.node_id in pinned_ids or normalize_title(paper.title) in pinned_titles

    pinned = [i for i, p in enumerate(papers) if is_pinned(p)]
    # The floor applies to the model's relevance alone: citations can reorder
    # relevant papers but never rescue an irrelevant one.
    eligible = [
        i
        for i, p in enumerate(papers)
        if relevance[i].relevance >= settings.relevance_floor and not is_pinned(p)
    ]
    eligible.sort(key=lambda i: combined[i], reverse=True)
    room = max(0, budget - len(pinned))

    if state.mode == "broad_survey" and room and len(eligible) > room:
        by_id = {papers[i].node_id: i for i in eligible}
        order = await asyncio.to_thread(
            mmr_select,
            [(papers[i].node_id, combined[i]) for i in eligible],
            state.embeddings,
            room,
        )
        chosen = [by_id[node_id] for node_id in order]
    else:
        chosen = eligible[:room]
    keep = pinned + chosen

    # Fall back to the best-scoring papers if the floor filtered everything out.
    if not keep and budget > 0:
        keep = sorted(range(len(papers)), key=lambda i: combined[i], reverse=True)
        keep = keep[: min(budget, 10)]

    label = f"Kept the {len(keep)} most relevant papers"
    if budget < cap:
        label += f" (graph limit {max_total})"
    await reporter.stage("ranked", label, count=len(keep))

    return {
        "raw_papers": [papers[i] for i in keep],
        "papers_considered": len(papers),
        "scores": {
            papers[i].node_id: {
                "score": 1.0 if i in pinned else relevance[i].relevance,
                "reason": "You attached this paper." if i in pinned else relevance[i].reason,
                "rank_score": round(combined[i], 4),
            }
            for i in keep
        },
    }
