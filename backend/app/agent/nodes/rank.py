"""Score candidate papers for relevance and cut to the graph size cap.

Batched 15 papers per worker-model call — this is what keeps enrichment and edge
building affordable, since everything downstream only sees survivors.
"""

import asyncio
import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from app.agent.llm import worker_llm
from app.agent.progress import get_reporter, get_settings_override
from app.agent.state import AgentState
from app.config import get_settings
from app.models.schemas import RawPaper, normalize_title

logger = logging.getLogger(__name__)

BATCH_SIZE = 15

SYSTEM = """You score how relevant each paper is to a research topic.

For each paper return:
- index: the number shown before the paper
- relevance: 0.0 to 1.0 (1.0 = directly about the topic; 0.5 = related area; 0.0 = unrelated)
- reason: one short clause explaining the paper's relationship to the topic

Be discriminating: papers that merely share a buzzword should score below 0.4."""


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
        lines.append(
            f"[{idx}] {paper.title}\n"
            f"    year: {paper.year or 'unknown'} | venue: {paper.venue or 'unknown'}\n"
            f"    abstract: {abstract or '(no abstract available)'}"
        )
    return "\n\n".join(lines)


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

    await reporter.stage(
        "ranking", f"Scoring {len(papers)} papers for relevance…", total=len(papers)
    )

    llm = worker_llm(overrides).with_structured_output(ScoreBatch)
    indexed = list(enumerate(papers))
    batches = [
        indexed[i : i + BATCH_SIZE] for i in range(0, len(indexed), BATCH_SIZE)
    ]
    results = await asyncio.gather(*(_score_batch(llm, state.topic or "", b) for b in batches))

    scores: dict[int, PaperScore] = {}
    for batch_scores in results:
        for score in batch_scores:
            if 0 <= score.index < len(papers):
                scores[score.index] = score

    scored = [
        (papers[i], scores.get(i, PaperScore(index=i, relevance=0.5)))
        for i in range(len(papers))
    ]
    # Papers the user attached are pinned: they must survive the cut regardless
    # of score. Match on normalised title as well as id, because dedup can merge
    # a seed with a search hit and change its id in the process.
    pinned_ids = set(state.pinned_ids)
    pinned_titles = {normalize_title(p.title) for p in state.seed_papers if p.title}

    def is_pinned(paper: RawPaper) -> bool:
        return paper.node_id in pinned_ids or normalize_title(paper.title) in pinned_titles

    pinned = [
        (paper, PaperScore(index=-1, relevance=1.0, reason="You attached this paper."))
        for paper, _ in scored
        if is_pinned(paper)
    ]
    keep = [
        (paper, score)
        for paper, score in scored
        if score.relevance >= settings.relevance_floor and not is_pinned(paper)
    ]
    keep.sort(key=lambda pair: pair[1].relevance, reverse=True)
    keep = pinned + keep[: max(0, cap - len(pinned))]

    # Fall back to the best-scoring papers if the floor filtered everything out.
    if not keep and scored:
        scored.sort(key=lambda pair: pair[1].relevance, reverse=True)
        keep = scored[: min(cap, 10)]

    await reporter.stage(
        "ranked", f"Kept the {len(keep)} most relevant papers", count=len(keep)
    )

    return {
        "raw_papers": [paper for paper, _ in keep],
        "papers_considered": len(papers),
        "scores": {
            paper.node_id: {"score": score.relevance, "reason": score.reason}
            for paper, score in keep
        },
    }
