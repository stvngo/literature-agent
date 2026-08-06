"""Enrich surviving papers into graph nodes.

Two independent I/O-bound jobs run concurrently:
  1. Worker-model calls producing a one-sentence summary, keywords and a
     characterization for each paper.
  2. Semantic Scholar title matching, which backfills citation counts and the
     S2 paper id that citation edges are built from (arXiv hits arrive without
     either).
"""

import asyncio
import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from app.agent.llm import worker_llm
from app.agent.progress import get_reporter, get_settings_override
from app.agent.state import AgentState
from app.clients import semantic_scholar as s2
from app.config import get_settings
from app.models.schemas import Characterization, PaperNode, RawPaper, Relevance

logger = logging.getLogger(__name__)

SYSTEM = """You summarize a research paper for a literature-review knowledge graph.

Return:
- summary: ONE sentence (max 30 words) describing what the paper does.
- keywords: 3-6 short technical keywords (lowercase, no duplicates).
- characterization: how this paper relates to the research topic. Pick exactly one:
  * foundational - introduced a core idea the field builds on
  * survey - reviews or systematizes an area
  * recent_advance - a new result advancing the state of the art
  * different_method - tackles the topic with a notably different approach
  * similar_idea - closely parallel to the main topic
  * application - applies existing methods to a domain or task
  * benchmark - a dataset, evaluation or measurement contribution"""


class Enrichment(BaseModel):
    summary: str = Field(description="One sentence, max 30 words")
    keywords: list[str] = Field(description="3-6 lowercase technical keywords")
    characterization: Characterization


async def _enrich_one(llm, topic: str, paper: RawPaper, semaphore: asyncio.Semaphore) -> Enrichment | None:
    async with semaphore:
        abstract = (paper.abstract or "")[:1500]
        prompt = (
            f"Research topic: {topic}\n\n"
            f"Paper title: {paper.title}\n"
            f"Year: {paper.year or 'unknown'}\n"
            f"Abstract: {abstract or '(no abstract available - infer from the title)'}"
        )
        try:
            return await llm.ainvoke([SystemMessage(SYSTEM), HumanMessage(prompt)])
        except Exception as exc:
            logger.warning("enrichment failed for %r: %s", paper.title[:60], exc)
            return None


async def _match_metadata(paper: RawPaper) -> tuple[str, RawPaper | None]:
    """Look up S2 metadata for a paper that arrived without an S2 id."""
    try:
        return paper.node_id, await s2.match_title(paper.title)
    except Exception:
        return paper.node_id, None


def _fallback_keywords(title: str) -> list[str]:
    stop = {
        "the", "a", "an", "of", "for", "and", "with", "in", "on", "to", "via",
        "using", "towards", "toward", "is", "are", "from", "by", "at",
    }
    words = [w.strip(":,.()").lower() for w in title.split()]
    return [w for w in words if len(w) > 3 and w not in stop][:5]


async def enrich_papers(state: AgentState, config: RunnableConfig) -> dict:
    reporter = get_reporter(config)
    papers = state.raw_papers
    if not papers:
        return {"papers": []}

    settings = get_settings()
    overrides = get_settings_override(config)
    await reporter.stage(
        "enriching",
        f"Summarizing {len(papers)} papers…",
        done=0,
        total=len(papers),
    )

    llm = worker_llm(overrides).with_structured_output(Enrichment)
    semaphore = asyncio.Semaphore(settings.enrich_concurrency)

    needs_metadata = [p for p in papers if not p.s2_id]
    enrich_task = asyncio.gather(
        *(_enrich_one(llm, state.topic or "", p, semaphore) for p in papers)
    )
    metadata_task = asyncio.gather(*(_match_metadata(p) for p in needs_metadata))
    enrichments, metadata = await asyncio.gather(enrich_task, metadata_task)

    matched = {node_id: found for node_id, found in metadata if found}

    nodes: list[PaperNode] = []
    for paper, enrichment in zip(papers, enrichments):
        score = state.scores.get(paper.node_id, {})
        found = matched.get(paper.node_id)
        if found:
            if not paper.s2_id:
                paper.s2_id = found.s2_id
            if paper.citation_count is None:
                paper.citation_count = found.citation_count
            if not paper.abstract:
                paper.abstract = found.abstract
            if not paper.venue or paper.venue == "arXiv":
                paper.venue = found.venue or paper.venue
            if not paper.doi:
                paper.doi = found.doi

        authors = paper.authors[:6]
        if len(paper.authors) > 6:
            authors = authors + ["et al."]

        nodes.append(
            PaperNode(
                id=paper.node_id,
                title=paper.title,
                abstract=paper.abstract,
                summary=(enrichment.summary if enrichment else paper.title),
                keywords=(
                    [k.lower() for k in enrichment.keywords][:6]
                    if enrichment
                    else _fallback_keywords(paper.title)
                ),
                authors=authors,
                year=paper.year,
                date=paper.date,
                venue=paper.venue,
                url=paper.url,
                pdf_url=paper.pdf_url,
                source=paper.source,
                citation_count=paper.citation_count,
                characterization=(
                    enrichment.characterization if enrichment else "recent_advance"
                ),
                relevance=Relevance(
                    score=float(score.get("score", 0.5)),
                    explanation=str(score.get("reason", "")),
                ),
            )
        )

    merged = _merge_with_existing(state, nodes)

    await reporter.stage(
        "enriched",
        f"Summarized {len(nodes)} papers",
        done=len(nodes),
        total=len(nodes),
    )
    return {"papers": merged, "raw_papers": papers}


def _merge_with_existing(state: AgentState, new_nodes: list[PaperNode]) -> list[PaperNode]:
    """Carry forward the previous graph's papers when expanding or refocusing.

    Edges are rebuilt over the merged set downstream, so old and new papers end
    up connected rather than sitting in two disjoint clusters.
    """
    if state.action not in ("expand", "partial_update") or not state.existing_nodes:
        return new_nodes

    kept = state.existing_nodes
    if state.action == "partial_update":
        # Refocusing drops previously-collected papers that were only weakly relevant.
        kept = [n for n in kept if n.relevance.score >= 0.4]

    by_id = {n.id: n for n in kept}
    for node in new_nodes:
        by_id[node.id] = node  # freshly-scored data wins on conflict
    return list(by_id.values())
