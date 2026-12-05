"""Enrich surviving papers into graph nodes.

Worker-model calls produce a one-sentence summary, keywords and a
characterization for each paper that survived the ranking cut. There is no
network lookup here any more: S2 ids, citation counts and references were
resolved for the whole candidate pool by resolve_metadata.

On expand / partial_update the previous graph's papers are merged back in,
matched on any identity (S2 id, arXiv id, DOI, normalised title) and always
keeping the existing node's id — reports are keyed on that id.
"""

import asyncio
import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from app.agent.existing import kept_existing_nodes
from app.agent.llm import worker_llm
from app.agent.progress import get_reporter, get_settings_override
from app.agent.state import AgentState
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


def _fallback_keywords(title: str) -> list[str]:
    stop = {
        "the", "a", "an", "of", "for", "and", "with", "in", "on", "to", "via",
        "using", "towards", "toward", "is", "are", "from", "by", "at",
    }
    words = [w.strip(":,.()").lower() for w in title.split()]
    return [w for w in words if len(w) > 3 and w not in stop][:5]


def _to_node(paper: RawPaper, enrichment: Enrichment | None, score: dict) -> PaperNode:
    authors = paper.authors[:6]
    if len(paper.authors) > 6:
        authors = authors + ["et al."]
    return PaperNode(
        id=paper.node_id,
        s2_id=paper.s2_id,
        arxiv_id=paper.arxiv_id,
        doi=paper.doi,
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


async def enrich_papers(state: AgentState, config: RunnableConfig) -> dict:
    reporter = get_reporter(config)
    papers = state.raw_papers

    nodes: list[PaperNode] = []
    if papers:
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
        enrichments = await asyncio.gather(
            *(_enrich_one(llm, state.topic or "", p, semaphore) for p in papers)
        )
        nodes = [
            _to_node(paper, enrichment, state.scores.get(paper.node_id, {}))
            for paper, enrichment in zip(papers, enrichments)
        ]

    merged, renamed = _merge_with_existing(state, nodes)
    embeddings, references = _prune_vectors(state, merged, renamed)

    if papers:
        await reporter.stage(
            "enriched",
            f"Summarized {len(nodes)} papers",
            done=len(nodes),
            total=len(nodes),
        )
    return {
        "papers": merged,
        "raw_papers": papers,
        "embeddings": embeddings,
        "references": references,
    }


def _prune_vectors(
    state: AgentState, nodes: list[PaperNode], renamed: dict[str, str]
) -> tuple[dict[str, list[float]], dict[str, list[str]]]:
    """Cut embeddings and references down to the final node set.

    Candidates that lost the ranking cut are dropped, and a new paper merged
    into an existing node hands its embedding over to the existing node's id.
    """
    embeddings: dict[str, list[float]] = {}
    for old_id, new_id in renamed.items():
        if old_id in state.embeddings and new_id not in state.embeddings:
            embeddings[new_id] = state.embeddings[old_id]
    for node in nodes:
        if node.id in state.embeddings:
            embeddings.setdefault(node.id, state.embeddings[node.id])
    s2_ids = {n.s2_id for n in nodes if n.s2_id}
    references = {k: v for k, v in state.references.items() if k in s2_ids}
    return embeddings, references


def _merge_with_existing(
    state: AgentState, new_nodes: list[PaperNode]
) -> tuple[list[PaperNode], dict[str, str]]:
    """Carry forward the previous graph's papers when expanding or refocusing.

    A new node is the same paper as an existing one if they share any identity
    key — S2 id, arXiv id, DOI or normalised title — not just the node id,
    which differs whenever the two runs resolved the paper differently. On a
    match the freshly scored data wins but the existing node's **id is kept**,
    so reports keyed on that id survive re-versioning.

    Returns the merged nodes and a map of new id -> existing id for every new
    node that was folded into an existing one.

    Edges are rebuilt over the merged set downstream, so old and new papers end
    up connected rather than sitting in two disjoint clusters.
    """
    kept = kept_existing_nodes(state)
    if not kept:
        return new_nodes, {}

    merged: list[PaperNode] = []
    slot_by_key: dict[str, int] = {}
    for node in kept:
        s2_id = state.existing_s2_ids.get(node.id)
        if s2_id and not node.s2_id:
            # Learned this run (e.g. a node saved under its arXiv id); lets
            # citation edges reach it.
            node = node.model_copy(update={"s2_id": s2_id})
        merged.append(node)
        for key in node.identity_keys():
            slot_by_key.setdefault(key, len(merged) - 1)

    renamed: dict[str, str] = {}
    for node in new_nodes:
        slot = next((slot_by_key[k] for k in node.identity_keys() if k in slot_by_key), None)
        if slot is None:
            merged.append(node)
            for key in node.identity_keys():
                slot_by_key.setdefault(key, len(merged) - 1)
            continue
        existing = merged[slot]
        updated = node.model_copy(
            update={
                "id": existing.id,
                "s2_id": node.s2_id or existing.s2_id,
                "arxiv_id": node.arxiv_id or existing.arxiv_id,
                "doi": node.doi or existing.doi,
            }
        )
        merged[slot] = updated
        if node.id != existing.id:
            renamed[node.id] = existing.id
        for key in updated.identity_keys():
            slot_by_key.setdefault(key, slot)
    return merged, renamed
