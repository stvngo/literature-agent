"""Citation snowballing: add the papers the candidates themselves keep citing.

Keyword search finds papers that *talk about* a topic; it routinely misses the
older work the field is built on, whose wording predates the current
vocabulary. Those papers show up instead in the candidates' reference lists.
A paper cited by many candidates is, almost by definition, foundational to
this candidate set — so the top K of them (cited by at least
max(snowball_min_citing, snowball_min_fraction x resolved candidates)
candidates) are fetched through the cache/batch path and added as candidates
with source "citation". They still have to survive ranking.

Also records, for every candidate, how many other candidates cite it
(`cocitations`), which rank_filter uses as a signal of its own.
"""

import logging
import math
from collections import Counter

from langchain_core.runnables import RunnableConfig

from app.agent.existing import existing_identity_keys
from app.agent.nodes.dedup import dedup_papers
from app.agent.progress import get_reporter, get_settings_override
from app.agent.state import AgentState
from app.config import get_settings
from app.models.schemas import RawPaper
from app.services import paper_resolver

logger = logging.getLogger(__name__)


def citation_threshold(citing_candidates: int, min_citing: int, min_fraction: float) -> int:
    return max(min_citing, math.ceil(min_fraction * citing_candidates))


def snowball_picks(
    papers: list[RawPaper],
    exclude_s2: set[str],
    *,
    top_k: int,
    min_citing: int,
    min_fraction: float,
) -> tuple[list[tuple[str, int]], int]:
    """The (S2 id, citing count) pairs to add, most-cited first, and the threshold used."""
    citing = [p for p in papers if p.reference_ids]
    threshold = citation_threshold(len(citing), min_citing, min_fraction)
    counts = Counter(ref for p in citing for ref in set(p.reference_ids))
    picks = [
        (ref, count)
        for ref, count in counts.most_common()
        if count >= threshold and ref not in exclude_s2
    ]
    return picks[: max(0, top_k)], threshold


def cocitation_counts(papers: list[RawPaper]) -> dict[str, int]:
    """node_id -> number of *other* candidates whose reference lists include it."""
    counts = Counter(
        ref for p in papers for ref in set(p.reference_ids) if ref != p.s2_id
    )
    return {p.node_id: counts.get(p.s2_id, 0) for p in papers if p.s2_id}


async def snowball_citations(state: AgentState, config: RunnableConfig) -> dict:
    reporter = get_reporter(config)
    papers = list(state.raw_papers)
    if not papers:
        return {"cocitations": {}}

    settings = get_settings()
    overrides = get_settings_override(config)
    top_k = int(overrides.get("snowball_top_k", settings.snowball_top_k))

    in_graph = existing_identity_keys(state)
    exclude = {p.s2_id for p in papers if p.s2_id}
    exclude |= {k[3:] for k in in_graph if k.startswith("s2:")}
    picks, threshold = snowball_picks(
        papers,
        exclude,
        top_k=top_k,
        min_citing=settings.snowball_min_citing,
        min_fraction=settings.snowball_min_fraction,
    )

    embeddings = dict(state.embeddings)
    references = dict(state.references)
    added: list[RawPaper] = []
    if picks:
        await reporter.stage(
            "snowballing",
            f"Following citations: {len(picks)} papers cited by {threshold}+ candidates…",
            count=len(picks),
        )
        probes = [RawPaper(source="citation", s2_id=s2_id) for s2_id, _ in picks]
        try:
            records = await paper_resolver.resolve(probes, match_titles=False)
        except Exception as exc:
            logger.warning("snowball lookup failed: %s", exc)
            records = [None] * len(probes)
        for probe, record in zip(probes, records):
            if not record or not record.paper.title:
                continue
            paper_resolver.apply_record(probe, record)
            probe.title = record.paper.title
            probe.source = "citation"
            if in_graph & set(probe.identity_keys()):
                continue
            added.append(probe)
            if record.embedding:
                embeddings[probe.node_id] = record.embedding
            references[record.s2_id] = record.references

    # A snowballed paper can still match an unresolved candidate (e.g. by arXiv
    # id), so merge — candidates first, so their source and abstract win.
    combined = dedup_papers(papers + added)
    cocitations = cocitation_counts(combined)

    if picks:
        await reporter.stage(
            "snowballed",
            f"Added {len(added)} papers the candidates cite most",
            count=len(added),
        )
    return {
        "raw_papers": combined,
        "embeddings": embeddings,
        "references": references,
        "cocitations": cocitations,
        "papers_considered": len(combined),
    }
