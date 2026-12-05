"""Resolve every candidate to Semantic Scholar metadata, before ranking.

Runs on the whole candidate pool (not just survivors) because the batch API
makes that cheap — one or two calls for ~150 papers, or none when the paper
cache is warm — and because ranking needs what it returns: comparable citation
counts, the reference lists that co-citation is counted from, and SPECTER2
embeddings for diversity. Only the LLM-heavy enrichment is still restricted to
survivors of the cut.

Also:
  - re-runs dedup, since an arXiv hit, an OpenAlex hit and a web title can
    turn out to be the same S2 paper;
  - drops candidates that are already in the graph being expanded, so the
    node budget is spent on new papers and nothing is re-enriched;
  - resolves the carried-forward nodes too, so their embeddings and
    references are available downstream;
  - re-derives `pinned_ids`, because resolution changes node ids.
"""

import logging

from langchain_core.runnables import RunnableConfig

from app.agent.existing import existing_identity_keys, kept_existing_nodes
from app.agent.nodes.dedup import dedup_papers
from app.agent.progress import get_reporter
from app.agent.state import AgentState
from app.clients.semantic_scholar import PaperRecord
from app.models.schemas import RawPaper, normalize_title
from app.services import paper_resolver

logger = logging.getLogger(__name__)


def _pinned_keys(state: AgentState, papers: list[RawPaper]) -> set[str]:
    """Identity keys of the papers the user attached (same rule as rank_filter)."""
    pinned_ids = set(state.pinned_ids)
    seed_titles = {normalize_title(p.title) for p in state.seed_papers if p.title}
    keys = {f"title:{t}" for t in seed_titles if t}
    for paper in papers:
        if paper.node_id in pinned_ids or normalize_title(paper.title) in seed_titles:
            keys.update(paper.identity_keys())
    return keys


async def resolve_metadata(state: AgentState, config: RunnableConfig) -> dict:
    reporter = get_reporter(config)
    papers = [p.model_copy() for p in state.raw_papers]
    existing = kept_existing_nodes(state)
    if not papers and not existing:
        return {}

    pinned_keys = _pinned_keys(state, papers)
    await reporter.stage(
        "resolving",
        f"Looking up citation data for {len(papers)} papers…",
        total=len(papers),
    )

    probes = [
        RawPaper(s2_id=n.s2_id, arxiv_id=n.arxiv_id, doi=n.doi, title=n.title)
        for n in existing
    ]
    try:
        records = await paper_resolver.resolve(papers + probes)
    except Exception as exc:  # resolution improves a build; it must not fail one
        logger.warning("metadata resolution failed: %s", exc)
        records = [None] * (len(papers) + len(probes))
    candidate_records = records[: len(papers)]
    existing_records = records[len(papers) :]

    by_s2: dict[str, PaperRecord] = {}
    kept: list[RawPaper] = []
    resolved = 0
    for paper, record in zip(papers, candidate_records):
        pinned = bool(set(paper.identity_keys()) & pinned_keys)
        if record:
            paper_resolver.apply_record(paper, record)
            by_s2[record.s2_id] = record
            resolved += 1
        elif paper.source == "web" and not pinned:
            # A web title S2 could not verify carries nothing but the title.
            continue
        if pinned:
            pinned_keys.update(paper.identity_keys())
        kept.append(paper)

    unique = dedup_papers(kept)

    embeddings: dict[str, list[float]] = {}
    references: dict[str, list[str]] = {}
    existing_s2_ids: dict[str, str] = {}
    for node, record in zip(existing, existing_records):
        if not record:
            continue
        if not node.s2_id:
            existing_s2_ids[node.id] = record.s2_id
        if record.embedding:
            embeddings[node.id] = record.embedding
        references[record.s2_id] = record.references

    in_graph = existing_identity_keys(state) | {f"s2:{i}" for i in existing_s2_ids.values()}
    fresh: list[RawPaper] = []
    for paper in unique:
        if in_graph & set(paper.identity_keys()):
            continue
        fresh.append(paper)
        record = by_s2.get(paper.s2_id or "")
        if record:
            if record.embedding:
                embeddings[paper.node_id] = record.embedding
            references[record.s2_id] = record.references
    already = len(unique) - len(fresh)

    label = f"Matched {resolved} of {len(papers)} papers to citation data"
    if already:
        label += f"; {already} already in the graph"
    await reporter.stage("resolved", label, count=resolved, total=len(papers))

    return {
        "raw_papers": fresh,
        "embeddings": embeddings,
        "references": references,
        "existing_s2_ids": existing_s2_ids,
        "pinned_ids": [p.node_id for p in fresh if set(p.identity_keys()) & pinned_keys],
    }
