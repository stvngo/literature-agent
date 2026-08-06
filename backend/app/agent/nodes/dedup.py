"""Merge duplicate hits across sources.

Identity preference: DOI > arXiv id > S2 id > normalized title. A paper found on
both arXiv and Semantic Scholar must collapse to one node, keeping the richest
metadata from each (abstract from arXiv, citation count from S2).
"""

from langchain_core.runnables import RunnableConfig

from app.agent.progress import get_reporter
from app.agent.state import AgentState
from app.models.schemas import RawPaper, normalize_title


def _keys(paper: RawPaper) -> list[str]:
    keys = []
    if paper.doi:
        keys.append(f"doi:{paper.doi.lower()}")
    if paper.arxiv_id:
        keys.append(f"arxiv:{paper.arxiv_id.lower()}")
    if paper.s2_id:
        keys.append(f"s2:{paper.s2_id}")
    title = normalize_title(paper.title)
    if title:
        keys.append(f"title:{title}")
    return keys


def _merge(base: RawPaper, other: RawPaper) -> RawPaper:
    """Fill gaps in `base` from `other` without overwriting existing values."""
    for field in (
        "s2_id",
        "arxiv_id",
        "doi",
        "abstract",
        "year",
        "date",
        "venue",
        "url",
        "pdf_url",
        "citation_count",
    ):
        if getattr(base, field) in (None, "", []) and getattr(other, field) not in (
            None,
            "",
            [],
        ):
            setattr(base, field, getattr(other, field))
    if len(other.authors) > len(base.authors):
        base.authors = other.authors
    if len(other.title) > len(base.title):
        base.title = other.title
    return base


def dedup_papers(papers: list[RawPaper]) -> list[RawPaper]:
    merged: list[RawPaper] = []
    index: dict[str, int] = {}

    for paper in papers:
        if not paper.title.strip():
            continue
        keys = _keys(paper)
        hit = next((index[k] for k in keys if k in index), None)
        if hit is None:
            merged.append(paper)
            position = len(merged) - 1
        else:
            merged[hit] = _merge(merged[hit], paper)
            position = hit
        # Re-index under every key the (possibly enriched) paper now carries.
        for key in _keys(merged[position]):
            index[key] = position
    return merged


async def dedup_merge(state: AgentState, config: RunnableConfig) -> dict:
    reporter = get_reporter(config)
    await reporter.stage("deduplicating", "Merging duplicates across sources…")
    unique = dedup_papers(state.raw_papers)
    await reporter.stage(
        "deduplicated",
        f"{len(unique)} unique papers after merging",
        count=len(unique),
    )
    return {"raw_papers": unique, "papers_considered": len(unique)}
