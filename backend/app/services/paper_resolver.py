"""Resolve papers to Semantic Scholar records: cache, then batch, then title match.

This is the single path by which the pipeline learns a paper's S2 id, citation
count, reference list and SPECTER2 embedding — for search candidates, for
snowballed citations, and for the papers already in a graph being expanded.

  1. `paper_cache` by S2 id / arXiv id / DOI (or normalised title for a paper
     with no identifier).
  2. Every miss that has an identifier goes into one `/paper/batch` lookup.
  3. Misses with no identifier (web-search titles) go through
     `match_title`, concurrently with step 2 — the shared limiter interleaves
     them — and their verified hits are fetched in a second, small batch.
     An arXiv paper S2 does not know by arXiv id but which carries a DOI is
     retried by DOI in that same second batch.
  4. New records are written back to the cache.
"""

import asyncio
import logging

from app.clients import semantic_scholar as s2
from app.clients.semantic_scholar import PaperRecord
from app.db import get_db
from app.models.schemas import RawPaper
from app.services import paper_cache

logger = logging.getLogger(__name__)


def _probe(ident: str) -> RawPaper:
    """A stand-in paper for a cache lookup by batch id."""
    if ident.startswith("DOI:"):
        return RawPaper(doi=ident[4:])
    return RawPaper(s2_id=ident)


async def resolve(
    papers: list[RawPaper], *, match_titles: bool = True
) -> list[PaperRecord | None]:
    """S2 records for `papers`, aligned with the input (None = unresolved)."""
    if not papers:
        return []
    db = get_db()
    results = await paper_cache.lookup(db, papers)

    misses = [i for i, record in enumerate(results) if record is None]
    with_id = [i for i in misses if s2.batch_id(papers[i])]
    title_only = (
        [i for i in misses if not s2.batch_id(papers[i]) and papers[i].title.strip()]
        if match_titles
        else []
    )

    batched, matched = await asyncio.gather(
        s2.fetch_batch([s2.batch_id(papers[i]) or "" for i in with_id]),
        asyncio.gather(
            *(s2.match_title(papers[i].title) for i in title_only), return_exceptions=True
        ),
    )

    fresh: list[PaperRecord] = []
    second: list[tuple[int, str]] = []
    fallback: dict[int, RawPaper] = {}
    for i, record in zip(with_id, batched):
        if record:
            results[i] = record
            fresh.append(record)
        elif papers[i].arxiv_id and papers[i].doi and not papers[i].s2_id:
            second.append((i, f"DOI:{papers[i].doi}"))
    for i, hit in zip(title_only, matched):
        if isinstance(hit, RawPaper) and hit.s2_id:
            second.append((i, hit.s2_id))
            fallback[i] = hit

    if second:
        # A verified title match may already be cached under its S2 id.
        cached = await paper_cache.lookup(db, [_probe(ident) for _, ident in second])
        to_fetch = [(i, ident) for (i, ident), hit in zip(second, cached) if hit is None]
        for (i, _), hit in zip(second, cached):
            if hit is not None:
                results[i] = hit
        records = await s2.fetch_batch([ident for _, ident in to_fetch])
        for (i, _), record in zip(to_fetch, records):
            if record:
                results[i] = record
                fresh.append(record)
            elif i in fallback:
                # The batch call failed but the match itself is good metadata.
                results[i] = PaperRecord(paper=fallback[i])

    await paper_cache.store(db, fresh)
    return results


def apply_record(paper: RawPaper, record: PaperRecord) -> RawPaper:
    """Merge S2's record into a candidate in place.

    The candidate's own abstract and title win (arXiv's are complete), except
    for a title-only hit, whose title is whatever a web page called it. S2's
    citation count always wins: it is the one source of that number, so every
    candidate's count is comparable at ranking time.
    """
    found = record.paper
    title_only = not (paper.s2_id or paper.arxiv_id or paper.doi)
    paper.s2_id = found.s2_id or paper.s2_id
    if title_only and found.title:
        paper.title = found.title
    for field in ("arxiv_id", "doi", "abstract", "year", "date", "url", "pdf_url"):
        if getattr(paper, field) in (None, "") and getattr(found, field) not in (None, ""):
            setattr(paper, field, getattr(found, field))
    if (not paper.venue or paper.venue == "arXiv") and found.venue:
        paper.venue = found.venue
    if found.citation_count is not None:
        paper.citation_count = found.citation_count
    if len(found.authors) > len(paper.authors):
        paper.authors = found.authors
    if record.references:
        paper.reference_ids = list(record.references)
    return paper
