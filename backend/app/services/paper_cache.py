"""Mongo cache of Semantic Scholar records (`paper_cache` collection).

One document per paper, keyed by S2 paperId, holding the metadata, the
reference list and the SPECTER2 embedding together — exactly what one
`/paper/batch` lookup returns — plus `fetched_at`. Search sources hand us
arXiv ids, DOIs or bare titles rather than paperIds, so those are stored
(lowercased / normalised) and indexed for lookup too.

Entries older than `paper_cache_max_age_days` are treated as misses and
refetched, because citation counts drift. Every function degrades to "cache
miss" if Mongo is unavailable: the cache saves time, it is never required.
"""

import logging
from datetime import datetime, timedelta, timezone

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.clients.semantic_scholar import PaperRecord
from app.config import get_settings
from app.models.schemas import RawPaper, normalize_title

logger = logging.getLogger(__name__)

COLLECTION = "paper_cache"


def _cutoff(max_age: timedelta | None) -> datetime:
    if max_age is None:
        max_age = timedelta(days=get_settings().paper_cache_max_age_days)
    return datetime.now(timezone.utc) - max_age


def _to_doc(record: PaperRecord, now: datetime) -> dict:
    paper = record.paper
    doc: dict = {
        "_id": record.s2_id,
        "metadata": paper.model_dump(exclude={"reference_ids", "source"}),
        "references": record.references,
        "embedding": record.embedding,
        "title_norm": normalize_title(paper.title),
        "fetched_at": now,
    }
    # Omitted rather than null, so the sparse indexes skip them.
    if paper.arxiv_id:
        doc["arxiv_id"] = paper.arxiv_id.lower()
    if paper.doi:
        doc["doi"] = paper.doi.lower()
    return doc


def _from_doc(doc: dict) -> PaperRecord:
    paper = RawPaper(**doc.get("metadata") or {})
    paper.s2_id = doc["_id"]
    paper.reference_ids = list(doc.get("references") or [])
    return PaperRecord(
        paper=paper,
        references=list(doc.get("references") or []),
        embedding=doc.get("embedding"),
    )


async def store(db: AsyncIOMotorDatabase, records: list[PaperRecord]) -> None:
    from pymongo import ReplaceOne

    now = datetime.now(timezone.utc)
    ops = [
        ReplaceOne({"_id": r.s2_id}, _to_doc(r, now), upsert=True)
        for r in records
        if r and r.s2_id
    ]
    if not ops:
        return
    try:
        await db[COLLECTION].bulk_write(ops, ordered=False)
    except Exception as exc:
        logger.warning("paper cache write failed: %s", exc)


async def lookup(
    db: AsyncIOMotorDatabase,
    papers: list[RawPaper],
    max_age: timedelta | None = None,
) -> list[PaperRecord | None]:
    """Fresh cached records for `papers`, aligned with the input (None = miss).

    A paper is found by S2 id, arXiv id or DOI; a paper with none of those is
    found by normalised title, which is what saves a web-search title a
    `/paper/search/match` call on a repeat build.
    """
    s2_ids, arxiv_ids, dois, titles = set(), set(), set(), set()
    for paper in papers:
        if paper.s2_id:
            s2_ids.add(paper.s2_id)
        if paper.arxiv_id:
            arxiv_ids.add(paper.arxiv_id.lower())
        if paper.doi:
            dois.add(paper.doi.lower())
        if not (paper.s2_id or paper.arxiv_id or paper.doi) and paper.title:
            titles.add(normalize_title(paper.title))

    clauses = []
    if s2_ids:
        clauses.append({"_id": {"$in": sorted(s2_ids)}})
    if arxiv_ids:
        clauses.append({"arxiv_id": {"$in": sorted(arxiv_ids)}})
    if dois:
        clauses.append({"doi": {"$in": sorted(dois)}})
    if titles:
        clauses.append({"title_norm": {"$in": sorted(titles)}})
    if not clauses:
        return [None] * len(papers)

    try:
        cursor = db[COLLECTION].find(
            {"$or": clauses, "fetched_at": {"$gte": _cutoff(max_age)}}
        )
        docs = await cursor.to_list(length=None)
    except Exception as exc:
        logger.warning("paper cache read failed: %s", exc)
        return [None] * len(papers)

    by_key: dict[str, PaperRecord] = {}
    for doc in docs:
        record = _from_doc(doc)
        by_key[f"s2:{doc['_id']}"] = record
        if doc.get("arxiv_id"):
            by_key[f"arxiv:{doc['arxiv_id']}"] = record
        if doc.get("doi"):
            by_key[f"doi:{doc['doi']}"] = record
        if doc.get("title_norm"):
            by_key.setdefault(f"title:{doc['title_norm']}", record)

    results: list[PaperRecord | None] = []
    for paper in papers:
        keys = []
        if paper.s2_id:
            keys.append(f"s2:{paper.s2_id}")
        if paper.arxiv_id:
            keys.append(f"arxiv:{paper.arxiv_id.lower()}")
        if paper.doi:
            keys.append(f"doi:{paper.doi.lower()}")
        if not keys and paper.title:
            keys.append(f"title:{normalize_title(paper.title)}")
        results.append(next((by_key[k] for k in keys if k in by_key), None))
    return results


async def references_for(
    db: AsyncIOMotorDatabase, s2_ids: list[str], max_age: timedelta = timedelta(days=3650)
) -> dict[str, list[str]]:
    """Cached reference lists by S2 id. No network: a miss is simply absent.

    Any age will do — a paper's reference list does not drift the way its
    citation count does.
    """
    if not s2_ids:
        return {}
    records = await lookup(db, [RawPaper(s2_id=i) for i in s2_ids], max_age)
    return {r.s2_id: r.references for r in records if r}
