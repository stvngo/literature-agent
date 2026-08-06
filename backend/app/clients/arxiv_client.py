"""arXiv Atom API client.

We fetch bytes with httpx and parse with feedparser (the `arxiv` PyPI package is
synchronous and just wraps feedparser anyway). arXiv asks for one request per
three seconds, enforced by a module-level limiter.
"""

import asyncio
import logging
import re

import feedparser
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential_jitter

from app.clients.rate_limit import RateLimiter
from app.models.schemas import RawPaper

logger = logging.getLogger(__name__)

API_URL = "https://export.arxiv.org/api/query"
_limiter = RateLimiter(min_interval=3.0)
_VERSION_SUFFIX = re.compile(r"v\d+$")


def _entry_to_raw(entry) -> RawPaper | None:
    title = " ".join((entry.get("title") or "").split())
    if not title:
        return None

    raw_id = entry.get("id", "")
    arxiv_id = raw_id.rsplit("/abs/", 1)[-1] if "/abs/" in raw_id else raw_id
    arxiv_id = _VERSION_SUFFIX.sub("", arxiv_id)

    pdf_url = next(
        (
            link.get("href")
            for link in entry.get("links", [])
            if link.get("type") == "application/pdf"
        ),
        None,
    )
    published = entry.get("published", "")
    date = published[:10] if published else None
    year = int(date[:4]) if date and date[:4].isdigit() else None

    return RawPaper(
        source="arxiv",
        arxiv_id=arxiv_id,
        doi=entry.get("arxiv_doi"),
        title=title,
        abstract=" ".join((entry.get("summary") or "").split()) or None,
        authors=[a.get("name", "") for a in entry.get("authors", []) if a.get("name")],
        year=year,
        date=date,
        venue=entry.get("arxiv_journal_ref") or "arXiv",
        url=raw_id or None,
        pdf_url=pdf_url,
    )


@retry(wait=wait_exponential_jitter(initial=2, max=20), stop=stop_after_attempt(3), reraise=True)
async def _fetch(query: str, max_results: int) -> bytes:
    await _limiter.acquire()
    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        response = await client.get(
            API_URL,
            params={
                "search_query": f"all:{query}",
                "max_results": max_results,
                "sortBy": "relevance",
            },
        )
        response.raise_for_status()
        return response.content


async def search(query: str, max_results: int = 15) -> list[RawPaper]:
    try:
        content = await _fetch(query, max_results)
    except Exception as exc:
        logger.warning("arXiv search failed for %r: %s", query, exc)
        return []
    parsed = feedparser.parse(content)
    return [p for p in (_entry_to_raw(e) for e in parsed.entries) if p]


async def search_many(queries: list[str], max_results: int = 15) -> list[RawPaper]:
    batches = await asyncio.gather(*(search(q, max_results) for q in queries))
    return [paper for batch in batches for paper in batch]
