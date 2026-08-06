"""Semantic Scholar Graph API client.

Rate limits are the main operational risk: the unauthenticated pool is shared
and allows ~1 request/second. Every call goes through a global token bucket and
retries with exponential backoff on 429/5xx. Reference edges come from a single
`/paper/batch` call rather than per-paper detail requests.
"""

import asyncio
import logging

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.clients.rate_limit import RateLimiter
from app.config import get_settings
from app.models.schemas import RawPaper

logger = logging.getLogger(__name__)

BASE_URL = "https://api.semanticscholar.org/graph/v1"
SEARCH_FIELDS = (
    "paperId,title,abstract,year,publicationDate,venue,authors,"
    "externalIds,citationCount,url,openAccessPdf"
)
BATCH_LIMIT = 400

_limiter = RateLimiter(min_interval=1.1)


class RetryableStatus(Exception):
    pass


def _headers() -> dict[str, str]:
    key = get_settings().s2_api_key
    if key:
        _limiter.relax(0.15)
        return {"x-api-key": key}
    return {}


def _to_raw_paper(item: dict) -> RawPaper | None:
    title = (item.get("title") or "").strip()
    if not title:
        return None
    external = item.get("externalIds") or {}
    open_pdf = item.get("openAccessPdf") or {}
    authors = [a.get("name", "") for a in (item.get("authors") or []) if a.get("name")]
    return RawPaper(
        source="semantic_scholar",
        s2_id=item.get("paperId"),
        arxiv_id=external.get("ArXiv"),
        doi=external.get("DOI"),
        title=title,
        abstract=item.get("abstract"),
        authors=authors,
        year=item.get("year"),
        date=item.get("publicationDate"),
        venue=item.get("venue") or None,
        url=item.get("url"),
        pdf_url=open_pdf.get("url"),
        citation_count=item.get("citationCount"),
    )


@retry(
    retry=retry_if_exception_type((RetryableStatus, httpx.TransportError)),
    wait=wait_exponential_jitter(initial=2, max=30),
    stop=stop_after_attempt(5),
    reraise=True,
)
async def _request(
    client: httpx.AsyncClient, method: str, path: str, **kwargs
) -> httpx.Response:
    await _limiter.acquire()
    response = await client.request(method, f"{BASE_URL}{path}", **kwargs)
    if response.status_code == 429 or response.status_code >= 500:
        raise RetryableStatus(f"{response.status_code} from Semantic Scholar")
    response.raise_for_status()
    return response


async def search(query: str, limit: int = 20) -> list[RawPaper]:
    """Full-text paper search."""
    async with httpx.AsyncClient(timeout=30.0, headers=_headers()) as client:
        try:
            response = await _request(
                client,
                "GET",
                "/paper/search",
                params={"query": query, "limit": limit, "fields": SEARCH_FIELDS},
            )
        except Exception as exc:
            logger.warning("S2 search failed for %r: %s", query, exc)
            return []
    data = response.json().get("data") or []
    return [p for p in (_to_raw_paper(item) for item in data) if p]


async def match_title(title: str) -> RawPaper | None:
    """Resolve a paper title (e.g. one surfaced by web search) to canonical metadata."""
    async with httpx.AsyncClient(timeout=30.0, headers=_headers()) as client:
        try:
            response = await _request(
                client,
                "GET",
                "/paper/search/match",
                params={"query": title, "fields": SEARCH_FIELDS},
            )
        except Exception:
            return None
    data = response.json().get("data") or []
    return _to_raw_paper(data[0]) if data else None


async def fetch_references(s2_ids: list[str]) -> dict[str, list[str]]:
    """Map each paper id to the list of paper ids it cites.

    One batch request per 400 ids, so citation edges cost 1-2 calls total
    instead of one call per paper.
    """
    results: dict[str, list[str]] = {}
    if not s2_ids:
        return results

    async with httpx.AsyncClient(timeout=60.0, headers=_headers()) as client:
        for start in range(0, len(s2_ids), BATCH_LIMIT):
            chunk = s2_ids[start : start + BATCH_LIMIT]
            try:
                response = await _request(
                    client,
                    "POST",
                    "/paper/batch",
                    params={"fields": "paperId,references.paperId"},
                    json={"ids": chunk},
                )
            except Exception as exc:
                logger.warning("S2 batch references failed: %s", exc)
                continue
            for item in response.json() or []:
                if not item:
                    continue
                paper_id = item.get("paperId")
                if not paper_id:
                    continue
                refs = [
                    r.get("paperId")
                    for r in (item.get("references") or [])
                    if r and r.get("paperId")
                ]
                results[paper_id] = refs
    return results


async def search_many(queries: list[str], limit: int = 20) -> list[RawPaper]:
    """Run several searches. The limiter serializes them regardless of gather()."""
    batches = await asyncio.gather(*(search(q, limit) for q in queries))
    return [paper for batch in batches for paper in batch]
