"""OpenAlex works-search client — a second discovery source next to arXiv.

OpenAlex indexes journals and conferences that arXiv keyword search never
sees, and returns DOIs, arXiv ids, venues and citation counts with each hit.

Access (checked live, December 2026): no key is required, but keyless requests
share one small daily budget per IP address (US$0.10, at US$0.001 per search
— about a hundred searches a day) and are throttled per second as well. A
free key from openalex.org/settings/api gets its own budget ($1/day) and is
sent as the `api_key` query parameter when `OPENALEX_API_KEY` is set. We send
no `mailto` or other contact details.

Everything here degrades to an empty result: a spent budget (429), an outage
or a malformed response must never fail a build.
"""

import asyncio
import logging
import re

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

BASE_URL = "https://api.openalex.org"
SELECT = (
    "id,doi,display_name,publication_year,publication_date,cited_by_count,"
    "authorships,primary_location,locations,best_oa_location,ids,"
    "abstract_inverted_index"
)

# Documented per-second limits are 10 requests/s keyless (per IP) and 30 with
# a free key; we stay far under both. Separately, keyless searches are
# intermittently refused "while search is under heavy load" with a Retry-After
# of 30-40s (seen live, Dec 2026) — no spacing avoids that, so such a 429 is
# not waited out (see _get).
KEYLESS_INTERVAL = 1.0
KEYED_INTERVAL = 0.2
# A per-second 429 says "retry after ~1s"; anything longer is the load or
# budget kind, and waiting it out would stall the whole build.
MAX_RETRY_AFTER = 2.0
_limiter = RateLimiter(min_interval=KEYLESS_INTERVAL)

_ARXIV_ABS = re.compile(r"arxiv\.org/(?:abs|pdf)/([^\s?#]+?)(?:v\d+)?(?:\.pdf)?$", re.I)
_ARXIV_DOI = re.compile(r"^10\.48550/arxiv\.(.+)$", re.I)
_TAGS = re.compile(r"<[^>]+>")


class RetryableStatus(Exception):
    pass


def reconstruct_abstract(inverted: dict[str, list[int]] | None) -> str | None:
    """OpenAlex ships abstracts as {word: [positions]}; put the words back in order."""
    if not inverted:
        return None
    positions: dict[int, str] = {}
    for word, places in inverted.items():
        for place in places or []:
            positions[place] = word
    if not positions:
        return None
    return " ".join(positions[i] for i in sorted(positions))


def _strip_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", doi.strip(), flags=re.I) or None


def _arxiv_id(work: dict, doi: str | None) -> str | None:
    if doi:
        match = _ARXIV_DOI.match(doi)
        if match:
            return match.group(1)
    candidates = [(work.get("ids") or {}).get("arxiv")]
    for location in work.get("locations") or []:
        candidates += [location.get("landing_page_url"), location.get("pdf_url")]
    for url in candidates:
        match = _ARXIV_ABS.search(url or "")
        if match:
            return match.group(1)
    return None


def to_raw_paper(work: dict) -> RawPaper | None:
    title = " ".join(_TAGS.sub("", work.get("display_name") or "").split())
    if not title:
        return None
    doi = _strip_doi(work.get("doi"))
    arxiv_id = _arxiv_id(work, doi)
    primary = work.get("primary_location") or {}
    best_oa = work.get("best_oa_location") or {}
    venue = (primary.get("source") or {}).get("display_name")
    pdf_url = best_oa.get("pdf_url") or primary.get("pdf_url")
    if not pdf_url and arxiv_id:
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
    url = primary.get("landing_page_url") or (f"https://doi.org/{doi}" if doi else work.get("id"))
    authors = [
        a["author"]["display_name"]
        for a in work.get("authorships") or []
        if (a.get("author") or {}).get("display_name")
    ]
    return RawPaper(
        source="openalex",
        arxiv_id=arxiv_id,
        doi=doi,
        title=title,
        abstract=reconstruct_abstract(work.get("abstract_inverted_index")),
        authors=authors,
        year=work.get("publication_year"),
        date=work.get("publication_date"),
        venue=venue or None,
        url=url,
        pdf_url=pdf_url,
        citation_count=work.get("cited_by_count"),
    )


@retry(
    retry=retry_if_exception_type((RetryableStatus, httpx.TransportError)),
    wait=wait_exponential_jitter(initial=1, max=10),
    stop=stop_after_attempt(3),
    reraise=True,
)
async def _get(client: httpx.AsyncClient, path: str, params: dict) -> httpx.Response:
    await _limiter.acquire()
    response = await client.get(f"{BASE_URL}{path}", params=params)
    if response.status_code == 429:
        # Only the short per-second kind is worth retrying. A spent daily
        # budget or the long "heavy load" refusal falls through to
        # raise_for_status, and discovery continues without OpenAlex.
        try:
            retry_after = float(response.headers.get("retry-after", "inf"))
        except ValueError:
            retry_after = float("inf")
        if retry_after <= MAX_RETRY_AFTER:
            await asyncio.sleep(retry_after)
            raise RetryableStatus("429 (per-second) from OpenAlex")
    if response.status_code >= 500:
        raise RetryableStatus(f"{response.status_code} from OpenAlex")
    response.raise_for_status()
    return response


async def search(query: str, per_page: int = 15) -> list[RawPaper]:
    """Relevance-ranked works search over titles, abstracts and full text."""
    params: dict = {"search": query, "per-page": per_page, "select": SELECT}
    key = get_settings().openalex_api_key
    if key:
        params["api_key"] = key
        _limiter.relax(KEYED_INTERVAL)
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await _get(client, "/works", params)
        results = response.json().get("results") or []
    except Exception as exc:
        logger.warning("OpenAlex search failed for %r: %s", query, exc)
        return []
    papers = []
    for work in results:
        try:
            paper = to_raw_paper(work)
        except Exception as exc:  # one odd record must not lose the page
            logger.debug("skipping malformed OpenAlex work: %s", exc)
            continue
        if paper:
            papers.append(paper)
    return papers


async def search_many(queries: list[str], per_page: int = 15) -> list[RawPaper]:
    batches = await asyncio.gather(*(search(q, per_page) for q in queries))
    return [paper for batch in batches for paper in batch]
