"""Semantic Scholar Graph API client.

Rate limits are the main operational risk: the unauthenticated pool is shared
and allows ~1 request/second, and an API key is also limited to 1 request/second
(but on a quota of its own). Every call goes through a global token bucket at a
1.1s interval and retries with exponential backoff on 429/5xx.

`/paper/batch` is the workhorse. It works without a key, accepts `ARXIV:<id>`,
`DOI:<doi>` and raw paperIds in one list, and returns metadata, the reference
list and the SPECTER2 embedding together — so every candidate in a build is
resolved in one or two calls instead of one `/paper/search/match` per paper.
`match_title` is only for papers that arrive with no identifier at all.
"""

import asyncio
import difflib
import logging

import httpx
from pydantic import BaseModel, Field
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.clients.rate_limit import RateLimiter
from app.config import get_settings
from app.models.schemas import RawPaper, normalize_title

logger = logging.getLogger(__name__)

BASE_URL = "https://api.semanticscholar.org/graph/v1"
SEARCH_FIELDS = (
    "paperId,title,abstract,year,publicationDate,venue,authors,"
    "externalIds,citationCount,url,openAccessPdf"
)

# The API accepts up to 500 ids per batch call and refuses responses over
# 10MB. With references and a 768-float embedding a paper is ~20KB (measured:
# 200 arXiv papers -> 4.2MB, 500 -> 10.3MB, right at the cap), so we send 100
# per call and halve a chunk that still comes back too large.
BATCH_LIMIT = 500
BATCH_CHUNK = 100

# /paper/search/match returns its best hit even when that hit is a different
# paper. Below this normalised-title similarity the hit is rejected, because a
# wrong match attaches another paper's citation count, DOI and references.
TITLE_MATCH_THRESHOLD = 0.9

_limiter = RateLimiter(min_interval=1.1)


class RetryableStatus(Exception):
    pass


class PaperRecord(BaseModel):
    """Everything one batch lookup returns for a paper."""

    paper: RawPaper
    references: list[str] = Field(default_factory=list)
    embedding: list[float] | None = None

    @property
    def s2_id(self) -> str:
        return self.paper.s2_id or ""


def _headers() -> dict[str, str]:
    """The API key header, if one is configured.

    A key does NOT raise the request rate: S2 issues keys at 1 request/second,
    cumulative across all endpoints, and asks clients to stay below it. What a
    key buys is a quota of our own instead of the shared unauthenticated pool
    (which 429s under load and can block an IP for minutes), plus access to
    `/paper/search`. So the limiter keeps its 1.1s interval either way.
    """
    key = get_settings().s2_api_key
    return {"x-api-key": key} if key else {}


def _similar(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def titles_match(a: str, b: str) -> bool:
    """True when two titles name the same paper.

    Tolerates casing, punctuation, hyphenation ("pre-training" / "pretraining")
    and spelling variants ("modelling" / "modeling"). A character ratio alone is
    not enough: "Attention Is All You Need" and "Attention Is Not All You Need"
    score 0.93, and "GPT-3" / "GPT-4" reports differ by one character. So every
    word that appears in only one title must be a near-spelling of a word that
    appears only in the other.
    """
    left, right = normalize_title(a), normalize_title(b)
    if not left or not right:
        return False
    if left.replace(" ", "") == right.replace(" ", ""):
        return True
    if _similar(left, right) < TITLE_MATCH_THRESHOLD:
        return False
    left_words, right_words = set(left.split()), set(right.split())
    only_left, only_right = left_words - right_words, right_words - left_words
    for word in only_left:
        if not any(_similar(word, other) >= 0.8 for other in only_right):
            return False
    for word in only_right:
        if not any(_similar(word, other) >= 0.8 for other in only_left):
            return False
    return True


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
        # The API returns {"url": ""} rather than null when there is no PDF.
        pdf_url=open_pdf.get("url") or None,
        citation_count=item.get("citationCount"),
    )


def _to_record(item: dict | None) -> PaperRecord | None:
    if not item or not item.get("paperId"):
        return None
    paper = _to_raw_paper(item)
    if paper is None:
        return None
    refs = [r["paperId"] for r in (item.get("references") or []) if r and r.get("paperId")]
    vector = (item.get("embedding") or {}).get("vector")
    paper.reference_ids = refs
    return PaperRecord(
        paper=paper,
        references=refs,
        embedding=[float(x) for x in vector] if vector else None,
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
    """Resolve a paper title (e.g. one surfaced by web search) to canonical metadata.

    Returns None unless S2's best hit really is this paper (see titles_match).
    """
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
    paper = _to_raw_paper(data[0]) if data else None
    if paper is None:
        return None
    if not titles_match(title, paper.title):
        logger.info("rejected S2 title match %r for %r", paper.title[:60], title[:60])
        return None
    return paper


def batch_id(paper: RawPaper) -> str | None:
    """The id to send to /paper/batch for a paper, strongest first."""
    if paper.s2_id:
        return paper.s2_id
    if paper.arxiv_id:
        return f"ARXIV:{paper.arxiv_id}"
    if paper.doi:
        return f"DOI:{paper.doi}"
    return None


async def _batch_chunk(
    client: httpx.AsyncClient, ids: list[str], fields: str
) -> list[PaperRecord | None]:
    try:
        response = await _request(
            client, "POST", "/paper/batch", params={"fields": fields}, json={"ids": ids}
        )
    except httpx.HTTPStatusError as exc:
        # S2 answers 400 "No valid paper ids given" when *none* of the ids
        # resolve (e.g. a chunk of OpenAlex DOIs S2 has never seen): that is
        # simply "all missing". Any other 400 on a multi-id chunk is taken to
        # be the 10MB response cap, so the chunk is halved and retried.
        if exc.response.status_code == 400 and "no valid paper ids" in exc.response.text.lower():
            return [None] * len(ids)
        if exc.response.status_code == 400 and len(ids) > 1:
            mid = len(ids) // 2
            left = await _batch_chunk(client, ids[:mid], fields)
            right = await _batch_chunk(client, ids[mid:], fields)
            return left + right
        logger.warning("S2 batch failed (%s ids): %s", len(ids), exc)
        return [None] * len(ids)
    except Exception as exc:
        logger.warning("S2 batch failed (%s ids): %s", len(ids), exc)
        return [None] * len(ids)

    items = response.json() or []
    if len(items) != len(ids):  # the API returns exactly one slot per id
        logger.warning("S2 batch returned %s items for %s ids", len(items), len(ids))
        return [None] * len(ids)
    return [_to_record(item) for item in items]


async def fetch_batch(
    ids: list[str], *, references: bool = True, embedding: bool = True
) -> list[PaperRecord | None]:
    """Look up many papers at once. The result is aligned with `ids`; None = not found.

    `ids` may mix raw paperIds, `ARXIV:<id>` and `DOI:<doi>`. Chunks are issued
    concurrently: the limiter spaces their starts, but a slow response for one
    chunk does not hold up the next.
    """
    if not ids:
        return []
    fields = SEARCH_FIELDS
    if references:
        fields += ",references.paperId"
    if embedding:
        fields += ",embedding.specter_v2"
    chunks = [ids[i : i + BATCH_CHUNK] for i in range(0, len(ids), BATCH_CHUNK)]
    async with httpx.AsyncClient(timeout=90.0, headers=_headers()) as client:
        results = await asyncio.gather(*(_batch_chunk(client, c, fields) for c in chunks))
    return [record for chunk in results for record in chunk]


async def fetch_references(s2_ids: list[str]) -> dict[str, list[str]]:
    """Map each paper id to the list of paper ids it cites (one batch call per chunk)."""
    records = await fetch_batch(s2_ids, embedding=False)
    return {r.s2_id: r.references for r in records if r}


async def search_many(queries: list[str], limit: int = 20) -> list[RawPaper]:
    """Run several searches. The limiter serializes them regardless of gather()."""
    batches = await asyncio.gather(*(search(q, limit) for q in queries))
    return [paper for batch in batches for paper in batch]
