"""A small, self-contained Semantic Scholar fetcher for evaluation.

Deliberately independent of `app.clients.semantic_scholar`: the evaluation has
to keep measuring the same thing while the pipeline's own client changes.

`POST /paper/batch` works without an API key. Every request goes through this
module's own 1.1s limiter (the unauthenticated pool allows ~1 req/s; tighter
intervals only trigger 429s and backoff).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.config import get_settings
from app.eval.ids import s2_lookup_id

logger = logging.getLogger(__name__)

BASE_URL = "https://api.semanticscholar.org/graph/v1"
BATCH_LIMIT = 400
MIN_INTERVAL = 1.1


class _Limiter:
    def __init__(self, interval: float) -> None:
        self.interval = interval
        self._lock = asyncio.Lock()
        self._last = 0.0

    async def wait(self) -> None:
        async with self._lock:
            delay = self.interval - (time.monotonic() - self._last)
            if delay > 0:
                await asyncio.sleep(delay)
            self._last = time.monotonic()


_limiter: _Limiter | None = None
_limiter_loop: asyncio.AbstractEventLoop | None = None


def _get_limiter() -> _Limiter:
    # asyncio.Lock binds to a loop; tests and scripts create several loops.
    global _limiter, _limiter_loop
    loop = asyncio.get_running_loop()
    if _limiter is None or _limiter_loop is not loop:
        _limiter = _Limiter(MIN_INTERVAL)
        _limiter_loop = loop
    return _limiter


def _headers() -> dict[str, str]:
    key = get_settings().s2_api_key
    return {"x-api-key": key} if key else {}


async def request(
    client: httpx.AsyncClient,
    method: str,
    path: str,
    *,
    attempts: int = 5,
    **kwargs: Any,
) -> Any:
    """One rate-limited S2 request with backoff on 429/5xx. Returns parsed JSON."""
    delay = 2.0
    for attempt in range(attempts):
        await _get_limiter().wait()
        try:
            response = await client.request(method, f"{BASE_URL}{path}", **kwargs)
        except httpx.TransportError as exc:
            if attempt == attempts - 1:
                raise
            logger.info("S2 transport error (%s); retrying in %.0fs", exc, delay)
        else:
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == attempts - 1:
                    response.raise_for_status()
                logger.info("S2 %s; retrying in %.0fs", response.status_code, delay)
            else:
                response.raise_for_status()
                return response.json()
        await asyncio.sleep(delay)
        delay = min(delay * 2, 30.0)
    raise RuntimeError("unreachable")


@dataclass
class ResolvedPaper:
    paper_id: str
    references: set[str] = field(default_factory=set)
    external_ids: dict[str, Any] = field(default_factory=dict)


async def fetch_for_nodes(nodes: list[Any]) -> dict[str, ResolvedPaper]:
    """Resolve graph nodes in S2 and fetch their reference lists.

    Returns node id -> ResolvedPaper for every node S2 recognised. Nodes with no
    usable id (`title:` ids) are skipped. Raises if S2 is unreachable, so the
    caller can tell "no references" apart from "could not ask".
    """
    lookups: list[tuple[str, str]] = []
    for node in nodes:
        lookup = s2_lookup_id(node)
        if lookup:
            lookups.append((node.id, lookup))

    resolved: dict[str, ResolvedPaper] = {}
    if not lookups:
        return resolved

    async with httpx.AsyncClient(timeout=60.0, headers=_headers()) as client:
        for start in range(0, len(lookups), BATCH_LIMIT):
            chunk = lookups[start : start + BATCH_LIMIT]
            data = await request(
                client,
                "POST",
                "/paper/batch",
                params={"fields": "paperId,externalIds,references.paperId"},
                json={"ids": [lookup for _, lookup in chunk]},
            )
            # The batch endpoint answers positionally, with null for unknown ids.
            for (node_id, _), item in zip(chunk, data or []):
                if not item or not item.get("paperId"):
                    continue
                refs = {
                    r["paperId"]
                    for r in (item.get("references") or [])
                    if r and r.get("paperId")
                }
                resolved[node_id] = ResolvedPaper(
                    paper_id=item["paperId"],
                    references=refs,
                    external_ids=item.get("externalIds") or {},
                )
    return resolved
