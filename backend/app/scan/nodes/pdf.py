"""Get the paper's PDF, from cache if we have already seen it."""

import logging

import httpx
from langchain_core.runnables import RunnableConfig

from app.agent.progress import get_reporter
from app.scan.state import ScanState
from app.services.blob_store import BlobStoreError, get_blob_store, pdf_key

logger = logging.getLogger(__name__)

FETCH_TIMEOUT = 60.0
MAX_PDF_BYTES = 40 * 1024 * 1024
UA = "literature-agent/0.1 (research tool)"


def _arxiv_pdf_url(arxiv_id: str) -> str:
    return f"https://arxiv.org/pdf/{arxiv_id.removesuffix('.pdf')}"


async def _download(url: str) -> bytes | None:
    try:
        async with httpx.AsyncClient(
            timeout=FETCH_TIMEOUT, follow_redirects=True, headers={"User-Agent": UA}
        ) as client:
            response = await client.get(url)
            response.raise_for_status()
            data = response.content
    except Exception as exc:
        logger.warning("PDF download failed for %s: %s", url, exc)
        return None

    # Publishers answer a bot with an HTML interstitial and a 200, so trust the
    # magic bytes rather than the status code or the content type.
    if not data.startswith(b"%PDF") or len(data) > MAX_PDF_BYTES:
        logger.warning("not a usable PDF at %s (%d bytes)", url, len(data))
        return None
    return data


async def ensure_pdf(state: ScanState, config: RunnableConfig | None = None) -> dict:
    """The only step that fails hard — everything after it needs the bytes."""
    reporter = get_reporter(config)
    await reporter.stage("ensure_pdf", "Fetching the paper…")

    if state.pdf_bytes:
        # Already supplied by the caller (a local file, or a re-run).
        return {"source": state.source or "supplied"}

    if state.attachment_text:
        # The user uploaded this paper themselves; extraction already happened
        # at upload time, so there is no PDF to fetch and no figures to crop.
        return {
            "text": state.attachment_text,
            "text_method": "attachment",
            "source": "attachment",
        }

    store = get_blob_store()
    key = pdf_key(state.paper_id)
    try:
        if await store.exists(key):
            await reporter.stage("ensure_pdf", "Reading the cached PDF…")
            return {"pdf_bytes": await store.get(key), "source": "cache"}
    except BlobStoreError as exc:
        logger.warning("blob cache read failed for %s: %s", key, exc)

    candidates: list[tuple[str, str]] = []
    if state.pdf_url:
        candidates.append(("pdf_url", state.pdf_url))
    if state.arxiv_id:
        candidates.append(("arxiv", _arxiv_pdf_url(state.arxiv_id)))

    for source, url in candidates:
        data = await _download(url)
        if data:
            try:
                await store.put(key, data, "application/pdf")
            except Exception as exc:  # caching is an optimisation, not a step
                logger.warning("could not cache PDF %s: %s", key, exc)
            return {"pdf_bytes": data, "source": source}

    return {
        "error": "No open-access PDF is available for this paper. "
        "Upload it in the chat and try again."
    }


def route_after_pdf(state: ScanState) -> str:
    return "persist" if state.error else "extract_text"
