"""Deep-scan endpoints.

Reports are keyed on the paper, so these live outside `/api/chats` entirely: a
scan run from one chat is served from cache in every other chat containing the
same paper.

The lock is **per paper**, not per chat. Scanning two papers at once is normal
and useful — unlike the graph agent, where concurrent runs on one chat would
race the version counter.

Paper ids contain colons and, for DOIs, slashes, so every route puts the id in a
`:path` segment with a literal suffix after it.
"""

import asyncio
import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Response
from motor.motor_asyncio import AsyncIOMotorDatabase
from sse_starlette.sse import EventSourceResponse

from app.agent.progress import ProgressReporter
from app.db import get_db
from app.models.events import SSEMessage
from app.models.schemas import PaperReport, ScanRequest
from app.scan.build_graph import get_scanner
from app.scan.state import ScanState
from app.services import graph_store, report_store
from app.services.blob_store import BlobStoreError, get_blob_store, validate_key

logger = logging.getLogger(__name__)

router = APIRouter(tags=["reports"])

_scan_locks: dict[str, asyncio.Lock] = {}


def _lock_for(paper_id: str) -> asyncio.Lock:
    if paper_id not in _scan_locks:
        _scan_locks[paper_id] = asyncio.Lock()
    return _scan_locks[paper_id]


@router.get("/api/papers/{paper_id:path}/report", response_model=PaperReport)
async def get_report(
    paper_id: str, db: AsyncIOMotorDatabase = Depends(get_db)
) -> PaperReport:
    report = await report_store.get_report(db, paper_id)
    if not report:
        raise HTTPException(status_code=404, detail="No report for this paper")
    return await report_store.with_urls(report)


@router.delete("/api/papers/{paper_id:path}/report")
async def delete_report(
    paper_id: str, db: AsyncIOMotorDatabase = Depends(get_db)
) -> dict[str, bool]:
    return {"deleted": await report_store.delete_report(db, paper_id)}


@router.post("/api/papers/{paper_id:path}/scan")
async def scan_paper(
    paper_id: str,
    body: ScanRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> EventSourceResponse:
    lock = _lock_for(paper_id)
    if lock.locked():
        raise HTTPException(
            status_code=409, detail="This paper is already being scanned"
        )

    existing = await report_store.get_report(db, paper_id)
    if existing and existing.status == "ready" and not body.force:
        # Cached. Answer on the same event shape the client already handles so
        # it needs no separate code path for a hit.
        async def cached():
            yield {"event": "report_ready", "data": json.dumps({"paper_id": paper_id})}
            yield {"event": "done", "data": json.dumps({"paper_id": paper_id})}

        return EventSourceResponse(cached(), ping=15)

    attachment_text = None
    if body.attachment_chat_id and body.attachment_id:
        chat = await graph_store.get_chat(db, body.attachment_chat_id)
        attachment = next(
            (a for a in (chat.attachments if chat else []) if a.id == body.attachment_id),
            None,
        )
        if not attachment:
            raise HTTPException(status_code=404, detail="Attachment not found")
        attachment_text = attachment.text

    state = ScanState(
        paper_id=paper_id,
        title=body.title,
        authors=body.authors,
        year=body.year,
        venue=body.venue,
        citation_count=body.citation_count,
        abstract=body.abstract,
        pdf_url=body.pdf_url,
        arxiv_id=body.arxiv_id,
        attachment_text=attachment_text,
    )

    async def event_stream():
        queue: asyncio.Queue = asyncio.Queue()
        reporter = ProgressReporter(queue)

        async with lock:
            # Claim the paper first: a reload mid-scan then shows progress
            # rather than an empty state.
            await report_store.mark_running(db, paper_id, body.title)

            task = asyncio.create_task(
                get_scanner().ainvoke(
                    state,
                    config={
                        "configurable": {"progress": reporter, "db": db},
                        "recursion_limit": 25,
                    },
                )
            )

            try:
                while True:
                    drain = asyncio.create_task(queue.get())
                    done, _ = await asyncio.wait(
                        {drain, task}, return_when=asyncio.FIRST_COMPLETED
                    )
                    if drain in done:
                        message: SSEMessage = drain.result()
                        yield {
                            "event": message.event,
                            "data": json.dumps(message.data),
                        }
                        continue

                    drain.cancel()
                    while not queue.empty():
                        message = queue.get_nowait()
                        yield {
                            "event": message.event,
                            "data": json.dumps(message.data),
                        }
                    break

                await task
            except asyncio.CancelledError:  # client disconnected
                task.cancel()
                # The report was claimed as "running" before the pipeline
                # started; without this it stays that way forever and the paper
                # looks permanently mid-scan. shield lets the write finish even
                # though this generator is being torn down.
                await asyncio.shield(
                    report_store.mark_error(
                        db, paper_id, "The scan was interrupted.", body.title
                    )
                )
                raise
            except Exception as exc:
                logger.exception("scan failed for %s", paper_id)
                task.cancel()
                await report_store.mark_error(db, paper_id, str(exc), body.title)
                yield {"event": "error", "data": json.dumps({"message": str(exc)})}
                return

            yield {"event": "done", "data": json.dumps({"paper_id": paper_id})}

    return EventSourceResponse(event_stream(), ping=15)


@router.get("/api/blobs/{key:path}")
async def get_blob(key: str) -> Response:
    """Serve a figure from the local backend.

    Only images are servable. A cached PDF is read server-side by the scan
    pipeline and is deliberately not addressable from the browser — re-serving a
    publisher's PDF from infrastructure we own is a different thing from caching
    it. With `BLOB_BACKEND=r2` the frontend never calls this at all, because
    `url_for` hands out a presigned URL instead.
    """
    if not key.endswith(".png"):
        raise HTTPException(status_code=404, detail="Not found")
    try:
        data = await get_blob_store().get(validate_key(key))
    except BlobStoreError:
        raise HTTPException(status_code=404, detail="Not found") from None
    return Response(
        content=data,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=86400"},
    )
