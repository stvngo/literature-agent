"""Persistence for per-paper deep-scan reports.

Mirrors `graph_store.py`'s conventions. The collection is keyed on `paper_id`
rather than on a chat or a graph node: a node is embedded in each
`GraphVersion`, so an expand or rebuild would silently orphan every report,
while a paper id is stable across chats and users.

Figure *bytes* live in the blob store; the report keeps only the key. A
presigned URL would expire inside the document, so `url` is stripped on write
and refilled on read.
"""

from collections.abc import Iterable

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.models.schemas import PaperReport, ReportFigure, utcnow


def _doc(report: PaperReport) -> dict:
    data = report.model_dump()
    # Never persist a URL — see the module docstring.
    for figure in data.get("figures", []):
        figure.pop("url", None)
    return {**data, "_id": report.paper_id}


async def get_report(db: AsyncIOMotorDatabase, paper_id: str) -> PaperReport | None:
    doc = await db.paper_reports.find_one({"_id": paper_id})
    if not doc:
        return None
    doc.pop("_id", None)
    return PaperReport(**doc)


async def get_ready_reports(
    db: AsyncIOMotorDatabase, paper_ids: Iterable[str]
) -> dict[str, PaperReport]:
    """Finished reports for any of `paper_ids`, keyed by paper id, in one query.

    Read-only; running, errored and pending reports are skipped. Figures come
    back without URLs — callers that render them must go through `with_urls`.
    """
    ids = list(dict.fromkeys(paper_ids))
    if not ids:
        return {}
    reports: dict[str, PaperReport] = {}
    async for doc in db.paper_reports.find({"_id": {"$in": ids}, "status": "ready"}):
        doc.pop("_id", None)
        report = PaperReport(**doc)
        reports[report.paper_id] = report
    return reports


async def save_report(db: AsyncIOMotorDatabase, report: PaperReport) -> PaperReport:
    await db.paper_reports.replace_one(
        {"_id": report.paper_id}, _doc(report), upsert=True
    )
    return report


async def mark_running(
    db: AsyncIOMotorDatabase, paper_id: str, title: str = ""
) -> PaperReport:
    """Claim the paper before the pipeline starts, so a reload mid-scan shows
    progress rather than an empty state."""
    report = PaperReport(
        paper_id=paper_id, title=title, status="running", created_at=utcnow()
    )
    return await save_report(db, report)


async def mark_error(
    db: AsyncIOMotorDatabase, paper_id: str, error: str, title: str = ""
) -> PaperReport:
    report = PaperReport(
        paper_id=paper_id, title=title, status="error", error=error
    )
    return await save_report(db, report)


async def delete_report(db: AsyncIOMotorDatabase, paper_id: str) -> bool:
    result = await db.paper_reports.delete_one({"_id": paper_id})
    return result.deleted_count > 0


async def with_urls(report: PaperReport) -> PaperReport:
    """Return a copy whose figures carry a currently-valid URL.

    Local backend URLs are stable paths; R2 URLs are signed and short-lived,
    which is why this happens per read rather than at write time.
    """
    from app.services.blob_store import get_blob_store

    store = get_blob_store()
    figures: list[ReportFigure] = []
    for figure in report.figures:
        figures.append(
            figure.model_copy(update={"url": await store.url_for(figure.key)})
        )
    return report.model_copy(update={"figures": figures})
