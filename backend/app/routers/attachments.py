"""Upload, list and remove the files that ground a chat's graph.

Extraction happens here, synchronously, so a bad file fails at upload where the
user can see it — rather than silently degrading an agent run minutes later.
"""

import logging
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.db import get_db
from app.models.schemas import Attachment, AttachmentMeta, utcnow
from app.services import extract as extract_service
from app.services import graph_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chats", tags=["attachments"])

MAX_ATTACHMENTS = 10


@router.post("/{chat_id}/attachments", response_model=AttachmentMeta)
async def upload_attachment(
    chat_id: str,
    file: UploadFile = File(...),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> AttachmentMeta:
    chat = await graph_store.get_chat(db, chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    if len(chat.attachments) >= MAX_ATTACHMENTS:
        raise HTTPException(
            status_code=400,
            detail=f"A chat can hold at most {MAX_ATTACHMENTS} attachments.",
        )

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="That file is empty.")
    if len(data) > extract_service.MAX_UPLOAD_BYTES:
        limit_mb = extract_service.MAX_UPLOAD_BYTES // (1024 * 1024)
        raise HTTPException(status_code=413, detail=f"Files must be under {limit_mb}MB.")

    filename = file.filename or "attachment.txt"
    try:
        result = await extract_service.extract(filename, data)
    except Exception as exc:
        logger.exception("extraction failed for %s", filename)
        raise HTTPException(status_code=400, detail=f"Could not read that file: {exc}")

    attachment = Attachment(
        id=str(uuid.uuid4()),
        filename=filename,
        kind=result.kind,
        method=result.method,
        chars=len(result.text),
        pages=result.pages,
        truncated=result.truncated,
        warning=result.warning,
        created_at=utcnow(),
        text=result.text,
    )
    await graph_store.add_attachment(db, chat_id, attachment)
    return AttachmentMeta.of(attachment)


@router.get("/{chat_id}/attachments", response_model=list[AttachmentMeta])
async def list_attachments(
    chat_id: str, db: AsyncIOMotorDatabase = Depends(get_db)
) -> list[AttachmentMeta]:
    return [AttachmentMeta.of(a) for a in await graph_store.list_attachments(db, chat_id)]


@router.delete("/{chat_id}/attachments/{attachment_id}")
async def delete_attachment(
    chat_id: str, attachment_id: str, db: AsyncIOMotorDatabase = Depends(get_db)
) -> dict[str, bool]:
    removed = await graph_store.delete_attachment(db, chat_id, attachment_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Attachment not found")
    return {"deleted": True}
