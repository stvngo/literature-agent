from fastapi import APIRouter, Depends, HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.db import get_db
from app.models.schemas import Chat, CreateChatRequest
from app.services import graph_store

router = APIRouter(prefix="/api/chats", tags=["chats"])


@router.post("", response_model=Chat)
async def create_chat(
    body: CreateChatRequest, db: AsyncIOMotorDatabase = Depends(get_db)
) -> Chat:
    await graph_store.upsert_user(db, body.username)
    return await graph_store.create_chat(db, body.username, body.title)


@router.get("/{chat_id}", response_model=Chat)
async def get_chat(chat_id: str, db: AsyncIOMotorDatabase = Depends(get_db)) -> Chat:
    chat = await graph_store.get_chat(db, chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    return chat


@router.delete("/{chat_id}")
async def delete_chat(
    chat_id: str, db: AsyncIOMotorDatabase = Depends(get_db)
) -> dict[str, bool]:
    """Deletes the chat and cascade-deletes every graph version under it."""
    deleted = await graph_store.delete_chat(db, chat_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Chat not found")
    return {"deleted": True}
