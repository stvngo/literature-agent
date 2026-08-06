from fastapi import APIRouter, Depends
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.db import get_db
from app.models.schemas import ChatSummary, LoginRequest, User
from app.services import graph_store

router = APIRouter(prefix="/api/users", tags=["users"])


@router.post("/login", response_model=User)
async def login(
    body: LoginRequest, db: AsyncIOMotorDatabase = Depends(get_db)
) -> User:
    """Simple username-only login — upserts the user and returns the profile."""
    return await graph_store.upsert_user(db, body.username)


@router.get("/{username}/chats", response_model=list[ChatSummary])
async def user_chats(
    username: str, db: AsyncIOMotorDatabase = Depends(get_db)
) -> list[ChatSummary]:
    return await graph_store.list_chats(db, username)
