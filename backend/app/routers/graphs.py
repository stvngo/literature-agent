from fastapi import APIRouter, Depends, HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.db import get_db
from app.models.schemas import GraphVersion, GraphVersionMeta
from app.services import graph_store

router = APIRouter(prefix="/api/chats", tags=["graphs"])


@router.get("/{chat_id}/graph", response_model=GraphVersion)
async def latest_graph(
    chat_id: str, db: AsyncIOMotorDatabase = Depends(get_db)
) -> GraphVersion:
    graph = await graph_store.get_latest_graph(db, chat_id)
    if not graph:
        raise HTTPException(status_code=404, detail="No graph for this chat yet")
    return graph


@router.get("/{chat_id}/graph/versions", response_model=list[GraphVersionMeta])
async def graph_versions(
    chat_id: str, db: AsyncIOMotorDatabase = Depends(get_db)
) -> list[GraphVersionMeta]:
    return await graph_store.list_graph_versions(db, chat_id)


@router.get("/{chat_id}/graph/versions/{version}", response_model=GraphVersion)
async def graph_version(
    chat_id: str, version: int, db: AsyncIOMotorDatabase = Depends(get_db)
) -> GraphVersion:
    graph = await graph_store.get_graph_version(db, chat_id, version)
    if not graph:
        raise HTTPException(status_code=404, detail="Version not found")
    return graph
