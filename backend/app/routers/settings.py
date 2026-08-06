"""Model/limit configuration. Backing store for the future settings UI.

Falls back to env defaults when no override document exists.
"""

from fastapi import APIRouter, Depends
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.config import get_settings
from app.db import get_db
from app.models.schemas import SettingsPayload

router = APIRouter(prefix="/api/settings", tags=["settings"])

SETTINGS_ID = "app_settings"


async def load_settings(db: AsyncIOMotorDatabase) -> SettingsPayload:
    env = get_settings()
    defaults = SettingsPayload(
        planner_model=env.planner_model,
        worker_model=env.worker_model,
        max_nodes_broad=env.max_nodes_broad,
        max_nodes_deep=env.max_nodes_deep,
    )
    doc = await db.settings.find_one({"_id": SETTINGS_ID})
    if not doc:
        return defaults
    doc.pop("_id", None)
    return SettingsPayload(**{**defaults.model_dump(), **doc})


@router.get("", response_model=SettingsPayload)
async def read_settings(
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> SettingsPayload:
    return await load_settings(db)


@router.put("", response_model=SettingsPayload)
async def write_settings(
    body: SettingsPayload, db: AsyncIOMotorDatabase = Depends(get_db)
) -> SettingsPayload:
    await db.settings.update_one(
        {"_id": SETTINGS_ID}, {"$set": body.model_dump()}, upsert=True
    )
    return body
