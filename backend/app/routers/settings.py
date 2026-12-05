"""Model/limit configuration. Backing store for the future settings UI.

Settings resolve in layers, most specific first:

1. the user's own overrides   (`/api/users/{username}/settings`)
2. the global overrides       (`/api/settings`, kept for back-compat)
3. env defaults               (`config.py`)

Each layer stores only the fields it overrides, so a user who changes one
field keeps following the global value — and the env default — for the rest.
An agent run loads the settings of the chat's owner.

There is no authentication: login is username-only by design for now, so any
caller can read or change any user's settings. Real auth is needed before this
is deployed anywhere shared.
"""

from typing import Any

from fastapi import APIRouter, Depends
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.config import get_settings
from app.db import get_db
from app.models.schemas import SettingsPayload, SettingsUpdate

# No prefix: the router serves both /api/settings and /api/users/.../settings,
# which keeps it self-contained in main.py.
router = APIRouter(tags=["settings"])

SETTINGS_ID = "app_settings"


def _user_doc_id(username: str) -> str:
    return f"user:{username}"


def _env_defaults() -> SettingsPayload:
    env = get_settings()
    return SettingsPayload(
        planner_model=env.planner_model,
        worker_model=env.worker_model,
        max_nodes_broad=env.max_nodes_broad,
        max_nodes_deep=env.max_nodes_deep,
    )


def _overrides(doc: dict[str, Any] | None) -> dict[str, Any]:
    if not doc:
        return {}
    fields = SettingsPayload.model_fields
    return {k: v for k, v in doc.items() if k in fields and v is not None}


async def load_settings(
    db: AsyncIOMotorDatabase, username: str | None = None
) -> SettingsPayload:
    merged = _env_defaults().model_dump()
    merged.update(_overrides(await db.settings.find_one({"_id": SETTINGS_ID})))
    if username:
        merged.update(
            _overrides(await db.settings.find_one({"_id": _user_doc_id(username)}))
        )
    return SettingsPayload(**merged)


async def _write(db: AsyncIOMotorDatabase, doc_id: str, body: SettingsUpdate) -> None:
    changes = body.model_dump(exclude_none=True)
    if changes:
        await db.settings.update_one({"_id": doc_id}, {"$set": changes}, upsert=True)


@router.get("/api/settings", response_model=SettingsPayload)
async def read_settings(
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> SettingsPayload:
    """The global defaults every user inherits (env defaults + global overrides)."""
    return await load_settings(db)


@router.put("/api/settings", response_model=SettingsPayload)
async def write_settings(
    body: SettingsUpdate, db: AsyncIOMotorDatabase = Depends(get_db)
) -> SettingsPayload:
    await _write(db, SETTINGS_ID, body)
    return await load_settings(db)


@router.get("/api/users/{username}/settings", response_model=SettingsPayload)
async def read_user_settings(
    username: str, db: AsyncIOMotorDatabase = Depends(get_db)
) -> SettingsPayload:
    """The settings a run for this user would use, fully resolved."""
    return await load_settings(db, username)


@router.put("/api/users/{username}/settings", response_model=SettingsPayload)
async def write_user_settings(
    username: str,
    body: SettingsUpdate,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> SettingsPayload:
    """Override some or all fields for one user. Omitted fields keep inheriting."""
    await _write(db, _user_doc_id(username), body)
    return await load_settings(db, username)


@router.delete("/api/users/{username}/settings", response_model=SettingsPayload)
async def reset_user_settings(
    username: str, db: AsyncIOMotorDatabase = Depends(get_db)
) -> SettingsPayload:
    """Drop the user's overrides; they inherit the global settings again."""
    await db.settings.delete_one({"_id": _user_doc_id(username)})
    return await load_settings(db, username)
