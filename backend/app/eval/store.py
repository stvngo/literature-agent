"""Mongo persistence for eval runs and cached per-version quality results.

- `eval_runs`: one document per `scripts/run_eval.py` invocation.
- `graph_quality`: intrinsic metrics for one (chat_id, version). A graph
  version is immutable once saved, so the result only goes stale when the
  metric code changes, which `metrics_version` tracks.
"""

from __future__ import annotations

from typing import Any

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.eval.definitions import METRICS_VERSION
from app.models.schemas import utcnow

SUMMARY_PROJECTION = {
    "results": 0,
}


async def save_run(db: AsyncIOMotorDatabase, run: dict[str, Any]) -> None:
    await db.eval_runs.insert_one({**run, "_id": run["id"]})


async def replace_run(db: AsyncIOMotorDatabase, run: dict[str, Any]) -> None:
    await db.eval_runs.replace_one({"_id": run["id"]}, {**run, "_id": run["id"]})


def _summary(doc: dict[str, Any]) -> dict[str, Any]:
    doc.pop("_id", None)
    return doc


async def list_runs(db: AsyncIOMotorDatabase, limit: int = 200) -> list[dict[str, Any]]:
    cursor = db.eval_runs.find({}, SUMMARY_PROJECTION).sort("created_at", -1).limit(limit)
    return [_summary(doc) async for doc in cursor]


async def get_run(db: AsyncIOMotorDatabase, run_id: str) -> dict[str, Any] | None:
    doc = await db.eval_runs.find_one({"_id": run_id})
    if doc:
        doc.pop("_id", None)
    return doc


async def get_quality(
    db: AsyncIOMotorDatabase, chat_id: str, version: int
) -> dict[str, Any] | None:
    doc = await db.graph_quality.find_one({"chat_id": chat_id, "version": version})
    if not doc or doc.get("metrics_version") != METRICS_VERSION:
        return None
    doc.pop("_id", None)
    return doc


async def put_quality(
    db: AsyncIOMotorDatabase, chat_id: str, version: int, result: dict[str, Any]
) -> dict[str, Any]:
    doc = {**result, "chat_id": chat_id, "version": version, "computed_at": utcnow()}
    await db.graph_quality.replace_one(
        {"chat_id": chat_id, "version": version}, doc, upsert=True
    )
    return doc
