"""Evaluation API: metric definitions, stored eval runs, per-version quality.

The quality endpoint fetches reference lists from Semantic Scholar live (one
batch call, a few seconds), so results are cached in `graph_quality` keyed on
(chat_id, version). A result computed while S2 was unreachable is returned but
not cached, so the next request tries again.
"""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.db import get_db
from app.eval import store
from app.eval.benchmark import list_benchmarks
from app.eval.definitions import METRICS, METRICS_VERSION
from app.eval.intrinsic import measure_graph
from app.eval.usage import PRICE_NOTE, PRICE_TABLE
from app.services import graph_store

router = APIRouter(tags=["eval"])


@router.get("/api/eval/metrics")
async def metric_definitions() -> dict[str, Any]:
    return {
        "metrics_version": METRICS_VERSION,
        "metrics": [m.model_dump() for m in METRICS],
        "price_table": {k: {"input": v[0], "output": v[1]} for k, v in PRICE_TABLE.items()},
        "price_note": PRICE_NOTE,
    }


@router.get("/api/eval/benchmarks")
async def benchmarks() -> list[dict[str, Any]]:
    return [
        {
            "id": b.id,
            "prompt": b.prompt,
            "mode": b.mode,
            "survey": b.survey.model_dump(),
            "cutoff_year": b.cutoff_year,
            "references": len(b.references),
            "canonical": len(b.canonical),
        }
        for b in list_benchmarks()
    ]


@router.get("/api/eval/runs")
async def eval_runs(db: AsyncIOMotorDatabase = Depends(get_db)) -> list[dict[str, Any]]:
    return await store.list_runs(db)


@router.get("/api/eval/runs/{run_id}")
async def eval_run(run_id: str, db: AsyncIOMotorDatabase = Depends(get_db)) -> dict[str, Any]:
    run = await store.get_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Eval run not found")
    return run


@router.get("/api/chats/{chat_id}/graph/versions/{version}/quality")
async def graph_quality(
    chat_id: str,
    version: int,
    refresh: bool = False,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> dict[str, Any]:
    if not refresh:
        cached = await store.get_quality(db, chat_id, version)
        if cached:
            return {**cached, "cached": True}

    graph = await graph_store.get_graph_version(db, chat_id, version)
    if not graph:
        raise HTTPException(status_code=404, detail="Version not found")

    result = await measure_graph(graph)
    result.pop("resolved_s2", None)
    if result["references_status"] == "ok":
        result = await store.put_quality(db, chat_id, version, result)
    else:
        result = {**result, "chat_id": chat_id, "version": version}
    result.pop("_id", None)
    return {**result, "cached": False}
