"""Run the real agent on benchmark topics and score what it builds.

`scripts/run_eval.py` is the command-line front end; the logic lives here so it
can be tested with a stub agent.
"""

from __future__ import annotations

import logging
import time
import traceback
import uuid
from statistics import mean
from typing import Any

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.agent.state import AgentState
from app.config import get_settings
from app.eval.benchmark import Benchmark, compute_benchmark
from app.eval.definitions import METRICS_BY_ID, METRICS_VERSION
from app.eval.intrinsic import measure_graph
from app.eval.timing import TimingReporter, node_timings
from app.eval.usage import PRICE_NOTE, UsageTracker, track_raw_sdk
from app.models.schemas import ChatMessage, GraphVersion, utcnow
from app.services import graph_store

logger = logging.getLogger(__name__)

# Eval chats live under their own user so they never appear in a person's list.
EVAL_USERNAME = "eval"


async def load_run_settings(db: AsyncIOMotorDatabase) -> dict[str, Any]:
    """The settings a chat run would use right now (stored overrides, else env)."""
    try:
        from app.routers.settings import load_settings

        return (await load_settings(db)).model_dump()
    except Exception as exc:  # the settings module is owned elsewhere; degrade
        logger.warning("could not load stored settings (%s); using env defaults", exc)
        env = get_settings()
        return {
            "planner_model": env.planner_model,
            "worker_model": env.worker_model,
            "max_nodes_broad": env.max_nodes_broad,
            "max_nodes_deep": env.max_nodes_deep,
        }


async def score_graph(graph: GraphVersion, bench: Benchmark | None) -> dict[str, Any]:
    intrinsic = await measure_graph(graph)
    resolved_s2 = intrinsic.pop("resolved_s2", {})
    benchmark = compute_benchmark(graph, bench, resolved_s2) if bench else None
    return {"intrinsic": intrinsic, "benchmark": benchmark}


def _get(state: Any, key: str) -> Any:
    if isinstance(state, dict):
        return state.get(key)
    return getattr(state, key, None)


async def run_topic(
    db: AsyncIOMotorDatabase,
    bench: Benchmark,
    settings: dict[str, Any],
    agent: Any,
) -> dict[str, Any]:
    """One real agent run on a benchmark prompt, then scoring. Never raises."""
    result: dict[str, Any] = {"topic_id": bench.id, "prompt": bench.prompt, "status": "error"}
    reporter = TimingReporter()
    tracker = UsageTracker()
    start = time.monotonic()
    updates: list[tuple[str, float]] = []
    try:
        await graph_store.upsert_user(db, EVAL_USERNAME)
        chat = await graph_store.create_chat(db, EVAL_USERNAME, f"[eval] {bench.id}")
        result["chat_id"] = chat.id
        await graph_store.append_message(
            db, chat.id, ChatMessage(id=str(uuid.uuid4()), role="user", content=bench.prompt)
        )

        state = AgentState(chat_id=chat.id, user_message=bench.prompt)
        config = {
            "configurable": {"progress": reporter, "settings": settings},
            "callbacks": [tracker],
            "recursion_limit": 50,
        }
        final: Any = None
        with track_raw_sdk(tracker):
            async for mode, chunk in agent.astream(
                state, config=config, stream_mode=["updates", "values"]
            ):
                if mode == "updates":
                    for name in chunk or {}:
                        updates.append((name, time.monotonic()))
                elif mode == "values":
                    final = chunk
        result["duration_s"] = round(time.monotonic() - start, 2)

        reply = _get(final, "assistant_reply") or ""
        version = _get(final, "graph_version")
        await graph_store.append_message(
            db,
            chat.id,
            ChatMessage(
                id=str(uuid.uuid4()),
                role="assistant",
                content=reply,
                graph_version=version,
                stages=[e["label"] for e in reporter.events],
            ),
        )
        result.update(action=_get(final, "action"), mode=_get(final, "mode"), version=version)
        if version is None:
            raise RuntimeError(
                f"the agent produced no graph (action={_get(final, 'action')!r}, "
                f"error={_get(final, 'error')!r})"
            )
        graph = await graph_store.get_graph_version(db, chat.id, version)
        if graph is None:
            raise RuntimeError(f"graph version {version} was not saved")
        result["topic"] = graph.topic
        result.update(await score_graph(graph, bench))
        result["status"] = "ok"
    except Exception as exc:
        logger.exception("eval topic %s failed", bench.id)
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-4000:]
        result.setdefault("duration_s", round(time.monotonic() - start, 2))
    finally:
        result["stages"] = reporter.stages(end=time.monotonic() - reporter.started)
        result["node_timings"] = node_timings(updates, start)
        result["usage"] = tracker.summary()
        result["cost_usd"] = result["usage"]["total_usd"]
    return result


async def score_existing(
    db: AsyncIOMotorDatabase,
    chat_id: str,
    version: int | None,
    bench: Benchmark | None,
) -> dict[str, Any]:
    """Score a graph that already exists. No model calls, so no cost."""
    result: dict[str, Any] = {
        "topic_id": bench.id if bench else None,
        "prompt": bench.prompt if bench else None,
        "chat_id": chat_id,
        "status": "error",
        "cost_usd": 0.0,
    }
    try:
        graph = (
            await graph_store.get_graph_version(db, chat_id, version)
            if version is not None
            else await graph_store.get_latest_graph(db, chat_id)
        )
        if graph is None:
            raise RuntimeError(f"no graph for chat {chat_id} (version {version or 'latest'})")
        result.update(version=graph.version, topic=graph.topic, mode=graph.mode)
        result.update(await score_graph(graph, bench))
        result["status"] = "ok"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


async def rescore_run(db: AsyncIOMotorDatabase, run: dict[str, Any]) -> dict[str, Any]:
    """Re-score a stored run's graphs with the current metric code and benchmarks.

    Graph versions are immutable, so this needs no model calls: it keeps each
    topic's cost, usage and timings and replaces only its scores. Use it after a
    metric or benchmark change so old runs stay comparable with new ones.
    """
    from app.eval.benchmark import load_benchmark

    results = []
    for old in run.get("results") or []:
        result = dict(old)
        if old.get("status") == "ok" and old.get("chat_id") and old.get("version") is not None:
            graph = await graph_store.get_graph_version(db, old["chat_id"], old["version"])
            if graph is None:
                result["rescore_error"] = "graph version no longer exists"
            else:
                try:
                    bench = load_benchmark(old["topic_id"]) if old.get("topic_id") else None
                except FileNotFoundError:
                    bench = None  # benchmark removed since: keep intrinsic scores only
                result.update(await score_graph(graph, bench))
                result.pop("rescore_error", None)
        results.append(result)
    benches = []
    for topic_id in sorted({r["topic_id"] for r in results if r.get("topic_id")}):
        try:
            benches.append(load_benchmark(topic_id))
        except FileNotFoundError:
            pass
    return {
        **run,
        "results": results,
        "aggregates": {
            **aggregate(results),
            # Cost and duration describe the original run, not the rescore.
            "cost_usd": (run.get("aggregates") or {}).get("cost_usd"),
            "duration_s": (run.get("aggregates") or {}).get("duration_s"),
        },
        "benchmarks": {b.id: {"survey": b.survey.title, "built_at": b.built_at} for b in benches},
        "metrics_version": METRICS_VERSION,
        "rescored_at": utcnow(),
        "rescored_from_metrics_version": run.get("metrics_version"),
    }


# ---------------- aggregation ----------------


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean of each metric over topics that completed. Booleans become % true."""
    ok = [r for r in results if r.get("status") == "ok"]
    values: dict[str, list[float]] = {}
    for r in ok:
        for part in ("intrinsic", "benchmark"):
            metrics = ((r.get(part) or {}).get("metrics")) or {}
            for key, value in metrics.items():
                if value is None or key not in METRICS_BY_ID:
                    continue
                values.setdefault(key, []).append(100.0 * value if isinstance(value, bool) else float(value))
    out: dict[str, Any] = {k: round(mean(v), 2) for k, v in values.items()}
    durations = [r["duration_s"] for r in ok if r.get("duration_s") is not None]
    out["duration_s"] = round(mean(durations), 1) if durations else None
    out["cost_usd"] = round(mean(r.get("cost_usd") or 0.0 for r in ok), 4) if ok else None
    out["topics_ok"] = len(ok)
    out["topics_total"] = len(results)
    return out


def merge_usage(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_model: dict[str, dict[str, Any]] = {}
    untracked: list[str] = []
    total = 0.0
    for r in results:
        usage = r.get("usage") or {}
        total += usage.get("total_usd") or 0.0
        untracked += [f"{r.get('topic_id')}: {u}" for u in usage.get("untracked") or []]
        for model, data in (usage.get("by_model") or {}).items():
            into = by_model.setdefault(model, {"sources": []})
            for key, value in data.items():
                if key == "sources":
                    into["sources"] = sorted(set(into["sources"]) | set(value))
                elif isinstance(value, (int, float)) and value is not None:
                    into[key] = round((into.get(key) or 0) + value, 6)
    return {
        "total_usd": round(total, 4),
        "by_model": by_model,
        "untracked": untracked,
        "price_note": PRICE_NOTE,
    }


def build_run(
    *,
    kind: str,
    results: list[dict[str, Any]],
    settings: dict[str, Any],
    git: dict[str, Any],
    benches: list[Benchmark],
    duration_s: float,
    note: str | None = None,
) -> dict[str, Any]:
    ok = sum(1 for r in results if r.get("status") == "ok")
    return {
        "id": str(uuid.uuid4()),
        "created_at": utcnow(),
        "kind": kind,
        "note": note,
        "git": git,
        "settings": settings,
        "metrics_version": METRICS_VERSION,
        "topics": [r.get("topic_id") for r in results],
        "benchmarks": {b.id: {"survey": b.survey.title, "built_at": b.built_at} for b in benches},
        "status": "ok" if ok == len(results) else ("partial" if ok else "error"),
        "results": results,
        "aggregates": aggregate(results),
        "cost": merge_usage(results),
        "duration_s": round(duration_s, 1),
    }
