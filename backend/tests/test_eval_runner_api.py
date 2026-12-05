"""The eval runner (with a stub agent) and the evaluation API.

S2 is stubbed throughout, so these need MongoDB but no network or API key.
API tests are synchronous because TestClient runs the app on its own loop.
"""

import asyncio
from typing import Any, Callable, Coroutine

import pytest
from fastapi.testclient import TestClient

from app import db as db_module
from app.db import get_db
from app.eval import s2_refs, store
from app.eval.benchmark import Benchmark
from app.eval.runner import (
    EVAL_USERNAME,
    aggregate,
    build_run,
    rescore_run,
    run_topic,
    score_existing,
)
from app.eval.s2_refs import ResolvedPaper
from app.main import app
from app.models.schemas import GraphEdge, GraphVersion, PaperNode
from app.services import graph_store


def bench() -> Benchmark:
    canonical = [
        {"s2_id": "root", "title": "The Root Paper Of The Field", "year": 2015, "citations": 900},
        {"s2_id": "kid", "title": "A Follow Up Paper In The Field", "year": 2017, "citations": 100},
    ]
    return Benchmark(
        id="stub",
        prompt="Map the literature on stubs",
        survey={"s2_id": "survey", "title": "A Survey On Stub Things", "year": 2020},
        cutoff_year=2020,
        reference_ids=["root", "kid"],
        references=canonical,
        canonical=canonical,
    )


def stub_graph(chat_id: str, version: int = 1) -> GraphVersion:
    return GraphVersion(
        chat_id=chat_id,
        version=version,
        topic="stubs",
        root_id="s2:root",
        nodes=[
            PaperNode(id="s2:root", title="The Root Paper Of The Field", year=2015, citation_count=900, depth=0),
            PaperNode(id="arxiv:1701.00001", title="Some Other Paper Title", year=2017, citation_count=5, depth=1),
            PaperNode(id="s2:lonely", title="An Isolated Paper Title", year=2018, depth=0),
        ],
        edges=[
            GraphEdge(source="s2:root", target="arxiv:1701.00001", type="topic"),
        ],
    )


async def fake_fetch(nodes):
    return {
        "s2:root": ResolvedPaper(paper_id="root", references={"x"}),
        # arXiv node resolves to the canonical "kid" and cites the root
        "arxiv:1701.00001": ResolvedPaper(paper_id="kid", references={"root"}),
    }


@pytest.fixture
def stub_s2(monkeypatch):
    calls = {"n": 0}

    async def counting(nodes):
        calls["n"] += 1
        return await fake_fetch(nodes)

    monkeypatch.setattr(s2_refs, "fetch_for_nodes", counting)
    return calls


class StubAgent:
    """Mimics LangGraph's astream(stream_mode=["updates", "values"])."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    async def astream(self, state, config=None, stream_mode=None):
        reporter = config["configurable"]["progress"]
        assert config["callbacks"], "the runner must pass a usage tracker"
        await reporter.stage("analyzing", "Analyzing…")
        yield ("updates", {"analyze_intent": {"action": "build"}})
        if self.fail:
            raise RuntimeError("search exploded")
        await graph_store.save_graph_version(get_db(), stub_graph(state.chat_id))
        await reporter.graph_ready(state.chat_id, 1)
        yield ("updates", {"assemble_graph": {"graph_version": 1}})
        yield ("values", {"graph_version": 1, "assistant_reply": "Done.", "action": "build", "mode": "broad_survey"})


async def test_run_topic_scores_and_records(stub_s2):
    db = get_db()
    result = await run_topic(db, bench(), {"planner_model": "p"}, StubAgent())
    try:
        assert result["status"] == "ok", result.get("error")
        assert result["version"] == 1
        assert [n["node"] for n in result["node_timings"]] == ["analyze_intent", "assemble_graph"]
        assert [s["stage"] for s in result["stages"]] == ["analyzing", "graph_ready"]
        m = result["intrinsic"]["metrics"]
        assert m["isolated_nodes"] == 1
        assert m["inferred_edge_support"] == 100.0  # kid cites root
        b = result["benchmark"]["metrics"]
        assert b["canonical_recall"] == 100.0  # arXiv node matched via resolved S2 id
        assert b["root_canonical"] is True
        chat = await graph_store.get_chat(db, result["chat_id"])
        assert chat.username == EVAL_USERNAME
        assert [m.role for m in chat.messages] == ["user", "assistant"]
    finally:
        await graph_store.delete_chat(db, result["chat_id"])


async def test_run_topic_failure_is_recorded_not_raised(stub_s2):
    db = get_db()
    result = await run_topic(db, bench(), {}, StubAgent(fail=True))
    try:
        assert result["status"] == "error"
        assert "search exploded" in result["error"]
        assert result["usage"]["total_usd"] == 0
    finally:
        await graph_store.delete_chat(db, result["chat_id"])


async def test_score_existing_and_aggregate(stub_s2):
    db = get_db()
    chat = await graph_store.create_chat(db, "eval_test", "t")
    await graph_store.save_graph_version(db, stub_graph(chat.id))
    try:
        ok = await score_existing(db, chat.id, None, bench())
        missing = await score_existing(db, "nope", None, None)
        assert ok["status"] == "ok" and ok["cost_usd"] == 0
        assert missing["status"] == "error"
        agg = aggregate([ok, missing])
        assert agg["topics_ok"] == 1 and agg["topics_total"] == 2
        assert agg["canonical_recall"] == 100.0
        assert agg["root_canonical"] == 100.0
        run = build_run(kind="score_only", results=[ok, missing], settings={}, git={}, benches=[bench()], duration_s=1)
        assert run["status"] == "partial"
    finally:
        await graph_store.delete_chat(db, chat.id)


async def test_rescore_keeps_cost_and_timings_and_updates_scores(stub_s2, monkeypatch):
    import app.eval.benchmark as benchmark_module
    from app.eval.definitions import METRICS_VERSION

    db = get_db()
    chat = await graph_store.create_chat(db, "eval_test", "t")
    await graph_store.save_graph_version(db, stub_graph(chat.id))
    try:
        # A stored run from an older metric version whose recall was computed
        # against a benchmark where nothing matched.
        old_result = {
            "topic_id": "stub", "chat_id": chat.id, "version": 1, "status": "ok",
            "cost_usd": 0.4, "duration_s": 200.0, "usage": {"total_usd": 0.4},
            "node_timings": [{"node": "search_papers", "seconds": 80}],
            "benchmark": {"metrics": {"canonical_recall": 0.0}},
        }
        old = build_run(kind="agent", results=[old_result], settings={}, git={}, benches=[], duration_s=200)
        old["metrics_version"] = 1
        # rescore_run imports load_benchmark at call time, so patch the module.
        monkeypatch.setattr(benchmark_module, "load_benchmark", lambda topic_id: bench())

        new = await rescore_run(db, old)
        result = new["results"][0]
        assert result["benchmark"]["metrics"]["canonical_recall"] == 100.0
        assert result["cost_usd"] == 0.4 and result["node_timings"] == old_result["node_timings"]
        assert new["aggregates"]["canonical_recall"] == 100.0
        assert new["aggregates"]["cost_usd"] == old["aggregates"]["cost_usd"]
        assert new["metrics_version"] == METRICS_VERSION
        assert new["rescored_from_metrics_version"] == 1
        assert new["id"] == old["id"]
    finally:
        await graph_store.delete_chat(db, chat.id)


# ---------------- API ----------------


def run_db(operation: Callable[[Any], Coroutine]) -> Any:
    async def wrapper():
        db_module._client = None
        db = db_module.get_db()
        try:
            return await operation(db)
        finally:
            if db_module._client is not None:
                db_module._client.close()
                db_module._client = None

    return asyncio.run(wrapper())


def test_eval_api(stub_s2):
    async def seed(db):
        chat = await graph_store.create_chat(db, "eval_api_test", "t")
        await graph_store.save_graph_version(db, stub_graph(chat.id))
        result = await score_existing(db, chat.id, None, bench())
        run = build_run(kind="score_only", results=[result], settings={}, git={"short_sha": "abc"}, benches=[bench()], duration_s=1)
        await store.save_run(db, run)
        return chat.id, run["id"]

    chat_id, run_id = run_db(seed)
    try:
        with TestClient(app) as client:
            metrics = client.get("/api/eval/metrics").json()
            ids = {m["id"] for m in metrics["metrics"]}
            assert {"layout_consistency", "canonical_recall", "inferred_edge_support"} <= ids
            assert all(m["how"] for m in metrics["metrics"])

            runs = client.get("/api/eval/runs").json()
            summary = next(r for r in runs if r["id"] == run_id)
            assert "results" not in summary
            assert summary["aggregates"]["canonical_recall"] == 100.0

            full = client.get(f"/api/eval/runs/{run_id}").json()
            assert full["results"][0]["benchmark"]["metrics"]["root_canonical"] is True
            assert client.get("/api/eval/runs/nope").status_code == 404

            assert any(b["id"] == "gnn" for b in client.get("/api/eval/benchmarks").json())

            calls_before = stub_s2["n"]
            first = client.get(f"/api/chats/{chat_id}/graph/versions/1/quality").json()
            assert first["cached"] is False
            assert first["metrics"]["isolated_nodes"] == 1
            assert first["problems"]["isolated"][0]["id"] == "s2:lonely"
            assert "resolved_s2" not in first
            second = client.get(f"/api/chats/{chat_id}/graph/versions/1/quality").json()
            assert second["cached"] is True
            assert second["metrics"] == first["metrics"]
            assert stub_s2["n"] == calls_before + 1
            refreshed = client.get(f"/api/chats/{chat_id}/graph/versions/1/quality?refresh=true").json()
            assert refreshed["cached"] is False

            assert client.get(f"/api/chats/{chat_id}/graph/versions/9/quality").status_code == 404
    finally:
        async def cleanup(db):
            await graph_store.delete_chat(db, chat_id)
            await db.eval_runs.delete_one({"_id": run_id})
            await db.graph_quality.delete_many({"chat_id": chat_id})

        run_db(cleanup)


def test_quality_not_cached_when_s2_unreachable(monkeypatch):
    async def broken(nodes):
        raise RuntimeError("429 forever")

    monkeypatch.setattr(s2_refs, "fetch_for_nodes", broken)

    async def seed(db):
        chat = await graph_store.create_chat(db, "eval_api_test", "t")
        await graph_store.save_graph_version(db, stub_graph(chat.id))
        return chat.id

    chat_id = run_db(seed)
    try:
        with TestClient(app) as client:
            body = client.get(f"/api/chats/{chat_id}/graph/versions/1/quality").json()
        assert body["references_status"] == "unavailable"
        assert body["metrics"]["inferred_edge_support"] is None
        assert body["metrics"]["layout_consistency"] is not None
        assert run_db(lambda db: store.get_quality(db, chat_id, 1)) is None
    finally:
        run_db(lambda db: graph_store.delete_chat(db, chat_id))
