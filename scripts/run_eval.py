#!/usr/bin/env python3
"""Evaluate graph quality: run the real agent on benchmark topics and score it.

    python scripts/run_eval.py --topics gnn,rag        # real runs (costs money)
    python scripts/run_eval.py                         # every benchmark topic
    python scripts/run_eval.py --from-chat <chat_id> --topics gnn   # score an existing graph (free)
    python scripts/run_eval.py --list                  # show benchmark topics
    python scripts/run_eval.py --rescore <run_id>      # re-score a stored run (free)
    python scripts/run_eval.py --rescore all           # re-score every stored run

Each topic runs in a new chat under the username `eval`, using the current
code and stored settings. Results go to Mongo `eval_runs` (in MONGODB_DB) and
appear on the Evaluation page. A failure on one topic is recorded and the
remaining topics still run.
"""

import argparse
import asyncio
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.db import close_client, get_db  # noqa: E402
from app.eval import store  # noqa: E402
from app.eval.benchmark import list_benchmarks, load_benchmark  # noqa: E402
from app.eval.runner import (  # noqa: E402
    build_run,
    load_run_settings,
    rescore_run,
    run_topic,
    score_existing,
)

HEADLINE = [
    ("canonical_recall", "recall"),
    ("citation_weighted_recall", "weighted recall"),
    ("precision_proxy", "precision"),
    ("layout_consistency", "layout"),
    ("inferred_edge_support", "edge support"),
    ("node_count", "nodes"),
]


def git_info() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
            ).stdout.strip()
        except Exception:
            return ""

    return {
        "sha": run("rev-parse", "HEAD") or None,
        "short_sha": run("rev-parse", "--short", "HEAD") or None,
        "branch": run("rev-parse", "--abbrev-ref", "HEAD") or None,
        "dirty": bool(run("status", "--porcelain", "--untracked-files=no")),
        "subject": run("log", "-1", "--format=%s") or None,
    }


def fmt(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return f"{value:g}" if isinstance(value, (int, float)) else str(value)


def print_result(result: dict) -> None:
    topic = result.get("topic_id") or result.get("chat_id")
    if result["status"] != "ok":
        print(f"  ✗ {topic}: {result.get('error')}")
        return
    metrics = {
        **(result.get("intrinsic") or {}).get("metrics", {}),
        **((result.get("benchmark") or {}).get("metrics", {}) if result.get("benchmark") else {}),
    }
    parts = [f"{label} {fmt(metrics.get(key))}" for key, label in HEADLINE]
    extra = f", ${result.get('cost_usd', 0):.3f}, {fmt(result.get('duration_s'))}s"
    print(f"  ✓ {topic}: " + ", ".join(parts) + extra)


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--topics", help="comma-separated benchmark ids (default: all)")
    parser.add_argument("--from-chat", help="score this chat's graph instead of running the agent")
    parser.add_argument("--version", type=int, help="with --from-chat: graph version (default latest)")
    parser.add_argument("--note", help="free-text note stored with the run")
    parser.add_argument("--no-save", action="store_true", help="print results without storing them")
    parser.add_argument("--list", action="store_true", help="list benchmark topics and exit")
    parser.add_argument(
        "--rescore",
        metavar="RUN_ID",
        help="re-score a stored run's graphs with the current metrics and benchmarks "
        "(no model calls); 'all' rescores every stored run",
    )
    parser.add_argument("--json", action="store_true", help="print the full run document as JSON")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    if args.list:
        for bench in list_benchmarks():
            print(f"{bench.id:16} {bench.survey.title[:60]} ({bench.survey.year}) — “{bench.prompt}”")
        return 0

    if args.rescore:
        db = get_db()
        if args.rescore == "all":
            ids = [r["id"] for r in await store.list_runs(db)]
        else:
            ids = [args.rescore]
        for run_id in ids:
            old = await store.get_run(db, run_id)
            if not old:
                print(f"✗ no eval run {run_id}")
                continue
            new = await rescore_run(db, old)
            print(f"Rescored {run_id} (metrics v{old.get('metrics_version')} → v{new['metrics_version']})")
            for result in new["results"]:
                print_result(result)
            agg = new["aggregates"]
            print("  means: " + ", ".join(f"{label} {fmt(agg.get(key))}" for key, label in HEADLINE))
            if not args.no_save:
                await store.replace_run(db, new)
        await close_client()
        return 0

    if args.topics:
        benches = [load_benchmark(t.strip()) for t in args.topics.split(",") if t.strip()]
    elif args.from_chat:
        benches = []
    else:
        benches = list_benchmarks()

    db = get_db()
    settings = await load_run_settings(db)
    git = git_info()
    started = time.monotonic()
    results = []

    if args.from_chat:
        if len(benches) > 1:
            parser.error("--from-chat scores one graph: pass at most one topic")
        bench = benches[0] if benches else None
        print(f"Scoring chat {args.from_chat} against {bench.id if bench else 'no benchmark'}…")
        results.append(await score_existing(db, args.from_chat, args.version, bench))
        print_result(results[-1])
        kind = "score_only"
    else:
        from app.agent.build_graph import get_agent

        agent = get_agent()
        print(
            f"Running {len(benches)} topic(s) on {git['branch']}@{git['short_sha']}"
            f"{' (dirty)' if git['dirty'] else ''} with {settings.get('planner_model')} / "
            f"{settings.get('worker_model')}"
        )
        for bench in benches:
            print(f"· {bench.id}: “{bench.prompt}”")
            results.append(await run_topic(db, bench, settings, agent))
            print_result(results[-1])
        kind = "agent"

    run = build_run(
        kind=kind,
        results=results,
        settings=settings,
        git=git,
        benches=benches,
        duration_s=time.monotonic() - started,
        note=args.note,
    )
    agg = run["aggregates"]
    print(
        f"\nMeans over {agg['topics_ok']}/{agg['topics_total']} topic(s): "
        + ", ".join(f"{label} {fmt(agg.get(key))}" for key, label in HEADLINE)
        + f"; total cost ${run['cost']['total_usd']:.3f}"
    )
    for line in run["cost"]["untracked"]:
        print(f"  note: {line}")

    if args.json:
        print(json.dumps(run, default=str, indent=1))
    if not args.no_save:
        await store.save_run(db, run)
        print(f"Stored eval run {run['id']} in {db.name}.eval_runs")
    await close_client()
    return 0 if run["status"] != "error" else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
