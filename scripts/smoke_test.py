#!/usr/bin/env python3
"""End-to-end smoke test against a running backend.

    python scripts/smoke_test.py [--base-url http://localhost:8000] [--skip-agent]

Exercises: health -> login -> create chat -> agent run (SSE) -> graph assertions
-> follow-up (new version) -> delete (cascade). Pass --skip-agent to check only
the parts that do not require an ANTHROPIC_API_KEY.
"""

import argparse
import json
import sys

import httpx

TOPIC = "chain of thought reasoning in large language models"
FOLLOW_UP = "go deeper on self-consistency and verification"

GREEN, RED, YELLOW, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[0m"
failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> bool:
    mark = f"{GREEN}PASS{RESET}" if condition else f"{RED}FAIL{RESET}"
    print(f"  [{mark}] {label}{f' — {detail}' if detail else ''}")
    if not condition:
        failures.append(label)
    return condition


def run_agent(client: httpx.Client, chat_id: str, message: str) -> dict:
    """POST a message and consume the SSE stream."""
    seen = {"progress": 0, "token": 0, "graph_ready": None, "done": False, "error": None}
    stages: list[str] = []

    with client.stream(
        "POST",
        f"/api/chats/{chat_id}/messages",
        json={"content": message},
        timeout=httpx.Timeout(600.0, read=600.0),
    ) as response:
        if response.status_code != 200:
            response.read()
            seen["error"] = f"HTTP {response.status_code}: {response.text[:300]}"
            return {**seen, "stages": stages}

        event = None
        for raw_line in response.iter_lines():
            line = raw_line.rstrip("\r")
            if not line or line.startswith(":"):
                continue
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                try:
                    payload = json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    continue
                if event == "progress":
                    seen["progress"] += 1
                    label = payload.get("label", "")
                    stages.append(label)
                    print(f"      · {label}")
                elif event == "token":
                    seen["token"] += 1
                elif event == "graph_ready":
                    seen["graph_ready"] = payload.get("version")
                elif event == "done":
                    seen["done"] = True
                elif event == "error":
                    seen["error"] = payload.get("message")
    return {**seen, "stages": stages}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--skip-agent", action="store_true")
    args = parser.parse_args()

    client = httpx.Client(base_url=args.base_url, timeout=30.0)

    print("\n1. Health")
    try:
        health = client.get("/healthz").json()
    except Exception as exc:
        print(f"  {RED}Cannot reach backend at {args.base_url}: {exc}{RESET}")
        print("  Start it with: cd backend && .venv/bin/uvicorn app.main:app --port 8000")
        return 1
    check("backend responds", health.get("status") in ("ok", "degraded"))
    check("mongo connected", health.get("mongo") is True, "docker compose up -d")

    print("\n2. Login and chat CRUD")
    user = client.post("/api/users/login", json={"username": "smoke_user"}).json()
    check("login returns user", user.get("username") == "smoke_user")

    chat = client.post(
        "/api/chats", json={"username": "smoke_user", "title": "Smoke test"}
    ).json()
    chat_id = chat["id"]
    check("chat created", bool(chat_id))

    chats = client.get("/api/users/smoke_user/chats").json()
    check("chat appears in list", any(c["id"] == chat_id for c in chats))
    check(
        "graph 404s before any run",
        client.get(f"/api/chats/{chat_id}/graph").status_code == 404,
    )

    if args.skip_agent:
        print(f"\n{YELLOW}Skipping agent run (--skip-agent).{RESET}")
    else:
        print("\n3. Agent run (this takes 60-120s)")
        result = run_agent(client, chat_id, TOPIC)

        if result["error"]:
            print(f"  {RED}agent error: {result['error']}{RESET}")
            if "ANTHROPIC_API_KEY" in str(result["error"]):
                print(f"  {YELLOW}Set ANTHROPIC_API_KEY in .env and re-run.{RESET}")
            failures.append("agent run")
        else:
            check("progress events streamed", result["progress"] > 0, f"{result['progress']} events")
            check("reply tokens streamed", result["token"] > 0, f"{result['token']} chunks")
            check("graph_ready emitted", result["graph_ready"] == 1)
            check("done emitted", result["done"] is True)

            print("\n4. Graph assertions")
            graph = client.get(f"/api/chats/{chat_id}/graph").json()
            nodes, edges = graph["nodes"], graph["edges"]
            node_ids = {n["id"] for n in nodes}

            check("has papers", len(nodes) >= 10, f"{len(nodes)} nodes")
            check("has edges", len(edges) >= 1, f"{len(edges)} edges")
            check("root node set", graph["root_id"] in node_ids, graph.get("root_id") or "none")
            check("root has a reason", bool(graph["root_reason"]))
            check(
                "every edge connects real nodes",
                all(e["source"] in node_ids and e["target"] in node_ids for e in edges),
            )
            check(
                "at least one citation edge",
                any(e["type"] == "citation" for e in edges),
                f"types: {sorted({e['type'] for e in edges})}",
            )
            check("papers have summaries", all(n["summary"] for n in nodes))
            check("papers have keywords", all(n["keywords"] for n in nodes))
            check(
                "papers carry citation counts",
                sum(1 for n in nodes if n["citation_count"] is not None) >= len(nodes) // 2,
                f"{sum(1 for n in nodes if n['citation_count'] is not None)}/{len(nodes)}",
            )
            check("depths assigned", any(n["depth"] > 0 for n in nodes))
            check("version is 1", graph["version"] == 1)

            print("\n5. Follow-up (graph versioning)")
            follow = run_agent(client, chat_id, FOLLOW_UP)
            if follow["error"]:
                print(f"  {RED}follow-up error: {follow['error']}{RESET}")
                failures.append("follow-up run")
            else:
                versions = client.get(f"/api/chats/{chat_id}/graph/versions").json()
                check("second version created", len(versions) >= 2, f"{len(versions)} versions")
                if len(versions) >= 2:
                    check(
                        "change type is an update",
                        versions[-1]["change_type"] in ("expand", "partial_update", "rebuild"),
                        versions[-1]["change_type"],
                    )
                    v1 = client.get(f"/api/chats/{chat_id}/graph/versions/1").json()
                    check("version 1 still retrievable", v1["version"] == 1)

    print("\n6. Delete cascades")
    check("chat deleted", client.delete(f"/api/chats/{chat_id}").json().get("deleted") is True)
    check("chat gone", client.get(f"/api/chats/{chat_id}").status_code == 404)
    check(
        "graph versions gone",
        client.get(f"/api/chats/{chat_id}/graph/versions").json() == [],
    )

    print()
    if failures:
        print(f"{RED}{len(failures)} check(s) failed:{RESET} " + ", ".join(failures))
        return 1
    print(f"{GREEN}All checks passed.{RESET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
