# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# MongoDB (required for the app and for most tests)
docker compose up -d

# Backend — from backend/
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/uvicorn app.main:app --reload --port 8000

# Frontend — from frontend/
npm install && npm run dev          # http://localhost:5173, proxies /api to :8000
npm run build                       # tsc -b && vite build
npm run lint                        # oxlint

# Tests — from backend/, needs MongoDB running
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m pytest tests/test_agent_logic.py::test_depth_layers_from_root -q   # single test

# End-to-end against a running stack — from repo root
python scripts/smoke_test.py                # needs ANTHROPIC_API_KEY; does two real agent runs (~3 min)
python scripts/smoke_test.py --skip-agent   # everything except agent runs
python scripts/seed_demo_graph.py --username demo   # real graph from live Semantic Scholar, no API key needed
```

**Use `npm run build`, not `npx tsc --noEmit`, as the typecheck of record.** `tsc -b` (project references) catches errors that `--noEmit` misses.

## Architecture

### The agent pipeline

`backend/app/agent/build_graph.py` wires a LangGraph `StateGraph` over `AgentState`
(`state.py`); each node is a file in `agent/nodes/`.

```
analyze_intent ─┬─ chat_only ─────────────────────────────► respond
                └─► generate_queries ► search_papers ► dedup_merge
                    ► rank_filter ► enrich_papers ► build_edges
                    ► select_root ► assemble_graph ► respond
```

`analyze_intent` classifies the turn as `build` / `expand` / `partial_update` /
`rebuild` / `chat_only`, which is what makes follow-ups modify a graph instead of
rebuilding it. `chat_only` skips the entire search pipeline and must not create a
new graph version.

**Model split matters for cost.** The planner (`claude-opus-5`) makes ~3 small
calls per run — intent, root choice, reply. Everything high-volume runs on the
worker (`claude-haiku-4-5`) and is batched: ranking is 15 papers per call,
similarity 20 pairs per call. `rank_filter` cuts to the node cap *before*
enrichment, so downstream stages only ever see survivors. Preserve that ordering.

### Paper sources — the important constraint

Semantic Scholar's `/paper/search` returns **429 persistently** on the shared
unauthenticated pool. It is only used when `S2_API_KEY` is set. `/paper/search/match`
and `/paper/batch` *do* work without a key, so:

- **arXiv is the primary discovery source** (reliable, full abstracts, PDF links).
- **Semantic Scholar supplies metadata and the citation graph** — `match_title`
  backfills citation counts and the S2 id, `fetch_references` (one batch call)
  provides the reference lists that citation edges are built from.
- Web search (Anthropic's server-side tool) contributes **titles only**, resolved
  through S2 so it never becomes a metadata source.

S2 calls go through a shared 1.1s token bucket. Tighter intervals measurably make
things *slower* — they trigger 429s and backoff.

### Graph semantics

- Citation edges run **`B → A` when A cites B**, so edges point from older
  foundational work toward newer papers. Direction is load-bearing for layout.
- `build_edges` spends LLM judgement only where the cheap heuristic is unsure:
  3+ shared keywords becomes a topic edge outright, exactly 2 becomes a
  similarity candidate.
- `break_cycles` guarantees a DAG; the renderers' hierarchical mode requires it.
- `assemble_graph` computes `depth` as the longest path from the root. This is
  what puts foundational papers at the top — do not leave it to the force
  simulation.

### Persistence

`users` and `chats` (messages embedded), plus a **separate `graph_versions`
collection** — a chat accumulating 10+ embedded ~1MB graphs would bloat every
chat read. Each run appends a version with `parent_version` and `change_type`;
deleting a chat cascades to its versions (`services/graph_store.py`).

### Streaming

`POST /api/chats/{id}/messages` returns SSE. A per-run `asyncio.Queue` is injected
via LangGraph's `config.configurable`; `routers/agent.py` drains it while
`ainvoke` runs. Events: `progress`, `token`, `graph_ready`, `done`, `error`.
One run per chat is enforced by an in-memory lock (409 otherwise).

**sse-starlette emits CRLF (`\r\n\r\n`).** Any SSE parser must normalise line
endings before splitting on blank lines — splitting on `\n\n` silently matches
nothing. This applies to `frontend/src/api/agentStream.ts` and to the test/smoke
parsers.

### Frontend graph views

`useGraphScene.ts` is the shared source of truth for both renderers: cloned graph
data, filter matching, node sizing, colours, component anchoring. 2D and 3D must
never diverge on what a paper looks like. Colours live in `palette.ts` and are
never persisted server-side.

Both scenes stay **mounted** once opened and are hidden with CSS (`.layer.hidden`),
never unmounted — remounting races the renderer's start-up (its loop can tick
before the layout exists, throwing inside a `requestAnimationFrame` where no React
error boundary can catch it) and discards the user's camera. The hidden one has
its engine parked via `cooldownTicks={0}`. The 3D view also parks briefly while a
new graph swaps in, for the same reason.

Force tuning that is deliberate, not arbitrary:

- **3D must import forces from `d3-force-3d`, not `d3-force`.** The 2D
  implementations only write `vx`/`vy`; installing one as the charge force leaves
  nothing separating nodes along `z` and the graph silently collapses to a plane.
- Simulations never stop (`cooldownTicks`/`cooldownTime` = `Infinity`,
  `d3AlphaDecay={0}`) and a `createDriftForce` nudges nodes along slow sine waves.
  Running forever alone is not enough — at equilibrium velocities decay to zero
  and the graph freezes.
- `warmupTicks` lays the graph out before first paint so the user never watches
  it settle.
- Disconnected components each get their own anchor (lane in 2D, ring position in
  3D). Without this they tangle in 2D and drift apart without bound in 3D. Lane
  width is derived from a component's busiest depth level, not its node count.
- Above `DENSE_THRESHOLD` nodes, only the ten most-cited papers stay labelled
  until the user zooms in.

### `claude-opus-5` constraints

Sending `temperature` / `top_p` / `top_k` returns a 400. Thinking is on by
default, so budget `max_tokens` for it. No assistant prefill. Handle
`stop_reason == "refusal"`. Streamed chunks carry typed content blocks — extract
`text` blocks only (`nodes/respond.py:_chunk_text`), never stringify raw content,
or thinking blocks leak into the chat.

## Testing notes

`tests/conftest.py` resets the Motor client per test — it binds to the running
event loop, and pytest-asyncio gives each test a fresh one. Tests that drive
FastAPI's `TestClient` must be **synchronous** and do DB work on their own loop
(`test_sse_endpoint.py::run_db`), since `TestClient` runs the app on a separate
loop.

`test_pipeline_integration.py` runs the whole graph against real MongoDB with
stubbed models and stubbed paper sources, so it needs no API key.

## Not built yet

File uploads as agent context, Zotero/BibTeX export, Notion & Slack sharing,
per-paper notes, Neo4j/GraphRAG backing, and a settings UI (the `/api/settings`
endpoint and its store already exist).
