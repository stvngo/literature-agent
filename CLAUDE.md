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

`config.py` reads `.env` from both the working directory and its parent, so a
single `.env` at the repo root serves the backend, the scripts, and the tests.
`npm run lint` (oxlint) exits non-zero on warnings alone — see the deliberate
`exhaustive-deps` deviation noted under Frontend graph views before "fixing" any.

## Architecture

### The agent pipeline

`backend/app/agent/build_graph.py` wires a LangGraph `StateGraph` over `AgentState`
(`state.py`); each node is a file in `agent/nodes/`.

```
analyze_intent ─┬─ chat_only ─────────────────────────────► respond
                └─► generate_queries ► search_papers ► dedup_merge
                    ► resolve_metadata ► snowball_citations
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
enrichment 10 papers per call (a paper a batch omits, or a failed batch, is
retried one paper per call), then one call that maps the graph's keywords to a
shared vocabulary, and similarity 20 pairs per call. `rank_filter` cuts to the
node cap *before* enrichment, so downstream stages only ever see survivors.
Preserve that ordering.
Metadata resolution and snowballing run on the *whole* candidate pool before the
cut — they are batch API calls (or cache hits), not per-paper LLM calls — so
ranking can see citation counts, co-citation and embeddings.

`rank_filter` orders by `0.70·relevance + 0.15·log-citations + 0.15·co-citation`
(constants in `rank.py`); `relevance_floor` applies to the LLM relevance alone,
and attached papers stay pinned. Batches are dealt round-robin rather than
sliced, and the prompt scores against fixed anchors, so scores compare across
batches. Broad surveys apply MMR over SPECTER2 embeddings to the cut.

On expand / partial update, `resolve_metadata` drops candidates already in the
graph (by S2 id, arXiv id, DOI or normalised title) so the budget goes to new
papers, and that budget is `min(mode cap, max_nodes_total − kept nodes)`.

`AgentState.embeddings` (node id → SPECTER2 vector) and `AgentState.references`
(S2 paperId → cited S2 paperIds) are pruned by `enrich_papers` to exactly the
final node set, existing nodes included. Embeddings live in state, never on
`PaperNode`, so stored graph versions stay small.

### Paper sources — the important constraint

Semantic Scholar's `/paper/search` returns **429 persistently** on the shared
unauthenticated pool. It is only used when `S2_API_KEY` is set. `/paper/search/match`
and `/paper/batch` *do* work without a key, so:

- **arXiv is the primary discovery source** (reliable, full abstracts, PDF links).
- **OpenAlex** (`clients/openalex.py`) runs the first `openalex_queries` (3)
  generated queries and reaches journal/conference work arXiv misses. No key is
  required, but keyless use shares a ~US$0.10/day budget per IP and is sometimes
  refused under load with a 30-40s `Retry-After`; set `OPENALEX_API_KEY` for a
  budget of your own. Never send a `mailto`. Every failure returns no results.
- **Semantic Scholar supplies metadata, the citation graph and embeddings**,
  all from `/paper/batch` (works keyless, mixes `ARXIV:`/`DOI:`/paperId ids,
  max 500 ids, 10MB response cap — about 20KB per paper with references and the
  768-d `embedding.specter_v2`, so we send 100 per call). `resolve_metadata` goes
  `paper_cache` → one batch → `match_title` only for papers with no id. Do not
  reintroduce per-paper S2 calls: 50 `match_title` calls measured 116s; one
  batch for the same 50 papers took 1.5s.
- `match_title` **verifies the title** (`titles_match`) and returns None for a
  different paper — S2's top hit is often a near-miss that would attach someone
  else's citation count, DOI and references.
- Web search (Anthropic's server-side tool) contributes **titles only**, resolved
  in `resolve_metadata` so it never becomes a metadata source; unverifiable
  titles are dropped.
- `snowball_citations` adds up to `snowball_top_k` papers the candidates cite
  most (at least `max(3, 10%)` of them), with source `"citation"`.

`paper_cache` (Mongo, `_id` = S2 paperId, indexed on `arxiv_id`, `doi`,
`title_norm`) holds metadata, references and embedding; entries older than
`paper_cache_max_age_days` (14) are refetched because citation counts drift.

S2 calls go through a shared 1.1s token bucket. Tighter intervals measurably make
things *slower* — they trigger 429s and backoff.

### Graph semantics

- Citation edges run **`B → A` when A cites B**, so edges point from older
  foundational work toward newer papers. Direction is load-bearing for layout.
  They are matched on `PaperNode.s2_id`, not the `s2:` id prefix, and use the
  reference lists `resolve_metadata` already fetched (paper cache as fallback) —
  `build_edges` makes no S2 call of its own.
- **A node's `id` never changes once it is in a graph.** `_merge_with_existing`
  matches old and new papers on any identity (S2 id, arXiv id, DOI, normalised
  title) and keeps the existing id, because reports are keyed on it. `PaperNode`
  carries optional `s2_id` / `arxiv_id` / `doi`; graphs saved before they
  existed recover them from the id prefix on load.
- `build_edges` builds similarity edges from **SPECTER2 cosine** and spends LLM
  judgement only where cosine is unsure: ≥ `SIM_OUTRIGHT` (0.945) is an edge
  outright, `[SIM_JUDGE_FLOOR, SIM_OUTRIGHT)` (0.92–0.945) goes to the judge
  highest-cosine first (cap 80), below that nothing. SPECTER2 cosines are
  compressed — even cross-topic pairs have a median of 0.84 — so do not "round"
  these thresholds without re-measuring; the calibration data is in `edges.py`.
- Each node gets at most `MAX_SOFT_EDGES_PER_NODE` (4) similarity + topic edges,
  taken strongest first, and no soft edge duplicates a citation pair. Topic
  edges (3+ shared keywords) are only built for pairs where a paper has no
  embedding. Below 50% embedding coverage the old keyword logic runs instead
  (3+ shared → topic edge, exactly 2 → judge candidate).
- Keywords are canonicalised across the whole graph in `enrich_papers` (one
  worker call) so "llm" and "large language models" match; keep them short and
  lowercase — the UI, filters and `temporal_edges` all use them. A proposed
  merge is only applied if `enrich.compatible` accepts it as a lexical variant
  (plural, hyphenation, generic word, acronym): left alone, the worker also
  "normalises" specific methods into their family ("contrastive predictive
  coding" → "contrastive learning"), which manufactures false overlap.
- `break_cycles` guarantees a DAG; the renderers' hierarchical mode requires it.
- `assemble_graph` computes `depth` as the longest path from the root. This is
  what puts foundational papers at the top — do not leave it to the force
  simulation.

### Attachments

`services/extract.py` converts an upload to text **once, at upload time** — the
agent pipeline never sees a file, only text, so a bad file fails where the user
can see it and a re-run costs nothing. PDFs try pypdf first and are quality-gated
on characters-per-page plus a letters-ratio check; anything that fails is re-read
by Claude as a `document` content block (scans, two-column layouts, maths).
Images take the same one-shot vision route. `extract(..., force_vision=True)`
skips the text layer entirely — for a PDF whose text *passes* the gate but is
still wrong (mis-ordered columns, fonts that decode to plausible nonsense).

Two things the transcription call needs and will fail without: a large
`max_tokens` (a 10-page paper needs far more than a chat-sized default, and
running out truncates the transcript mid-sentence), and **streaming** — the SDK
refuses a non-streaming request whose `max_tokens` could exceed its 10-minute
timeout. `truncated` is set from `stop_reason == "max_tokens"` as well as the
storage cap, so a cut-off transcript never looks complete.

Attachment text reaches only `analyze_intent` and `generate_queries`, through
`agent/context.py`, under a per-file and total character budget — injecting it
into the per-paper stages would multiply cost by the node count.

Attached papers are **pinned**: `search.py` identifies them and resolves them via
S2, and `rank_filter` keeps them regardless of score. Pinning matches on
normalised title as well as node id, because dedup can merge a seed with a search
hit and change its id.

Limits worth knowing before changing them: 10 attachments per chat, 25MB per
file, and 100 pages for the visual route (the ceiling for a 200K-context model).
Extracted text is stored on the chat but **never returned by the API** —
`AttachmentMeta.of()` strips it, and a test asserts that.

### The deep-scan agent

A **second, separate agent** (`backend/app/scan/`) writes a per-paper report,
triggered from `PaperPanel`, not from chat:

```
ensure_pdf ─┬─(no PDF)──────────────────────────────► persist
            └─► extract_text ─┬─(no text)──────────► persist
                              └─► extract_figures ► compose_report ► persist
```

It is deliberately not a branch of `analyze_intent`: `routers/agent.py` allows
one run per chat, so a scan would block graph building for minutes; a misroute
is asymmetric (`chat_only` ~$0.01 vs a scan ~$0.14); and the artefacts have
different scopes. Scans take a **per-paper** lock, so different papers scan in
parallel.

Reports are keyed on `paper_id`, **never on a graph node** — nodes are embedded
in each `GraphVersion`, so an expand or rebuild would orphan every report. The
same rule applies to tags and notes when they land.

`services/figures.py` locates figures geometrically, with no model call. The
intuitive rule — "a figure is the whitespace above its caption" — does not work,
because a plot's axis labels and legend are text runs, so there is no gap; it
finds only label-sparse diagrams. What works is clustering the page's *drawing*
objects (`PATH`, `IMAGE`, `SHADING` and **`FORM`** — `\includegraphics` figures
arrive as a single form) and labelling each cluster from the nearest caption.
**A cluster with no caption within ~70pt is discarded**, which is what rejects
footnote rules and inline maths that otherwise produce confident crops of body
text.

In `compose_report`, **every image block must be immediately preceded by a text
block naming it** — content blocks are an ordered sequence with no filenames, so
without this the model describes Figure 3 as Figure 1. The model emits
`[[FIGURE:Figure 2]]` placeholders; `nodes/persist.py::reconcile` drops unknown
ones and appends unreferenced figures, and the frontend substitutes URLs at
render time so a signed URL's expiry never bakes into stored content.

### Blob storage

`services/blob_store.py` is one `Protocol` with two backends, chosen by
`BLOB_BACKEND`: `local` (filesystem, no credentials, so a clean clone runs) and
`r2` (Cloudflare R2 over the S3 API via aioboto3). Only the **key** is stored in
Mongo. R2 needs `region_name="auto"` exactly, and
`request_checksum_calculation="when_required"` — recent botocore attaches CRC32
checksums that R2 rejects with an opaque 400.

**Cached PDFs are never given a URL.** `url_for` is only called for figures, and
`/api/blobs/{key}` serves `.png` only: caching a publisher's PDF is a different
thing from re-serving it.

### Persistence

`users` and `chats` (messages embedded), a `paper_reports` collection keyed on
`paper_id`, plus a **separate `graph_versions`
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
- The `data` memo in `useGraphScene` is keyed on `chat_id` + `version`, **not** on
  `graph`, so the clone is stable across unrelated re-renders. oxlint flags this
  as a missing dependency; adding `graph` re-clones on every identity change and
  restarts the simulation. Leave it.

A tab left open across a Vite dev-server restart cannot load the lazy 3D chunk it
remembers — it fails with "Failed to fetch dynamically imported module" and the
pane would otherwise go blank. `Graph3DBoundary` catches that (and a missing WebGL
context) and offers a reload. A hard refresh is the fix; it does not affect builds,
which serve content-hashed chunks.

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

Zotero/BibTeX export, Notion & Slack sharing, per-paper notes and tags,
Neo4j/GraphRAG backing, and a settings UI (the `/api/settings` endpoint and its
store already exist).

If you build paper tags or a read/unread marker, **do not store them on the graph
node.** Nodes are embedded in each `GraphVersion`, so every expand or rebuild
would silently discard them. Key a separate collection on `(username, paper_id)`
instead; tags then survive re-versioning and follow a paper across chats.
