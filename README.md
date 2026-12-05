# Literature Agent

An AI research assistant that turns a topic, question, or abstract into a **directed knowledge graph of papers,** showing what's foundational, what builds on what, and where to start reading.

Ask for a topic in chat; the agent searches arXiv, Semantic Scholar, and the web,
scores and summarises what it finds, builds citation/similarity/topic edges, picks
a starting paper, and renders the result as an interactive graph. Follow-up
messages expand, refocus, or rebuild the graph, and every change is saved as a new
version.

## Stack

| Layer | Stack | Notes |
| --- | --- | --- |
| **Agent** | ![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=flat-square&logo=langgraph&logoColor=white) ![Claude](https://img.shields.io/badge/Claude-D97757?style=flat-square&logo=claude&logoColor=white) | `claude-opus-5` plans and writes; `claude-haiku-4-5` does the high-volume work |
| **Backend** | ![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white) ![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=flat-square&logo=pydantic&logoColor=white) ![MongoDB](https://img.shields.io/badge/MongoDB-47A248?style=flat-square&logo=mongodb&logoColor=white) | Motor for async Mongo, SSE for live progress |
| **Frontend** | ![React](https://img.shields.io/badge/React-61DAFB?style=flat-square&logo=react&logoColor=black) ![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=flat-square&logo=typescript&logoColor=white) ![Vite](https://img.shields.io/badge/Vite-646CFF?style=flat-square&logo=vite&logoColor=white) ![three.js](https://img.shields.io/badge/three.js-000000?style=flat-square&logo=threedotjs&logoColor=white) ![D3](https://img.shields.io/badge/D3-F9A03C?style=flat-square&logo=d3&logoColor=black) | `react-force-graph-2d` / `-3d`, Zustand store |
| **Sources** | ![arXiv](https://img.shields.io/badge/arXiv-B31B1B?style=flat-square&logo=arxiv&logoColor=white) ![Semantic Scholar](https://img.shields.io/badge/Semantic%20Scholar-1857B6?style=flat-square&logo=semanticscholar&logoColor=white) | plus Anthropic's server-side web search |
| **Storage** | ![MongoDB](https://img.shields.io/badge/MongoDB-47A248?style=flat-square&logo=mongodb&logoColor=white) ![Cloudflare R2](https://img.shields.io/badge/Cloudflare%20R2-F38020?style=flat-square&logo=cloudflare&logoColor=white) | Mongo for text; a blob store for cached PDFs and figure crops |
| **Dev** | ![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white) ![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white) | MongoDB runs in Docker; 66 tests |

## Architecture

```mermaid
flowchart TB
    ui["React + Vite + TypeScript<br/>chat, filters, versions — Zustand store"]
    render["ForceGraph2D / ForceGraph3D<br/>d3-force · d3-force-3d · three.js"]

    sse["FastAPI — SSE run endpoint<br/>sse-starlette"]
    rest["FastAPI — REST<br/>chats, graphs, settings"]

    lg["LangGraph agent<br/>intent → queries → search → dedup →<br/>rank → enrich → edges → root → assemble"]

    opus["claude-opus-5<br/>intent, root choice, reply"]
    haiku["claude-haiku-4-5<br/>queries, ranking, enrichment"]
    arxiv["arXiv API<br/>primary discovery"]
    s2["Semantic Scholar<br/>metadata + reference lists"]

    scan["Deep-scan agent (LangGraph)<br/>ensure_pdf → text → figures → report"]
    figs["figures.py<br/>pypdfium2 · pypdf · Pillow"]
    blobs[("Blob store<br/>filesystem · Cloudflare R2")]

    mongo[("MongoDB via Motor<br/>chats · graph_versions · paper_reports")]

    ui -- "user message" --> sse
    sse == "progress, token,<br/>graph_ready, done" ==> ui
    ui -- "GET graph / versions" --> rest

    sse --> lg
    lg -.-> opus
    lg -.-> haiku
    lg -- "search" --> arxiv
    lg -- "resolve + citations" --> s2
    arxiv -. "titles to enrich" .-> s2

    lg -- "save new version" --> mongo
    rest <--> mongo
    ui -- "GraphVersion JSON" --> render

    ui -- "click node → deep scan" --> scan
    scan == "progress, token,<br/>report_ready, done" ==> ui
    scan -- "cache + fetch PDF" --> blobs
    scan --> figs
    figs -- "figure PNGs" --> blobs
    scan -.-> opus
    scan -- "save report" --> mongo
    blobs -- "figure URLs" --> ui
```

A run is one HTTP request: the browser POSTs a message and holds an SSE stream
open while the agent works, so stage updates and reply tokens arrive on the same
connection that started it. Graph data itself never travels over SSE — the stream
sends `graph_ready` with a version number and the browser fetches that version
over REST.

## Quick start

```bash
# 1. Config
cp .env.example .env          # add ANTHROPIC_API_KEY (required for the agent)

# 2. Database
docker compose up -d

# 3. Backend
cd backend
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/uvicorn app.main:app --reload --port 8000

# 4. Frontend (new terminal)
cd frontend && npm install && npm run dev
```

Open [http://localhost:5173](http://localhost:5173), enter any name, and ask for a topic.

**Want to see the UI before setting up an API key?** Seed a real graph built from
live Semantic Scholar data:

```bash
backend/.venv/bin/python scripts/seed_demo_graph.py --username demo
```

Then sign in as `demo`.

## Configuration

All settings are env-overridable (`.env`), and model/limit settings are also
editable at runtime via `GET`/`PUT /api/settings`.


| Variable                             | Default                     | Notes                                                                               |
| ------------------------------------ | --------------------------- | ----------------------------------------------------------------------------------- |
| `ANTHROPIC_API_KEY`                  | —                           | **Required** for agent runs                                                         |
| `S2_API_KEY`                         | —                           | Optional. Without it, Semantic Scholar's `/paper/search` is unavailable (see below) |
| `MONGODB_URI`                        | `mongodb://localhost:27017` |                                                                                     |
| `PLANNER_MODEL`                      | `claude-opus-5`             | Intent, root choice, replies                                                        |
| `WORKER_MODEL`                       | `claude-haiku-4-5`          | Query generation, ranking, enrichment, similarity                                   |
| `MAX_NODES_BROAD` / `MAX_NODES_DEEP` | `50` / `25`                 | Graph size cap per mode                                                             |
| `REPORT_MODEL`                       | `claude-opus-5`             | Deep-scan reports                                                                   |
| `BLOB_BACKEND`                       | `local`                     | `local` (under `BLOB_DIR`) or `r2` (needs the `R2_*` settings)                      |


### A note on Semantic Scholar

Its `/paper/search` endpoint returns 429 persistently on the shared
unauthenticated pool, so **arXiv is the primary discovery source**. Semantic
Scholar is still essential — its `/paper/search/match` and `/paper/batch`
endpoints *do* work without a key, and supply citation counts, venues, and the
reference lists that citation edges are built from. Adding a free `S2_API_KEY`
enables S2 search as an extra discovery source and speeds everything up.

## How the agent works

```
analyze_intent ─┬─ chat_only ────────────────────────────► respond
                └─► generate_queries ► search_papers ► dedup_merge
                    ► rank_filter ► enrich_papers ► build_edges
                    ► select_root ► assemble_graph ► respond
```

- **analyze_intent** (opus) decides `build` / `expand` / `partial_update` /
`rebuild` / `chat_only`, and whether this is a broad survey or a deep dive.
- **rank_filter** (haiku, 15 papers per call) scores relevance and cuts to the
node cap — everything downstream only sees survivors, which is what keeps cost
and latency in check.
- **enrich_papers** runs haiku summarisation and Semantic Scholar metadata
lookups concurrently.
- **build_edges** derives citation edges from real reference lists (`B → A` when
A cites B, so foundations point toward newer work), adds topic edges for strong
keyword overlap, spends LLM judgement only on ambiguous pairs, then breaks any
cycles so the layout has a valid DAG.
- **assemble_graph** computes each node's depth as the longest path from the
root, which is what places foundational work at the top.

Progress is streamed over SSE and shown both as a step list in the transcript and
as a live status line in the chat bar.

## Attachments

Attach a paper, your notes, or a figure and the agent grounds the search in it —
paste anything longer than ~1,500 characters and it becomes a `.txt` attachment
rather than filling the composer.

Every file is converted to text **once, at upload**, so the agent pipeline only
ever sees text and a re-run costs nothing extra. PDFs go through pypdf first;
when that yields little or garbled text — scans, two-column layouts, heavy maths
— the PDF is re-read visually by Claude, which also handles figures. Images are
described the same way. The chip on each attachment says which route was taken.

A paper you attach is **pinned**: it is resolved against Semantic Scholar and
bypasses the relevance cut, so the thing you asked the agent to build around
cannot be dropped by scoring.

## Deep scan

The graph answers *what should I read*. Clicking a node and hitting **Deep scan**
answers *what does this paper actually say*: a second agent fetches the PDF,
crops its figures, and writes a 2–3 page condensation with those figures placed
inline — problem, method, results, limitations.

Figures are located **geometrically, with no model call**: the page's vector
drawing objects are clustered and each cluster is named from the nearest
caption. The obvious rule — a figure is the whitespace above its caption — does
not work, because a plot's axis labels and legend are text runs, so there is no
gap. Requiring a caption is also what stops footnote rules from being cropped as
figures.

The report is keyed on the **paper**, not the graph node, so a scan runs once and
is then free in every chat containing that paper — and survives every expand or
rebuild. PDFs and crops go to a blob store (`BLOB_BACKEND=local` by default,
`r2` for Cloudflare R2); only the storage key is kept in Mongo. Cached PDFs are
read server-side and are never addressable from the browser.

```bash
python scripts/scan_preview.py paper.pdf              # full scan, no HTTP (~$0.14)
python scripts/scan_preview.py paper.pdf --no-model   # figures + text only, free
```

## Evaluation

How good is a graph, and did a pipeline change make it better? `backend/app/eval/`
measures it two ways:

- **Intrinsic** (any graph, no ground truth): layout consistency (every edge
  should point down the layout), connectivity and isolated papers, citation-edge
  share, **inferred-edge support** (are topic/similarity/temporal edges backed by
  a citation or a shared reference in Semantic Scholar?), metadata coverage, year
  span and root stats. The **Quality** button in the graph toolbar shows these
  for the version you are viewing, with the problem papers and edges listed.
- **Benchmark** (graph vs. one well-known survey's reference list): recall of the
  30 references most central to the topic (most cited by the survey's *other*
  references, damped so universally famous papers don't dominate),
  centrality-weighted recall, a precision proxy, and whether the root is
  canonical. Nine topics are committed in
  `backend/app/eval/benchmarks/`; read its README for why this is a proxy.

```bash
python scripts/run_eval.py --list                     # benchmark topics
python scripts/run_eval.py --topics gnn,rag           # real agent runs (costs money)
python scripts/run_eval.py --from-chat <chat_id> --topics gnn   # score an existing graph, free
python scripts/build_benchmarks.py --only <id>        # (re)build a benchmark from S2
```

Each run uses the current code, records per-stage time, tokens and an estimated
cost per model, and is stored in Mongo `eval_runs`. The **Evaluation** page
(sidebar) charts runs over time, compares a run with the previous one, drills
into found and missed papers per topic, and explains every metric. Eval chats
belong to the username `eval`, so they never show up in your own chat list.

## Testing

```bash
cd backend && .venv/bin/python -m pytest tests/ -q   # 28 tests, needs MongoDB
python scripts/smoke_test.py                          # end-to-end, needs an API key
python scripts/smoke_test.py --skip-agent             # everything except agent runs

# attachments only (drop the -k to include the API tests, which need MongoDB)
cd backend && .venv/bin/python -m pytest tests/test_attachments.py -q -k "not endpoints and not upload"

# see exactly what the extractor produced for a file
python scripts/extract_preview.py paper.pdf
python scripts/extract_preview.py paper.pdf --raw-pypdf      # why pypdf's output was rejected
python scripts/extract_preview.py paper.pdf --force-vision   # skip pypdf and read it visually
```

`tests/` covers dedup, citation direction, cycle breaking, depth layering, root
selection, attachment extraction including the PDF fallback, the pin-attached-papers
rule, the full pipeline against MongoDB with stubbed models, and the SSE wire
format the frontend parses.

## API


| Method      | Path                                 | Purpose                              |
| ----------- | ------------------------------------ | ------------------------------------ |
| `POST`      | `/api/users/login`                   | Username-only login                  |
| `GET`       | `/api/users/{username}/chats`        | List chats                           |
| `POST`      | `/api/chats`                         | Create chat                          |
| `GET`       | `/api/chats/{id}`                    | Chat with messages                   |
| `DELETE`    | `/api/chats/{id}`                    | Delete chat + all its graph versions |
| `POST`      | `/api/chats/{id}/messages`           | **Agent run** (`text/event-stream`)  |
| `GET`       | `/api/chats/{id}/graph`              | Latest graph                         |
| `GET`       | `/api/chats/{id}/graph/versions`     | Version list                         |
| `GET`       | `/api/chats/{id}/graph/versions/{v}` | A specific version                   |
| `POST`      | `/api/papers/{id}/scan`              | **Deep scan** (`text/event-stream`)  |
| `GET`       | `/api/papers/{id}/report`            | Cached report                        |
| `DELETE`    | `/api/papers/{id}/report`            | Drop it, allowing a re-scan          |
| `GET`       | `/api/blobs/{key}`                   | A figure PNG (local backend)         |
| `POST`      | `/api/chats/{id}/attachments`        | Upload a file (extracted on arrival) |
| `GET`       | `/api/chats/{id}/attachments`        | List attachments                     |
| `DELETE`    | `/api/chats/{id}/attachments/{aid}`  | Remove an attachment                 |
| `GET`/`PUT` | `/api/settings`                      | Model and limit configuration        |
| `GET`       | `/api/eval/metrics`                  | Metric definitions (how each is measured) |
| `GET`       | `/api/eval/runs`, `/api/eval/runs/{id}` | Stored evaluation runs            |
| `GET`       | `/api/chats/{id}/graph/versions/{v}/quality` | Intrinsic quality of one version (cached) |


SSE events: `progress`, `token`, `graph_ready`, `report_ready`, `done`, `error`.

## Not built yet

Still to come: Zotero/BibTeX export, Notion & Slack sharing, per-paper notes
and highlights, the R2 blob backend in production, Neo4j + GraphRAG backing for
the graph, and a settings panel for model choice and planning mode.