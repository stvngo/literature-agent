#!/usr/bin/env python3
"""Build the evaluation benchmark set from well-known surveys' reference lists.

    python scripts/build_benchmarks.py                 # all candidate surveys
    python scripts/build_benchmarks.py --only gnn,rag  # a subset

For each candidate survey (by arXiv id) this resolves the survey in Semantic
Scholar, checks the title is the one we expect, pulls its full reference list,
then fetches each reference's own reference list to count how many of the
survey's other references cite it. It writes
backend/app/eval/benchmarks/<id>.json with the canonical set = the 30
references most central to the topic (see CANONICAL_METHOD in
app/eval/benchmark.py). A survey with fewer than 40 resolvable references is
dropped. Needs no API key; requests are spaced 1.1s apart.

The output is committed so evaluation is reproducible offline.
"""

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.eval.benchmark import (  # noqa: E402
    BENCHMARK_DIR,
    CANONICAL_METHOD,
    CANONICAL_SIZE,
    select_canonical,
)
from app.eval.s2_refs import _headers, request  # noqa: E402
from app.models.schemas import normalize_title  # noqa: E402

MIN_REFERENCES = 40
# /paper/batch accepts 500 ids; reference lists make each item large, so stay
# well under it.
BATCH_SIZE = 200
REF_FIELDS = "paperId,title,year,externalIds,citationCount"

# (topic id, arXiv id, expected title, prompt a user would type)
CANDIDATES: list[tuple[str, str, str, str]] = [
    ("llm", "2303.18223", "A Survey of Large Language Models",
     "Map the literature on large language models"),
    ("gnn", "1812.08434", "Graph Neural Networks: A Review of Methods and Applications",
     "Map the literature on graph neural networks"),
    ("rag", "2312.10997", "Retrieval-Augmented Generation for Large Language Models: A Survey",
     "Map the literature on retrieval-augmented generation for large language models"),
    ("diffusion", "2209.00796", "Diffusion Models: A Comprehensive Survey of Methods and Applications",
     "Map the literature on diffusion models"),
    ("vit", "2012.12556", "A Survey on Vision Transformer",
     "Map the literature on vision transformers"),
    ("federated", "1912.04977", "Advances and Open Problems in Federated Learning",
     "Map the literature on federated learning"),
    ("recsys", "1707.07435", "Deep Learning based Recommender System: A Survey and New Perspectives",
     "Map the literature on deep learning based recommender systems"),
    ("xai", "1910.10045", "Explainable Artificial Intelligence (XAI): Concepts, Taxonomies, Opportunities and Challenges toward Responsible AI",
     "Map the literature on explainable artificial intelligence"),
    ("contrastive_ssl", "2011.00362", "A Survey on Contrastive Self-supervised Learning",
     "Map the literature on contrastive self-supervised learning"),
]


def title_ok(expected: str, actual: str) -> bool:
    a, b = normalize_title(expected), normalize_title(actual)
    if a == b or a in b or b in a:
        return True
    words_a, words_b = set(a.split()), set(b.split())
    return len(words_a & words_b) / max(len(words_a), 1) >= 0.7


def canonical_eligible(ref: dict) -> bool:
    """Filter S2 parsing debris out of the canonical set.

    Reference lists contain mis-parsed entries ("and as an in", "[Et al].") that
    S2 has attached to a highly-cited paper, so they would rank near the top.
    They stay in the full reference list (harmless there) but can't be canonical.
    """
    title = normalize_title(ref.get("title") or "")
    return (
        ref.get("year") is not None
        and len(title) >= 8
        and len(title.split()) >= 2
        and " et al" not in f" {title}"
    )


def record(paper: dict) -> dict:
    ext = paper.get("externalIds") or {}
    return {
        "s2_id": paper.get("paperId"),
        "arxiv_id": ext.get("ArXiv"),
        "doi": ext.get("DOI"),
        "title": (paper.get("title") or "").strip(),
        "year": paper.get("year"),
        "citations": paper.get("citationCount"),
    }


async def fetch_references(client: httpx.AsyncClient, paper_id: str) -> list[dict]:
    refs: list[dict] = []
    offset = 0
    while True:
        page = await request(
            client,
            "GET",
            f"/paper/{paper_id}/references",
            params={"fields": REF_FIELDS, "limit": 1000, "offset": offset},
        )
        for item in page.get("data") or []:
            cited = item.get("citedPaper") or {}
            if cited.get("paperId"):
                refs.append(record(cited))
        if page.get("next") is None:
            return refs
        offset = page["next"]


async def in_set_citations(client: httpx.AsyncClient, ref_ids: list[str]) -> dict[str, int]:
    """For each reference, how many of the *other* references cite it."""
    members = set(ref_ids)
    counts = {pid: 0 for pid in ref_ids}
    for start in range(0, len(ref_ids), BATCH_SIZE):
        chunk = ref_ids[start : start + BATCH_SIZE]
        data = await request(
            client,
            "POST",
            "/paper/batch",
            params={"fields": "paperId,references.paperId"},
            json={"ids": chunk},
        )
        for citing, item in zip(chunk, data or []):
            if not item:
                continue
            cited = {
                r["paperId"] for r in (item.get("references") or []) if r and r.get("paperId")
            }
            for pid in cited & members:
                if pid != citing:
                    counts[pid] += 1
    return counts


async def build_one(client: httpx.AsyncClient, topic: str, arxiv_id: str, expected: str, prompt: str) -> dict | None:
    found = await request(
        client,
        "POST",
        "/paper/batch",
        params={"fields": REF_FIELDS},
        json={"ids": [f"ARXIV:{arxiv_id}"]},
    )
    paper = (found or [None])[0]
    if not paper:
        print(f"  ✗ {topic}: arXiv {arxiv_id} not found in S2")
        return None
    if not title_ok(expected, paper.get("title") or ""):
        print(f"  ✗ {topic}: title mismatch — S2 has “{paper.get('title')}”")
        return None

    refs = await fetch_references(client, paper["paperId"])
    # De-duplicate on S2 id; S2 occasionally lists a reference twice.
    unique = list({r["s2_id"]: r for r in refs}.values())
    if len(unique) < MIN_REFERENCES:
        print(f"  ✗ {topic}: only {len(unique)} resolvable references (< {MIN_REFERENCES})")
        return None

    counts = await in_set_citations(client, [r["s2_id"] for r in unique])
    for ref in unique:
        ref["in_set_citations"] = counts.get(ref["s2_id"], 0)
    eligible = [r for r in unique if canonical_eligible(r)]
    canonical = select_canonical(eligible, counts, CANONICAL_SIZE)
    if len(canonical) < CANONICAL_SIZE:
        print(f"  ✗ {topic}: only {len(canonical)} references are central enough to be canonical")
        return None
    years = [r["year"] for r in unique if r["year"]]
    survey = record(paper)
    survey.pop("citations")
    return {
        "id": topic,
        "prompt": prompt,
        "mode": "broad_survey",
        "survey": survey,
        "cutoff_year": max([*years, paper.get("year") or 0]) or None,
        "reference_ids": [r["s2_id"] for r in unique],
        "references": unique,
        "canonical": canonical,
        "canonical_method": CANONICAL_METHOD,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", help="comma-separated topic ids")
    args = parser.parse_args()
    only = set(args.only.split(",")) if args.only else None

    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    kept = 0
    async with httpx.AsyncClient(timeout=60.0, headers=_headers()) as client:
        for topic, arxiv_id, expected, prompt in CANDIDATES:
            if only and topic not in only:
                continue
            print(f"· {topic} (arXiv {arxiv_id})")
            try:
                bench = await build_one(client, topic, arxiv_id, expected, prompt)
            except Exception as exc:
                print(f"  ✗ {topic}: {exc}")
                continue
            if not bench:
                continue
            path = BENCHMARK_DIR / f"{topic}.json"
            path.write_text(json.dumps(bench, indent=1, ensure_ascii=False) + "\n")
            kept += 1
            print(
                f"  ✓ {bench['survey']['title'][:70]} ({bench['survey']['year']}), "
                f"{len(bench['references'])} refs, cutoff {bench['cutoff_year']} → {path.name}"
            )
    print(f"{kept} benchmark(s) written to {BENCHMARK_DIR}")
    return 0 if kept else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
