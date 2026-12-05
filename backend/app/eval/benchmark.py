"""Benchmark metrics: a graph compared against one survey's reference list.

Benchmark files live in `benchmarks/<id>.json` (built by
`scripts/build_benchmarks.py`, committed so evals are reproducible offline).
See `benchmarks/README.md` for why this is a proxy and not ground truth.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.eval.ids import PaperIndex, key_from_node, key_from_record
from app.eval.intrinsic import pct

BENCHMARK_DIR = Path(__file__).parent / "benchmarks"


class PaperRecord(BaseModel):
    s2_id: str | None = None
    arxiv_id: str | None = None
    doi: str | None = None
    title: str = ""
    year: int | None = None
    citations: int | None = None


class Survey(BaseModel):
    s2_id: str
    arxiv_id: str | None = None
    doi: str | None = None
    title: str
    year: int | None = None


class Benchmark(BaseModel):
    id: str
    prompt: str
    mode: str = "broad_survey"
    survey: Survey
    # Latest publication year among the survey's references. Surveys are often
    # revised after their arXiv year, so this, not survey.year, bounds what the
    # survey could have cited.
    cutoff_year: int | None = None
    reference_ids: list[str] = Field(default_factory=list)
    references: list[PaperRecord] = Field(default_factory=list)
    canonical: list[PaperRecord] = Field(default_factory=list)
    built_at: str | None = None


def list_benchmarks() -> list[Benchmark]:
    return [load_benchmark(p.stem) for p in sorted(BENCHMARK_DIR.glob("*.json"))]


def load_benchmark(topic_id: str) -> Benchmark:
    path = BENCHMARK_DIR / f"{topic_id}.json"
    if not path.exists():
        known = ", ".join(p.stem for p in sorted(BENCHMARK_DIR.glob("*.json")))
        raise FileNotFoundError(f"No benchmark '{topic_id}'. Known: {known or 'none'}")
    return Benchmark(**json.loads(path.read_text()))


def _paper(node: Any) -> dict[str, Any]:
    return {"id": node.id, "title": node.title, "year": node.year}


def compute_benchmark(
    graph: Any, bench: Benchmark, resolved_s2: dict[str, str] | None = None
) -> dict[str, Any]:
    """Recall, citation-weighted recall, precision proxy and root check.

    `resolved_s2` maps node id -> S2 paperId for nodes whose own id is an arXiv
    id or DOI (learned from the reference fetch); it lets them match on S2 id.
    """
    resolved_s2 = resolved_s2 or {}
    canonical = [c.model_dump() for c in bench.canonical]
    canon_index = PaperIndex(canonical)
    ref_index = PaperIndex(r.model_dump() for r in bench.references)
    survey_index = PaperIndex([bench.survey.model_dump()])

    keys = {n.id: key_from_node(n, resolved_s2.get(n.id)) for n in graph.nodes}

    # Recall: which canonical papers appear in the graph.
    found_by: dict[int, Any] = {}
    for node in graph.nodes:
        hit = canon_index.find(keys[node.id])
        if hit is not None and hit not in found_by:
            found_by[hit] = node
    found, missed = [], []
    for i, record in enumerate(canonical):
        entry = {**record}
        if i in found_by:
            entry["node_id"] = found_by[i].id
            found.append(entry)
        else:
            missed.append(entry)

    total_cites = sum(c["citations"] or 0 for c in canonical)
    found_cites = sum(canonical[i]["citations"] or 0 for i in found_by)

    # Precision proxy: graph papers the survey could have cited.
    cutoff = bench.cutoff_year or bench.survey.year
    eligible, cited, uncited = [], [], []
    for node in graph.nodes:
        if survey_index.find(keys[node.id]) is not None:
            continue  # the survey cannot cite itself
        if node.year is None or (cutoff is not None and node.year > cutoff):
            continue
        eligible.append(node)
        (cited if ref_index.find(keys[node.id]) is not None else uncited).append(node)

    root = next((n for n in graph.nodes if n.id == graph.root_id), None)
    root_canonical = bool(root) and canon_index.find(keys[root.id]) is not None
    root_in_refs = bool(root) and ref_index.find(keys[root.id]) is not None

    return {
        "topic_id": bench.id,
        "survey": bench.survey.model_dump(),
        "cutoff_year": cutoff,
        "metrics": {
            "canonical_recall": pct(len(found_by), len(canonical)),
            "citation_weighted_recall": pct(found_cites, total_cites),
            "precision_proxy": pct(len(cited), len(eligible)),
            "root_canonical": root_canonical,
        },
        "canonical_total": len(canonical),
        "found": found,
        "missed": missed,
        "precision": {
            "eligible": len(eligible),
            "cited": len(cited),
            "uncited_papers": [_paper(n) for n in uncited],
        },
        "root_in_references": root_in_refs,
    }


def key_matches(node: Any, record: dict[str, Any]) -> bool:
    """Convenience for tests and one-off checks."""
    return PaperIndex([record]).find(key_from_node(node)) is not None


__all__ = [
    "Benchmark",
    "PaperRecord",
    "Survey",
    "compute_benchmark",
    "key_from_record",
    "key_matches",
    "list_benchmarks",
    "load_benchmark",
]
