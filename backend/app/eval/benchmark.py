"""Benchmark metrics: a graph compared against one survey's reference list.

Benchmark files live in `benchmarks/<id>.json` (built by
`scripts/build_benchmarks.py`, committed so evals are reproducible offline).
See `benchmarks/README.md` for why this is a proxy and not ground truth.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.eval.ids import PaperIndex, key_from_node, key_from_record
from app.eval.intrinsic import pct

BENCHMARK_DIR = Path(__file__).parent / "benchmarks"

# ---- Canonical selection ----------------------------------------------------
# A survey's most-cited references are dominated by papers famous across all of
# machine learning (ResNet, "Attention Is All You Need", GPT-3), so ranking by
# global citation count makes the canonical set measure "did the graph include
# famous papers" rather than "did it find this topic's landmarks". Instead a
# reference is scored by how many of the survey's *other* references cite it
# (its centrality inside the topic's own literature), damped by the fourth root
# of its global citation count so universally-cited papers don't crowd out the
# topic's own work. Measured on the RAG and GNN surveys: plain in-set counts
# still admitted GPT-3/T5/LSTM/ResNet near the top; dividing by sqrt(citations)
# over-corrected, promoting obscure papers with 3-4 in-set citations and pushing
# the original RAG paper to 23rd. The fourth root sits between the two.
CANONICAL_SIZE = 30
CANONICAL_METHOD = "in_set_citations / citations^0.25, min in-set max(3, 2% of refs)"
GLOBAL_DAMPING = 0.25
MIN_IN_SET_FRACTION = 0.02
MIN_IN_SET_ABSOLUTE = 3


class PaperRecord(BaseModel):
    s2_id: str | None = None
    arxiv_id: str | None = None
    doi: str | None = None
    title: str = ""
    year: int | None = None
    citations: int | None = None
    # How many of the survey's other references cite this one. Only present in
    # benchmarks built with topic-centrality selection.
    in_set_citations: int | None = None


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
    canonical_method: str | None = None
    built_at: str | None = None


def centrality_score(in_set: int, citations: int | None) -> float:
    return in_set / ((citations or 0) + 1) ** GLOBAL_DAMPING


def select_canonical(
    references: list[dict[str, Any]],
    in_set: dict[str, int],
    size: int = CANONICAL_SIZE,
) -> list[dict[str, Any]]:
    """Pick a topic's landmark papers from a survey's reference list.

    `references` are eligible reference records (with `s2_id` and `citations`);
    `in_set` maps s2_id -> how many of the survey's other references cite it.
    Returns the top `size` records by centrality, each annotated with its
    `in_set_citations`, highest first. See the comment on CANONICAL_METHOD.
    """
    floor = max(MIN_IN_SET_ABSOLUTE, math.ceil(MIN_IN_SET_FRACTION * len(references)))
    scored = []
    for ref in references:
        count = in_set.get(ref["s2_id"], 0)
        if count < floor:
            continue
        scored.append((centrality_score(count, ref.get("citations")), {**ref, "in_set_citations": count}))
    scored.sort(key=lambda pair: (pair[0], pair[1]["in_set_citations"]), reverse=True)
    return [record for _, record in scored[:size]]


def _weight(record: dict[str, Any]) -> float:
    """Weight of a canonical paper in weighted recall: its centrality in the
    topic when known, else (benchmarks built before centrality) its citations."""
    if record.get("in_set_citations") is not None:
        return float(record["in_set_citations"])
    return float(record.get("citations") or 0)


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
    """Recall, centrality-weighted recall, precision proxy and root check.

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

    total_weight = sum(_weight(c) for c in canonical)
    found_weight = sum(_weight(canonical[i]) for i in found_by)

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
            "citation_weighted_recall": pct(found_weight, total_weight),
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
    "centrality_score",
    "compute_benchmark",
    "key_from_record",
    "key_matches",
    "list_benchmarks",
    "load_benchmark",
    "select_canonical",
]
