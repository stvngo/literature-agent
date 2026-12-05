"""Intrinsic metrics: properties of a graph version that need no ground truth.

Every function here is pure. Reference lists are passed in (see `s2_refs.py`),
so the metrics are testable with hand-built graphs and no network.

See `definitions.py` for what each metric means; keep the two in step.
"""

from __future__ import annotations

from collections import Counter
from statistics import median
from typing import Any, Iterable, Protocol

from app.eval.definitions import METRICS_VERSION

INFERRED_TYPES = ("topic", "similarity", "temporal")
EDGE_TYPES = ("citation", "topic", "similarity", "temporal")


class RefSource(Protocol):
    paper_id: str
    references: set[str]


def pct(numerator: float, denominator: float) -> float | None:
    if not denominator:
        return None
    return round(100.0 * numerator / denominator, 1)


def _edges_in_graph(graph: Any) -> list[Any]:
    ids = {n.id for n in graph.nodes}
    return [e for e in graph.edges if e.source in ids and e.target in ids and e.source != e.target]


def edge_type_mix(edges: list[Any]) -> dict[str, dict[str, float | int | None]]:
    counts = Counter(e.type for e in edges)
    total = len(edges)
    types = list(EDGE_TYPES) + sorted(t for t in counts if t not in EDGE_TYPES)
    return {t: {"count": counts.get(t, 0), "share": pct(counts.get(t, 0), total)} for t in types}


def layout_violations(graph: Any) -> tuple[float | None, list[dict[str, Any]]]:
    """Share of edges pointing strictly downwards, and the ones that don't."""
    depth = {n.id: n.depth for n in graph.nodes}
    edges = _edges_in_graph(graph)
    bad = [e for e in edges if not depth[e.source] < depth[e.target]]
    titles = {n.id: n.title for n in graph.nodes}
    return pct(len(edges) - len(bad), len(edges)), [
        {
            "source": e.source,
            "target": e.target,
            "type": e.type,
            "source_title": titles[e.source],
            "target_title": titles[e.target],
            "source_depth": depth[e.source],
            "target_depth": depth[e.target],
        }
        for e in bad
    ]


def components(node_ids: Iterable[str], edges: list[Any]) -> list[set[str]]:
    """Undirected connected components, largest first."""
    parent: dict[str, str] = {n: n for n in node_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in edges:
        a, b = find(e.source), find(e.target)
        if a != b:
            parent[a] = b
    groups: dict[str, set[str]] = {}
    for n in parent:
        groups.setdefault(find(n), set()).add(n)
    return sorted(groups.values(), key=len, reverse=True)


def connectivity(graph: Any) -> dict[str, Any]:
    edges = _edges_in_graph(graph)
    ids = [n.id for n in graph.nodes]
    comps = components(ids, edges)
    touched = {e.source for e in edges} | {e.target for e in edges}
    isolated = [{"id": n.id, "title": n.title} for n in graph.nodes if n.id not in touched]
    return {
        "components": len(comps),
        "largest_component_share": pct(len(comps[0]), len(ids)) if comps else None,
        "isolated": isolated,
    }


def edge_support(
    graph: Any, resolved: dict[str, RefSource] | None
) -> dict[str, Any]:
    """Check each inferred edge against S2 reference lists.

    Supported: one endpoint cites the other (per S2, or a citation edge already
    in the graph), or both cite a common paper. Unsupported: both endpoints have
    a reference list and none of that holds. Otherwise: unverifiable.
    """
    edges = _edges_in_graph(graph)
    inferred = [e for e in edges if e.type in INFERRED_TYPES]
    titles = {n.id: n.title for n in graph.nodes}
    cited_pairs = {frozenset((e.source, e.target)) for e in edges if e.type == "citation"}
    resolved = resolved or {}

    via_citation = via_coupling = 0
    unsupported: list[dict[str, Any]] = []
    unverifiable = 0
    for e in inferred:
        a, b = resolved.get(e.source), resolved.get(e.target)
        direct = frozenset((e.source, e.target)) in cited_pairs
        if not direct and a and b:
            direct = b.paper_id in a.references or a.paper_id in b.references
        if direct:
            via_citation += 1
            continue
        if a and b and a.references and b.references:
            if a.references & b.references:
                via_coupling += 1
            else:
                unsupported.append(
                    {
                        "source": e.source,
                        "target": e.target,
                        "type": e.type,
                        "source_title": titles[e.source],
                        "target_title": titles[e.target],
                        "note": getattr(e, "note", None),
                    }
                )
        else:
            unverifiable += 1

    supported = via_citation + via_coupling
    return {
        "inferred": len(inferred),
        "supported": supported,
        "via_citation": via_citation,
        "via_coupling": via_coupling,
        "unsupported": len(unsupported),
        "unverifiable": unverifiable,
        "share": pct(supported, supported + len(unsupported)),
        "unsupported_edges": unsupported,
    }


def metadata_coverage(graph: Any) -> dict[str, float | None]:
    nodes = graph.nodes
    n = len(nodes)
    return {
        "abstract_coverage": pct(sum(1 for p in nodes if (p.abstract or "").strip()), n),
        "citation_count_coverage": pct(sum(1 for p in nodes if p.citation_count is not None), n),
        "year_coverage": pct(sum(1 for p in nodes if p.year is not None), n),
        "pdf_coverage": pct(sum(1 for p in nodes if p.pdf_url), n),
    }


def year_stats(graph: Any) -> dict[str, Any]:
    years = sorted(p.year for p in graph.nodes if p.year is not None)
    if not years:
        return {"min": None, "max": None, "median": None, "span": None}
    return {
        "min": years[0],
        "max": years[-1],
        "median": median(years),
        "span": years[-1] - years[0],
    }


def root_stats(graph: Any) -> dict[str, Any]:
    root = next((n for n in graph.nodes if n.id == graph.root_id), None)
    if root is None:
        return {"id": graph.root_id, "in_graph": False}
    others = [n for n in graph.nodes if n.id != root.id]
    root_cites = root.citation_count or 0
    below = sum(1 for n in others if (n.citation_count or 0) < root_cites)
    return {
        "id": root.id,
        "in_graph": True,
        "title": root.title,
        "year": root.year,
        "citation_count": root.citation_count,
        "citation_percentile": pct(below, len(others)) if others else None,
        "depth": root.depth,
        "characterization": root.characterization,
        "reason": getattr(graph, "root_reason", ""),
    }


def compute_intrinsic(
    graph: Any,
    resolved: dict[str, RefSource] | None = None,
    *,
    references_status: str = "ok",
) -> dict[str, Any]:
    """All intrinsic metrics for one graph version.

    `resolved` maps node id -> its S2 paper id and reference set. Pass None (with
    references_status="unavailable") when S2 could not be reached; edge support
    and reference coverage are then reported as unknown rather than zero.
    """
    edges = _edges_in_graph(graph)
    n = len(graph.nodes)
    mix = edge_type_mix(edges)
    layout_share, violations = layout_violations(graph)
    conn = connectivity(graph)
    support = edge_support(graph, resolved if references_status == "ok" else None)
    coverage = metadata_coverage(graph)
    years = year_stats(graph)
    root = root_stats(graph)

    if references_status == "ok" and resolved is not None:
        with_refs = sum(1 for node in graph.nodes if (r := resolved.get(node.id)) and r.references)
        reference_coverage = pct(with_refs, n)
        support_share = support["share"]
    else:
        reference_coverage = None
        support_share = None

    metrics: dict[str, Any] = {
        "node_count": n,
        "edge_count": len(edges),
        "citation_edge_share": mix["citation"]["share"],
        "layout_consistency": layout_share,
        "largest_component_share": conn["largest_component_share"],
        "isolated_nodes": len(conn["isolated"]),
        "inferred_edge_support": support_share,
        "reference_coverage": reference_coverage,
        **coverage,
        "year_span": years["span"],
        "root_citation_percentile": root.get("citation_percentile"),
        "root_depth": root.get("depth"),
    }

    unsupported_edges = support.pop("unsupported_edges")
    return {
        "metrics_version": METRICS_VERSION,
        "references_status": references_status,
        "metrics": metrics,
        "edge_types": mix,
        "edge_support": support,
        "components": conn["components"],
        "years": years,
        "root": root,
        "problems": {
            "isolated": conn["isolated"],
            "unsupported_edges": unsupported_edges,
            "layout_violations": violations,
        },
    }


async def measure_graph(graph: Any) -> dict[str, Any]:
    """Fetch reference lists live, then compute. Never raises on S2 failure."""
    from app.eval.s2_refs import fetch_for_nodes

    try:
        resolved = await fetch_for_nodes(graph.nodes)
    except Exception as exc:  # network, 429 after retries, bad payload
        result = compute_intrinsic(graph, None, references_status="unavailable")
        result["references_error"] = str(exc)
        return result
    result = compute_intrinsic(graph, resolved)
    # Kept so benchmark matching can use S2 ids learned for arXiv/DOI nodes.
    result["resolved_s2"] = {node_id: r.paper_id for node_id, r in resolved.items()}
    return result
