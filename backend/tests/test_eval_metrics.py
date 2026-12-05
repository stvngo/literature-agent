"""Intrinsic and benchmark metrics on hand-built graphs, plus paper matching."""

from types import SimpleNamespace

import pytest

from app.eval.benchmark import (
    Benchmark,
    centrality_score,
    compute_benchmark,
    list_benchmarks,
    select_canonical,
)
from app.eval.definitions import METRICS, METRICS_BY_ID
from app.eval.ids import PaperIndex, key_from_node, key_from_record, s2_lookup_id
from app.eval.intrinsic import compute_intrinsic
from app.models.schemas import GraphEdge, GraphVersion, PaperNode


def node(id: str, title: str | None = None, **kw) -> PaperNode:
    return PaperNode(id=id, title=title or f"Paper {id} about something long", **kw)


def edge(s: str, t: str, type: str = "citation") -> GraphEdge:
    return GraphEdge(source=s, target=t, type=type)


def graph(nodes, edges, root_id=None) -> GraphVersion:
    return GraphVersion(chat_id="c", version=1, nodes=nodes, edges=edges, root_id=root_id)


def refs(paper_id: str, *cited: str):
    return SimpleNamespace(paper_id=paper_id, references=set(cited))


# ---------------- intrinsic ----------------


def test_counts_and_edge_mix():
    g = graph(
        [node("s2:a", depth=0), node("s2:b", depth=1), node("s2:c", depth=2)],
        [edge("s2:a", "s2:b"), edge("s2:b", "s2:c", "topic"), edge("s2:a", "s2:c", "similarity"),
         edge("s2:a", "s2:missing")],  # dangling edges are ignored
    )
    result = compute_intrinsic(g, {})
    assert result["metrics"]["node_count"] == 3
    assert result["metrics"]["edge_count"] == 3
    mix = result["edge_types"]
    assert mix["citation"] == {"count": 1, "share": 33.3}
    assert mix["topic"]["count"] == 1 and mix["temporal"]["count"] == 0
    assert result["metrics"]["citation_edge_share"] == 33.3


def test_layout_consistency_lists_violations():
    g = graph(
        [node("s2:a", depth=0), node("s2:b", depth=1), node("s2:c", depth=1)],
        [edge("s2:a", "s2:b"), edge("s2:b", "s2:c", "topic"), edge("s2:c", "s2:a", "topic")],
    )
    result = compute_intrinsic(g, {})
    assert result["metrics"]["layout_consistency"] == 33.3
    bad = {(v["source"], v["target"]) for v in result["problems"]["layout_violations"]}
    assert bad == {("s2:b", "s2:c"), ("s2:c", "s2:a")}


def test_layout_consistency_perfect_and_empty():
    g = graph([node("s2:a", depth=0), node("s2:b", depth=1)], [edge("s2:a", "s2:b")])
    assert compute_intrinsic(g, {})["metrics"]["layout_consistency"] == 100.0
    lonely = graph([node("s2:a")], [])
    assert compute_intrinsic(lonely, {})["metrics"]["layout_consistency"] is None


def test_connectivity_and_isolated():
    g = graph(
        [node("s2:a"), node("s2:b"), node("s2:c"), node("s2:d"), node("s2:e")],
        [edge("s2:a", "s2:b"), edge("s2:b", "s2:c"), edge("s2:d", "s2:d")],  # self-loop ignored
    )
    result = compute_intrinsic(g, {})
    assert result["metrics"]["largest_component_share"] == 60.0
    assert result["metrics"]["isolated_nodes"] == 2
    assert {p["id"] for p in result["problems"]["isolated"]} == {"s2:d", "s2:e"}
    assert result["components"] == 3


def test_inferred_edge_support_categories():
    nodes = [node(f"s2:{x}") for x in "abcdefg"]
    edges = [
        edge("s2:a", "s2:b", "topic"),       # b cites a -> supported (citation)
        edge("s2:c", "s2:d", "similarity"),  # c, d both cite z -> supported (coupling)
        edge("s2:e", "s2:f", "temporal"),    # disjoint refs -> unsupported
        edge("s2:a", "s2:g", "topic"),       # g has no reference data -> unverifiable
        edge("s2:e", "s2:c", "topic"),       # already a citation edge in graph -> supported
        edge("s2:e", "s2:c", "citation"),
    ]
    resolved = {
        "s2:a": refs("A", "x"),
        "s2:b": refs("B", "A"),
        "s2:c": refs("C", "z"),
        "s2:d": refs("D", "z", "y"),
        "s2:e": refs("E", "q"),
        "s2:f": refs("F", "r"),
    }
    result = compute_intrinsic(graph(nodes, edges), resolved)
    support = result["edge_support"]
    assert support["inferred"] == 5
    assert support["via_citation"] == 2
    assert support["via_coupling"] == 1
    assert support["unsupported"] == 1
    assert support["unverifiable"] == 1
    # 3 supported out of 4 checkable
    assert result["metrics"]["inferred_edge_support"] == 75.0
    [bad] = result["problems"]["unsupported_edges"]
    assert (bad["source"], bad["target"], bad["type"]) == ("s2:e", "s2:f", "temporal")
    # 6 of 7 nodes have a reference list
    assert result["metrics"]["reference_coverage"] == 85.7


def test_edge_support_unknown_when_references_unavailable():
    g = graph([node("s2:a"), node("s2:b")], [edge("s2:a", "s2:b", "topic")])
    result = compute_intrinsic(g, None, references_status="unavailable")
    assert result["metrics"]["inferred_edge_support"] is None
    assert result["metrics"]["reference_coverage"] is None
    assert result["references_status"] == "unavailable"


def test_metadata_coverage_and_years():
    g = graph(
        [
            node("s2:a", abstract="x", citation_count=3, year=2010, pdf_url="p"),
            node("s2:b", abstract="  ", citation_count=0, year=2020),
            node("s2:c", year=None),
            node("s2:d", abstract="y", year=2015),
        ],
        [],
    )
    m = compute_intrinsic(g, {})["metrics"]
    assert m["abstract_coverage"] == 50.0
    assert m["citation_count_coverage"] == 50.0  # 0 counts as known
    assert m["year_coverage"] == 75.0
    assert m["pdf_coverage"] == 25.0
    assert m["year_span"] == 10


def test_root_stats():
    g = graph(
        [
            node("s2:r", citation_count=500, depth=0, characterization="foundational"),
            node("s2:a", citation_count=100, depth=1),
            node("s2:b", citation_count=900, depth=1),
            node("s2:c", citation_count=None, depth=2),
            node("s2:d", citation_count=500, depth=2),
        ],
        [],
        root_id="s2:r",
    )
    result = compute_intrinsic(g, {})
    # a and c (unknown -> 0) are below; b above; d tied (not below) -> 2/4
    assert result["metrics"]["root_citation_percentile"] == 50.0
    assert result["metrics"]["root_depth"] == 0
    assert result["root"]["characterization"] == "foundational"


def test_root_missing():
    result = compute_intrinsic(graph([node("s2:a")], [], root_id=None), {})
    assert result["root"]["in_graph"] is False
    assert result["metrics"]["root_citation_percentile"] is None


# ---------------- matching ----------------


def test_key_from_node_prefixes_and_optional_fields():
    assert key_from_node(node("s2:ABC")).s2 == "abc"
    assert key_from_node(node("arxiv:2303.18223v2")).arxiv == "2303.18223"
    assert key_from_node(node("doi:10.1145/X.Y")).doi == "10.1145/x.y"
    # arXiv-minted DOIs double as arXiv ids
    assert key_from_node(node("doi:10.48550/arXiv.1706.03762")).arxiv == "1706.03762"
    # Explicit optional fields (newer PaperNode shapes) are used when present
    rich = SimpleNamespace(id="arxiv:1", title="T", s2_id="S2X", arxiv_id="1", doi="10.1/A")
    key = key_from_node(rich)
    assert (key.s2, key.arxiv, key.doi) == ("s2x", "1", "10.1/a")
    assert s2_lookup_id(node("arxiv:1706.03762")) == "ARXIV:1706.03762"
    assert s2_lookup_id(node("doi:10.1/a")) == "DOI:10.1/a"
    assert s2_lookup_id(node("title:something")) is None


def test_index_matches_in_priority_order():
    records = [
        {"s2_id": "aaa", "arxiv_id": None, "doi": None, "title": "Something Else Entirely Here"},
        {"s2_id": "bbb", "arxiv_id": "1706.03762", "doi": "10.5555/X", "title": "Attention Is All You Need"},
        {"s2_id": "ccc", "arxiv_id": None, "doi": "10.1145/3292500", "title": "Deep Graph Library Toolkit"},
    ]
    index = PaperIndex(records)
    assert index.find(key_from_node(node("s2:AAA"))) == 0
    assert index.find(key_from_node(node("arxiv:1706.03762v5"))) == 1
    assert index.find(key_from_node(node("doi:10.1145/3292500"))) == 2
    # title fallback, punctuation and case insensitive
    assert index.find(key_from_node(node("title:x", "Attention is all you need!"))) == 1
    # resolved S2 id (from the reference fetch) matches an arXiv-only node
    assert index.find(key_from_node(node("arxiv:9999.0000", "Unrelated title words"), "ccc")) == 2
    assert index.find(key_from_node(node("s2:zzz", "No match whatsoever in here"))) is None


def test_short_titles_do_not_match():
    index = PaperIndex([{"s2_id": "x", "title": "Deep learning"}])
    assert index.find(key_from_node(node("s2:other", "Deep Learning"))) is None
    assert key_from_record({"title": "Deep learning"}).title == "deep learning"


# ---------------- benchmark ----------------


def make_bench() -> Benchmark:
    canonical = [
        {"s2_id": "c1", "arxiv_id": "1000.0001", "title": "Canonical Paper Number One", "year": 2015, "citations": 600},
        {"s2_id": "c2", "doi": "10.1/c2", "title": "Canonical Paper Number Two", "year": 2016, "citations": 300},
        {"s2_id": "c3", "title": "Canonical Paper Number Three", "year": 2017, "citations": 100},
    ]
    references = canonical + [
        {"s2_id": "r4", "title": "Ordinary Reference Number Four", "year": 2018, "citations": 5},
    ]
    return Benchmark(
        id="t",
        prompt="Map the literature on t",
        survey={"s2_id": "survey", "arxiv_id": "2000.0001", "title": "A Survey of T Things", "year": 2019},
        cutoff_year=2019,
        reference_ids=[r["s2_id"] for r in references],
        references=references,
        canonical=canonical,
    )


def test_benchmark_metrics():
    g = graph(
        [
            node("arxiv:1000.0001", "Paper One Under Different Title", year=2015),  # canonical via arXiv
            node("doi:10.1/C2", "Two", year=2016),                                  # canonical via DOI
            node("s2:r4", year=2018),                                               # cited, not canonical
            node("s2:x1", "Uncited Older Work In The Graph", year=2017),            # eligible, uncited
            node("s2:x2", "Too New For The Survey To Cite", year=2023),             # after cutoff
            node("s2:x3", "Year Unknown Paper Title", year=None),                   # no year
            node("arxiv:2000.0001", "The survey itself", year=2019),                # excluded
        ],
        [],
        root_id="doi:10.1/C2",
    )
    result = compute_benchmark(g, make_bench())
    m = result["metrics"]
    assert m["canonical_recall"] == 66.7
    assert m["citation_weighted_recall"] == 90.0  # (600 + 300) / 1000
    # eligible: 1000.0001, c2, r4, x1 -> 3 cited of 4
    assert m["precision_proxy"] == 75.0
    assert m["root_canonical"] is True
    assert [p["s2_id"] for p in result["missed"]] == ["c3"]
    assert {p["node_id"] for p in result["found"]} == {"arxiv:1000.0001", "doi:10.1/C2"}
    assert [p["id"] for p in result["precision"]["uncited_papers"]] == ["s2:x1"]


def test_weighted_recall_uses_topic_centrality_when_present():
    bench = make_bench()
    for record, in_set in zip(bench.canonical, (10, 30, 60)):
        record.in_set_citations = in_set
    g = graph([node("s2:c3", year=2017)], [], root_id=None)
    m = compute_benchmark(g, bench)["metrics"]
    assert m["canonical_recall"] == 33.3
    # weights are in-set citations, not global citations: 60 / (10 + 30 + 60)
    assert m["citation_weighted_recall"] == 60.0


def _ref(s2_id: str, citations: int) -> dict:
    return {"s2_id": s2_id, "title": f"Reference {s2_id} title words", "year": 2020, "citations": citations}


def test_select_canonical_prefers_topic_landmarks_over_famous_papers():
    # A famous general paper (cited by many refs but by everyone else too) vs
    # topic landmarks cited by slightly fewer refs but far less famous overall.
    references = [_ref("famous", 200_000), _ref("landmark", 8_000), _ref("method", 2_000)]
    references += [_ref(f"filler{i}", 50) for i in range(97)]
    in_set = {"famous": 54, "landmark": 50, "method": 35}
    in_set.update({f"filler{i}": 1 for i in range(97)})
    canonical = select_canonical(references, in_set, size=3)
    # famous: 54 / 200001^0.25 ≈ 2.5; landmark: 50 / 8001^0.25 ≈ 5.3; method ≈ 5.2
    assert [c["s2_id"] for c in canonical] == ["landmark", "method", "famous"]
    assert canonical[0]["in_set_citations"] == 50


def test_select_canonical_applies_minimum_in_set_count():
    # 2% of 300 refs = 6: an obscure paper with 4 in-set citations is excluded
    # however rarely it is cited overall.
    references = [_ref("obscure", 10), _ref("solid", 3_000)] + [_ref(f"f{i}", 5) for i in range(298)]
    in_set = {"obscure": 4, "solid": 6}
    assert [c["s2_id"] for c in select_canonical(references, in_set, size=5)] == ["solid"]


def test_benchmark_uses_resolved_s2_ids():
    g = graph([node("arxiv:5555.5555", "A Title That Matches Nothing", year=2015)], [], root_id=None)
    result = compute_benchmark(g, make_bench(), resolved_s2={"arxiv:5555.5555": "c3"})
    assert result["metrics"]["canonical_recall"] == 33.3
    assert result["metrics"]["root_canonical"] is False


# ---------------- definitions and committed benchmarks ----------------


def test_every_computed_metric_has_a_definition():
    g = graph([node("s2:a", depth=0), node("s2:b", depth=1)], [edge("s2:a", "s2:b")], root_id="s2:a")
    computed = set(compute_intrinsic(g, {})["metrics"]) | set(
        compute_benchmark(g, make_bench())["metrics"]
    )
    assert computed <= set(METRICS_BY_ID)
    assert len({m.id for m in METRICS}) == len(METRICS)
    assert all(m.how and m.good for m in METRICS)


@pytest.mark.parametrize("bench", list_benchmarks(), ids=lambda b: b.id)
def test_committed_benchmarks_are_well_formed(bench: Benchmark):
    assert bench.prompt and bench.survey.s2_id
    assert len(bench.references) >= 40
    assert len(bench.canonical) == 30
    ref_ids = set(bench.reference_ids)
    assert all(c.s2_id in ref_ids for c in bench.canonical)
    # Canonical papers are ordered by topic centrality (see select_canonical).
    assert bench.canonical_method
    assert all(c.in_set_citations is not None for c in bench.canonical)
    scores = [centrality_score(c.in_set_citations, c.citations) for c in bench.canonical]
    assert scores == sorted(scores, reverse=True)
