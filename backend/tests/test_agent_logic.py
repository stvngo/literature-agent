"""Tests for the pure-logic parts of the pipeline (no LLM or network)."""

from app.agent.nodes.assemble import compute_depths
from app.agent.nodes.dedup import dedup_papers
from app.agent.nodes.edges import break_cycles, citation_edges, temporal_edges, topic_edges
from app.agent.nodes.root import shortlist
from app.models.schemas import GraphEdge, PaperNode, RawPaper


def node(node_id: str, year: int, keywords=None, **kwargs) -> PaperNode:
    return PaperNode(
        id=node_id,
        title=kwargs.pop("title", f"Paper {node_id}"),
        year=year,
        keywords=keywords or [],
        **kwargs,
    )


# ---------- dedup ----------


def test_dedup_merges_same_paper_across_sources():
    papers = [
        RawPaper(source="arxiv", arxiv_id="2201.11903", title="Chain-of-Thought Prompting", abstract="A"),
        RawPaper(source="semantic_scholar", s2_id="abc", arxiv_id="2201.11903", title="Chain-of-Thought Prompting", citation_count=20000),
    ]
    merged = dedup_papers(papers)
    assert len(merged) == 1
    assert merged[0].abstract == "A"           # kept from arXiv
    assert merged[0].citation_count == 20000   # backfilled from S2
    assert merged[0].s2_id == "abc"


def test_dedup_matches_on_normalized_title():
    papers = [
        RawPaper(source="arxiv", arxiv_id="1", title="Attention Is All You Need"),
        RawPaper(source="web", s2_id="x", title="attention is all you need!"),
    ]
    assert len(dedup_papers(papers)) == 1


def test_dedup_keeps_distinct_papers():
    papers = [
        RawPaper(arxiv_id="1", title="Paper One"),
        RawPaper(arxiv_id="2", title="Paper Two"),
    ]
    assert len(dedup_papers(papers)) == 2


# ---------- edges ----------


def test_citation_edges_point_from_older_to_newer():
    nodes = [node("s2:old", 2017), node("s2:new", 2022)]
    # The 2022 paper cites the 2017 one.
    edges = citation_edges(nodes, {"new": ["old"]})
    assert len(edges) == 1
    assert edges[0].source == "s2:old" and edges[0].target == "s2:new"
    assert edges[0].type == "citation"


def test_topic_edges_split_strong_and_weak_overlap():
    a = node("a", 2019, ["reasoning", "prompting", "llm"])
    b = node("b", 2021, ["reasoning", "prompting", "llm"])  # 3 shared -> topic edge
    c = node("c", 2022, ["reasoning", "prompting"])         # 2 shared -> LLM candidate
    edges, candidates = topic_edges([a, b, c], existing=set())
    assert any(e.type == "topic" for e in edges)
    assert candidates, "pairs with exactly two shared keywords become LLM candidates"


def test_break_cycles_produces_a_dag():
    nodes = [node("a", 2018), node("b", 2019), node("c", 2020)]
    edges = [
        GraphEdge(source="a", target="b", type="citation"),
        GraphEdge(source="b", target="c", type="citation"),
        GraphEdge(source="c", target="a", type="citation"),  # impossible back-edge
    ]
    result = break_cycles(nodes, edges)
    assert len(result) == 2
    assert not any(e.source == "c" and e.target == "a" for e in result)


def test_temporal_edges_connect_isolated_papers():
    a = node("a", 2018, ["graphs"])
    b = node("b", 2019, ["graphs"])
    lonely = node("c", 2021, ["graphs"])
    existing = [GraphEdge(source="a", target="b", type="citation")]
    extra = temporal_edges([a, b, lonely], existing)
    assert len(extra) == 1
    assert extra[0].target == "c" and extra[0].type == "temporal"


# ---------- depth ----------


def test_depth_layers_from_root():
    nodes = [node("root", 2017), node("mid", 2020), node("leaf", 2023)]
    edges = [
        GraphEdge(source="root", target="mid", type="citation"),
        GraphEdge(source="mid", target="leaf", type="citation"),
    ]
    compute_depths(nodes, edges, "root")
    depths = {n.id: n.depth for n in nodes}
    assert depths == {"root": 0, "mid": 1, "leaf": 2}


def test_depth_uses_longest_path():
    nodes = [node("r", 2015), node("a", 2018), node("b", 2020)]
    edges = [
        GraphEdge(source="r", target="a", type="citation"),
        GraphEdge(source="a", target="b", type="citation"),
        GraphEdge(source="r", target="b", type="citation"),  # shortcut
    ]
    compute_depths(nodes, edges, "r")
    assert {n.id: n.depth for n in nodes}["b"] == 2  # longest path wins, not the shortcut


# ---------- root selection ----------


def test_shortlist_prefers_foundational_and_well_cited():
    old_seminal = node("s2:seminal", 2017, citation_count=50000, characterization="foundational")
    recent_niche = node("s2:niche", 2024, citation_count=3, characterization="recent_advance")
    edges = [GraphEdge(source="s2:seminal", target="s2:niche", type="citation")]
    assert shortlist([recent_niche, old_seminal], edges)[0].id == "s2:seminal"
