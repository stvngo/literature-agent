"""Edge post-processing: temporal fallback links and cycle breaking."""

import random

from app.agent.nodes.edges import break_cycles, temporal_edges
from app.models.schemas import GraphEdge, PaperNode


def node(node_id: str, year: int | None, keywords=None, **kwargs) -> PaperNode:
    return PaperNode(
        id=node_id, title=f"Paper {node_id}", year=year, keywords=keywords or [], **kwargs
    )


def edge(source: str, target: str, type: str = "citation", weight: float = 1.0) -> GraphEdge:
    return GraphEdge(source=source, target=target, type=type, weight=weight)


def is_acyclic(nodes: list[PaperNode], edges: list[GraphEdge]) -> bool:
    ids = {n.id for n in nodes} | {e.source for e in edges} | {e.target for e in edges}
    indegree = {i: 0 for i in ids}
    outgoing: dict[str, list[str]] = {}
    for e in edges:
        outgoing.setdefault(e.source, []).append(e.target)
        indegree[e.target] += 1
    queue = [i for i in ids if indegree[i] == 0]
    seen = 0
    while queue:
        current = queue.pop()
        seen += 1
        for t in outgoing.get(current, []):
            indegree[t] -= 1
            if indegree[t] == 0:
                queue.append(t)
    return seen == len(ids)


# ---------- temporal ----------


def test_temporal_edge_requires_a_shared_keyword():
    a = node("a", 2018, ["graphs"])
    b = node("b", 2019, ["graphs"])
    lonely = node("c", 2021, ["chemistry"])
    existing = [edge("a", "b")]
    assert temporal_edges([a, b, lonely], existing) == []


def test_temporal_edge_ignores_unrelated_but_highly_cited_papers():
    famous = node("famous", 2015, ["vision"], citation_count=100_000)
    related = node("related", 2016, ["graphs"], citation_count=3)
    lonely = node("lonely", 2020, ["graphs"])
    extra = temporal_edges([famous, related, lonely], [edge("famous", "related", "topic")])
    assert [(e.source, e.target) for e in extra] == [("related", "lonely")]


def test_temporal_edge_prefers_more_shared_keywords():
    one = node("one", 2015, ["graphs"], citation_count=999)
    two = node("two", 2016, ["graphs", "gnn"], citation_count=1)
    lonely = node("lonely", 2020, ["graphs", "gnn"])
    extra = temporal_edges([one, two, lonely], [edge("one", "two", "topic")])
    assert [(e.source, e.target) for e in extra] == [("two", "lonely")]


def test_temporal_edge_only_links_from_older_papers():
    # `lonely`'s only keyword match is newer, so it stays isolated; `newer`
    # attaches to it instead.
    newer = node("newer", 2024, ["graphs"])
    lonely = node("lonely", 2020, ["graphs"])
    other = node("other", 2010, ["chemistry"])
    extra = temporal_edges([newer, lonely, other], [])
    assert [(e.source, e.target) for e in extra] == [("lonely", "newer")]


# ---------- break_cycles ----------


def test_citation_with_inverted_years_is_kept():
    # A 2019 arXiv preprint cites a paper S2 dates by its 2020 venue year.
    nodes = [node("preprint", 2019), node("venue", 2020)]
    edges = [edge("venue", "preprint")]
    assert break_cycles(nodes, edges) == edges


def test_citation_with_unknown_year_is_kept():
    # Unknown years used to be treated as 9999, which dropped this citation.
    nodes = [node("known", 2020), node("undated", None)]
    for edges in ([edge("undated", "known")], [edge("known", "undated")]):
        assert break_cycles(nodes, edges) == edges


def test_inverted_non_citation_edge_is_dropped():
    nodes = [node("old", 2015), node("new", 2022)]
    edges = [edge("new", "old", "topic", 0.9), edge("old", "new", "similarity", 0.5)]
    result = break_cycles(nodes, edges)
    assert [(e.source, e.target, e.type) for e in result] == [("old", "new", "similarity")]


def test_non_citation_edge_with_an_unknown_year_is_kept():
    nodes = [node("dated", 2022), node("undated", None)]
    edges = [edge("dated", "undated", "topic", 0.7)]
    assert break_cycles(nodes, edges) == edges


def test_citation_two_cycle_loses_exactly_one_edge():
    nodes = [node("a", 2020), node("b", 2021)]
    edges = [edge("b", "a"), edge("a", "b")]
    result = break_cycles(nodes, edges)
    assert len(result) == 1
    # The year-consistent direction wins the tie.
    assert (result[0].source, result[0].target) == ("a", "b")


def test_citation_beats_a_heavier_topic_edge_in_a_cycle():
    nodes = [node("a", 2020), node("b", 2020)]
    edges = [edge("b", "a", "topic", 1.0), edge("a", "b", "citation", 1.0)]
    result = break_cycles(nodes, edges)
    assert [(e.source, e.target, e.type) for e in result] == [("a", "b", "citation")]


def test_heavier_edge_wins_among_non_citations():
    nodes = [node("a", 2020), node("b", 2020), node("c", 2020)]
    edges = [
        edge("a", "b", "topic", 0.9),
        edge("b", "c", "topic", 0.8),
        edge("c", "a", "similarity", 0.4),
    ]
    result = break_cycles(nodes, edges)
    assert len(result) == 2
    assert not any(e.source == "c" and e.target == "a" for e in result)


def test_self_loops_are_dropped_and_order_is_preserved():
    nodes = [node("a", 2018), node("b", 2019), node("c", 2020)]
    edges = [edge("b", "c", "topic", 0.5), edge("a", "a"), edge("a", "b")]
    result = break_cycles(nodes, edges)
    assert [(e.source, e.target) for e in result] == [("b", "c"), ("a", "b")]


def test_property_result_is_always_acyclic_and_keeps_safe_edges():
    rng = random.Random(7)
    types = ["citation", "topic", "similarity", "temporal"]
    for _ in range(300):
        n = rng.randint(1, 25)
        nodes = [
            node(f"n{i}", rng.choice([None, 2015, 2018, 2020, 2022])) for i in range(n)
        ]
        edges = [
            edge(
                rng.choice(nodes).id,
                rng.choice(nodes).id,
                rng.choice(types),
                round(rng.random(), 2),
            )
            for _ in range(rng.randint(0, 60))
        ]
        result = break_cycles(nodes, edges)
        assert is_acyclic(nodes, result)
        assert all(e in edges for e in result)
        # Maximality: every dropped citation would have closed a cycle.
        for e in edges:
            if e.type == "citation" and e.source != e.target and e not in result:
                assert not is_acyclic(nodes, result + [e])
