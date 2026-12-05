"""Depth layering: longest path from the sources, so every edge points down."""

import random

from app.agent.nodes.assemble import compute_depths
from app.models.schemas import GraphEdge, PaperNode


def _nodes(*ids: str, year: int = 2020) -> list[PaperNode]:
    return [PaperNode(id=i, title=f"Paper {i}", year=year) for i in ids]


def _edges(*pairs: tuple[str, str]) -> list[GraphEdge]:
    return [GraphEdge(source=s, target=t, type="citation") for s, t in pairs]


def _depths(nodes: list[PaperNode]) -> dict[str, int]:
    return {n.id: n.depth for n in nodes}


def test_root_with_predecessors_does_not_reorder_its_descendants():
    """Regression: forcing the root to the front of the queue processed it twice,
    double-decremented its children, and put D (a child of C) above C."""
    nodes = _nodes("F", "X", "S", "C", "D")
    edges = _edges(("F", "X"), ("X", "S"), ("S", "C"), ("C", "D"))
    compute_depths(nodes, edges, "S")
    assert _depths(nodes) == {"F": 0, "X": 1, "S": 2, "C": 3, "D": 4}


def test_root_is_not_forced_to_the_top():
    nodes = _nodes("old", "root", "new")
    compute_depths(nodes, _edges(("old", "root"), ("root", "new")), "root")
    assert _depths(nodes) == {"old": 0, "root": 1, "new": 2}


def test_diamond():
    nodes = _nodes("a", "b", "c", "d")
    edges = _edges(("a", "b"), ("a", "c"), ("b", "d"), ("c", "d"))
    compute_depths(nodes, edges, "a")
    assert _depths(nodes) == {"a": 0, "b": 1, "c": 1, "d": 2}


def test_unbalanced_diamond_uses_the_longest_branch():
    nodes = _nodes("a", "b", "b2", "c", "d")
    edges = _edges(("a", "b"), ("b", "b2"), ("b2", "d"), ("a", "c"), ("c", "d"))
    compute_depths(nodes, edges, "c")
    assert _depths(nodes) == {"a": 0, "b": 1, "b2": 2, "c": 1, "d": 3}


def test_disconnected_components_each_start_at_zero():
    nodes = _nodes("a", "b", "x", "y", "lonely")
    compute_depths(nodes, _edges(("a", "b"), ("x", "y")), None)
    assert _depths(nodes) == {"a": 0, "b": 1, "x": 0, "y": 1, "lonely": 0}


def test_edges_to_unknown_nodes_and_duplicates_are_ignored():
    nodes = _nodes("a", "b")
    edges = _edges(("a", "b"), ("a", "b"), ("ghost", "a"), ("b", "ghost"))
    compute_depths(nodes, edges, "a")
    assert _depths(nodes) == {"a": 0, "b": 1}


def test_residual_cycle_falls_back_without_crashing():
    nodes = [
        PaperNode(id="a", title="A", year=2018),
        PaperNode(id="b", title="B", year=2019),
        PaperNode(id="c", title="C", year=2020),
    ]
    compute_depths(nodes, _edges(("a", "b"), ("b", "c"), ("c", "b")), "a")
    depths = _depths(nodes)
    assert depths["a"] == 0
    assert depths["b"] >= 1 and depths["c"] >= 1


def _random_dag(rng: random.Random) -> tuple[list[PaperNode], list[GraphEdge]]:
    n = rng.randint(1, 40)
    ids = [f"n{i}" for i in range(n)]
    order = ids[:]
    rng.shuffle(order)  # a hidden topological order, unrelated to list order
    density = rng.uniform(0.02, 0.4)
    edges = [
        GraphEdge(source=order[i], target=order[j], type="citation")
        for i in range(n)
        for j in range(i + 1, n)
        if rng.random() < density
    ]
    rng.shuffle(edges)
    return _nodes(*ids), edges


def test_property_every_edge_points_strictly_down():
    rng = random.Random(1234)
    for _ in range(500):
        nodes, edges = _random_dag(rng)
        root = rng.choice(nodes).id
        compute_depths(nodes, edges, root)
        depth = _depths(nodes)
        for edge in edges:
            assert depth[edge.source] < depth[edge.target], (edge, depth)


def test_property_depth_is_the_longest_path():
    rng = random.Random(99)
    for _ in range(200):
        nodes, edges = _random_dag(rng)
        compute_depths(nodes, edges, rng.choice(nodes).id)
        depth = _depths(nodes)
        preds: dict[str, list[str]] = {}
        for e in edges:
            preds.setdefault(e.target, []).append(e.source)
        for node in nodes:
            parents = preds.get(node.id, [])
            expected = max((depth[p] + 1 for p in parents), default=0)
            assert depth[node.id] == expected
