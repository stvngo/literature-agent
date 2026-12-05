"""Embedding-based similarity edges, batched enrichment and the keyword vocabulary.

No API key or network: the worker model is replaced with fakes that answer by
structured-output model name.
"""

import asyncio
import math

import pytest

from app.agent.nodes import edges as edges_node
from app.agent.nodes import enrich as enrich_node
from app.agent.nodes.edges import (
    MAX_SOFT_EDGES_PER_NODE,
    SIM_JUDGE_FLOOR,
    SIM_OUTRIGHT,
    build_edges,
    cosine,
    embedding_edges,
)
from app.agent.state import AgentState
from app.models.schemas import PaperNode, RawPaper

DIM = 16


def node(node_id: str, year: int | None, keywords=None) -> PaperNode:
    return PaperNode(id=node_id, title=f"Paper {node_id}", year=year, keywords=keywords or [])


def basis(i: int) -> list[float]:
    return [1.0 if d == i else 0.0 for d in range(DIM)]


def at_cosine(c: float, axis: int) -> list[float]:
    """A unit vector whose cosine with basis(0) is exactly c."""
    v = [0.0] * DIM
    v[0] = c
    v[axis] = math.sqrt(1 - c * c)
    return v


# ---------- cosine and thresholds ----------


def test_cosine_basics():
    assert cosine([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert cosine(basis(0), basis(1)) == pytest.approx(0.0)
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert cosine(basis(0), at_cosine(0.93, 1)) == pytest.approx(0.93)


def test_thresholds_split_outright_judge_and_nothing():
    a = node("a", 2018)
    high, mid, low = node("high", 2020), node("mid", 2020), node("low", 2020)
    vectors = {
        "a": basis(0),
        "high": at_cosine(SIM_OUTRIGHT + 0.01, 1),
        "mid": at_cosine((SIM_OUTRIGHT + SIM_JUDGE_FLOOR) / 2, 2),
        "low": at_cosine(SIM_JUDGE_FLOOR - 0.01, 3),
    }
    edges, candidates = embedding_edges([a, high, mid, low], vectors, set())

    outright = {(e.source, e.target) for e in edges}
    assert ("a", "high") in outright
    assert all(e.type == "similarity" for e in edges)
    assert ("a", "mid") not in outright and ("a", "low") not in outright
    assert ("a", "mid") in {(x.id, y.id) for x, y in candidates}
    involved = {n.id for pair in candidates for n in pair} | {e.target for e in edges}
    assert "low" not in involved


def test_outright_edge_runs_older_to_newer_with_keyword_note():
    newer = node("new", 2023, ["contrastive learning", "vit", "augmentation"])
    older = node("old", 2019, ["contrastive learning", "augmentation", "resnet"])
    vectors = {"new": basis(0), "old": at_cosine(0.97, 1)}

    # Input order must not matter: the edge always points older -> newer.
    edges, _ = embedding_edges([newer, older], vectors, set())
    assert len(edges) == 1
    edge = edges[0]
    assert (edge.source, edge.target) == ("old", "new")
    assert edge.note == "augmentation, contrastive learning"
    assert 0.1 <= edge.weight <= 1.0

    # Unknown year counts as newest, as everywhere else in edges.py.
    undated = node("undated", None)
    edges, _ = embedding_edges([undated, older], {"undated": basis(0), "old": at_cosine(0.97, 1)}, set())
    assert (edges[0].source, edges[0].target) == ("old", "undated")
    assert edges[0].note is None


def test_candidates_are_oriented_older_to_newer():
    a, b = node("a", 2024), node("b", 2015)
    _, candidates = embedding_edges([a, b], {"a": basis(0), "b": at_cosine(0.93, 1)}, set())
    assert [(x.id, y.id) for x, y in candidates] == [("b", "a")]


def test_citation_pairs_are_not_duplicated():
    a, b = node("a", 2018), node("b", 2020)
    vectors = {"a": basis(0), "b": at_cosine(0.99, 1)}
    for existing in ({("a", "b")}, {("b", "a")}):
        edges, candidates = embedding_edges([a, b], vectors, existing)
        assert edges == [] and candidates == []


# ---------- per-node cap ----------


def test_each_node_keeps_only_its_top_k_neighbours():
    # A hub with eight neighbours, all far above the outright threshold and
    # increasingly distant. Every node accepts at most k soft edges, and the
    # hub keeps exactly its k nearest.
    hub = node("hub", 2015)
    spokes = [node(f"s{i}", 2020) for i in range(1, 9)]
    vectors = {"hub": basis(0)}
    for i, spoke in enumerate(spokes, start=1):
        vectors[spoke.id] = at_cosine(0.999 - i * 0.001, i)

    edges, candidates = embedding_edges([hub, *spokes], vectors, set(), per_node=3)
    degree: dict[str, int] = {}
    for e in edges:
        degree[e.source] = degree.get(e.source, 0) + 1
        degree[e.target] = degree.get(e.target, 0) + 1
    for x, y in candidates:
        degree[x.id] = degree.get(x.id, 0) + 1
        degree[y.id] = degree.get(y.id, 0) + 1
    assert max(degree.values()) <= 3
    hub_neighbours = {e.target for e in edges if e.source == "hub"}
    assert hub_neighbours == {"s1", "s2", "s3"}


def test_default_cap_is_a_handful():
    assert 3 <= MAX_SOFT_EDGES_PER_NODE <= 4


# ---------- judge candidates ----------


def test_judge_candidates_are_ordered_by_cosine_and_capped(monkeypatch):
    monkeypatch.setattr(edges_node, "MAX_SIMILARITY_PAIRS", 3)
    centre = node("c", 2010)
    others = [node(f"o{i}", 2020) for i in range(1, 6)]
    # Shuffled cosines inside the judge band.
    sims = {"o1": 0.925, "o2": 0.940, "o3": 0.930, "o4": 0.935, "o5": 0.921}
    vectors = {"c": basis(0)}
    for i, other in enumerate(others, start=1):
        vectors[other.id] = at_cosine(sims[other.id], i)

    _, candidates = embedding_edges([centre, *others], vectors, set(), per_node=10)
    assert [y.id for _, y in candidates] == ["o2", "o4", "o3"]


async def test_similarity_edges_judges_only_the_first_pairs(monkeypatch):
    """The cap takes the caller's order, so the best pairs are the judged ones."""
    judged_titles: list[str] = []

    class Judge:
        async def ainvoke(self, messages):
            text = messages[-1].content
            judged_titles.extend(l.strip() for l in text.split("\n") if l.strip().startswith("A:"))
            ids = [int(l.split("]")[0][1:]) for l in text.split("\n") if l.startswith("[")]
            return edges_node.PairBatch(
                judgements=[edges_node.PairJudgement(pair_id=i, similar=True) for i in ids]
            )

    class LLM:
        def with_structured_output(self, model):
            return Judge()

    monkeypatch.setattr(edges_node, "worker_llm", lambda *a, **k: LLM())
    monkeypatch.setattr(edges_node, "MAX_SIMILARITY_PAIRS", 2)
    pairs = [(node(f"a{i}", 2010), node(f"b{i}", 2020)) for i in range(4)]
    edges = await edges_node.similarity_edges(pairs, {})
    assert [(e.source, e.target) for e in edges] == [("a0", "b0"), ("a1", "b1")]


# ---------- keyword logic ----------


def test_missing_vector_pairs_fall_back_to_keywords():
    a = node("a", 2018, ["x", "y", "z"])
    b = node("b", 2020, ["x", "y", "z"])  # no vector
    c = node("c", 2021, ["x", "y"])       # no vector
    edges, candidates = embedding_edges([a, b, c], {"a": basis(0)}, set())
    assert [(e.source, e.target, e.type) for e in edges] == [("a", "b", "topic")]
    assert ("a", "c") in {(x.id, y.id) for x, y in candidates}


def _patch_judge(monkeypatch) -> list:
    seen: list = []

    async def fake_similarity_edges(candidates, overrides):
        seen.append(list(candidates))
        return []

    monkeypatch.setattr(edges_node, "similarity_edges", fake_similarity_edges)
    return seen


async def test_build_edges_falls_back_to_keywords_without_embeddings(monkeypatch):
    seen = _patch_judge(monkeypatch)
    a = node("a", 2018, ["x", "y", "z"])
    b = node("b", 2020, ["x", "y", "z"])
    c = node("c", 2021, ["x", "w"])
    d = node("d", 2022, ["x", "w"])
    # One of four nodes has a vector: below the coverage floor.
    state = AgentState(chat_id="t", user_message="m", papers=[a, b, c, d], embeddings={"a": basis(0)})
    result = await build_edges(state, {})
    soft = [e for e in result["edges"] if e.type in ("topic", "similarity")]
    assert [(e.source, e.target, e.type) for e in soft] == [("a", "b", "topic")]
    assert [(x.id, y.id) for x, y in seen[0]] == [("c", "d")]


async def test_build_edges_uses_embeddings_over_keywords(monkeypatch):
    _patch_judge(monkeypatch)
    # Same three keywords, but the vectors say the papers are unrelated: with
    # embeddings available, no topic edge.
    a = node("a", 2018, ["x", "y", "z"])
    b = node("b", 2020, ["x", "y", "z"])
    c = node("c", 2021, ["q"])
    vectors = {"a": basis(0), "b": basis(1), "c": at_cosine(0.99, 2)}
    state = AgentState(chat_id="t", user_message="m", papers=[a, b, c], embeddings=vectors)
    result = await build_edges(state, {})
    soft = {(e.source, e.target, e.type) for e in result["edges"] if e.type in ("topic", "similarity")}
    assert soft == {("a", "c", "similarity")}


# ---------- batched enrichment ----------


class FakeWorker:
    """Answers by structured-output model name and records every call."""

    def __init__(self, handlers):
        self.handlers = handlers
        self.calls: list[str] = []
        self.in_flight = 0
        self.max_in_flight = 0

    def with_structured_output(self, model, **kwargs):
        worker = self

        class Bound:
            async def ainvoke(self, messages, **kw):
                worker.calls.append(model.__name__)
                worker.in_flight += 1
                worker.max_in_flight = max(worker.max_in_flight, worker.in_flight)
                try:
                    await asyncio.sleep(0)
                    return worker.handlers[model.__name__](messages)
                finally:
                    worker.in_flight -= 1

        return Bound()


def _indexed_titles(messages) -> list[tuple[int, str]]:
    out, index = [], None
    for line in messages[-1].content.split("\n"):
        if line.startswith("[") and line.endswith("]"):
            index = int(line[1:-1])
        elif line.startswith("Paper title:") and index is not None:
            out.append((index, line.split(":", 1)[1].strip()))
    return out


def _single(messages):
    title = next(l.split(":", 1)[1].strip() for l in messages[-1].content.split("\n") if l.startswith("Paper title:"))
    return enrich_node.Enrichment(summary=f"single {title}", keywords=["k"], characterization="survey")


def _batch(skip: set[str] = frozenset()):
    def handler(messages):
        return enrich_node.EnrichmentBatch(
            papers=[
                enrich_node.PaperEnrichment(
                    index=i, summary=f"batch {t}", keywords=["k"], characterization="benchmark"
                )
                for i, t in _indexed_titles(messages)
                if t not in skip
            ]
        )

    return handler


def _papers(n: int) -> list[RawPaper]:
    return [RawPaper(arxiv_id=str(i), title=f"T{i}", abstract="abs") for i in range(n)]


async def test_enrichment_is_batched(monkeypatch):
    fake = FakeWorker({"EnrichmentBatch": _batch(), "Enrichment": _single})
    monkeypatch.setattr(enrich_node, "worker_llm", lambda *a, **k: fake)
    papers = _papers(23)
    results = await enrich_node.enrich_all(papers, "topic", {}, concurrency=8)
    assert fake.calls.count("EnrichmentBatch") == 3  # 10 + 10 + 3
    assert "Enrichment" not in fake.calls
    assert [r.summary for r in results] == [f"batch T{i}" for i in range(23)]


async def test_paper_omitted_from_a_batch_is_retried_singly(monkeypatch):
    fake = FakeWorker({"EnrichmentBatch": _batch(skip={"T4"}), "Enrichment": _single})
    monkeypatch.setattr(enrich_node, "worker_llm", lambda *a, **k: fake)
    results = await enrich_node.enrich_all(_papers(12), "topic", {}, concurrency=8)
    assert fake.calls.count("Enrichment") == 1
    assert results[4].summary == "single T4"
    assert all(r.summary == f"batch T{i}" for i, r in enumerate(results) if i != 4)


async def test_failed_batch_falls_back_to_one_call_per_paper(monkeypatch):
    def broken(messages):
        raise RuntimeError("bad tool call")

    fake = FakeWorker({"EnrichmentBatch": broken, "Enrichment": _single})
    monkeypatch.setattr(enrich_node, "worker_llm", lambda *a, **k: fake)
    results = await enrich_node.enrich_all(_papers(5), "topic", {}, concurrency=2)
    assert fake.calls.count("Enrichment") == 5
    assert [r.summary for r in results] == [f"single T{i}" for i in range(5)]
    assert fake.max_in_flight <= 2  # the semaphore still bounds concurrency


async def test_batch_entries_with_foreign_indexes_are_ignored(monkeypatch):
    def wrong_index(messages):
        return enrich_node.EnrichmentBatch(
            papers=[
                enrich_node.PaperEnrichment(index=99, summary="x", keywords=["k"], characterization="survey")
            ]
        )

    fake = FakeWorker({"EnrichmentBatch": wrong_index, "Enrichment": _single})
    monkeypatch.setattr(enrich_node, "worker_llm", lambda *a, **k: fake)
    results = await enrich_node.enrich_all(_papers(2), "topic", {}, concurrency=8)
    assert [r.summary for r in results] == ["single T0", "single T1"]


# ---------- keyword vocabulary ----------


def _vocab_handler(pairs: dict[str, str]):
    def handler(messages):
        mappings = []
        for line in messages[-1].content.split("\n"):
            if not line.startswith("- "):
                continue
            keyword = line[2:].rsplit(" (x", 1)[0]
            if keyword in pairs:
                # Echoed with different case/spacing: still matched.
                echoed = f" {keyword.upper()} " if keyword == "llms" else keyword
                mappings.append(enrich_node.KeywordMapping(keyword=echoed, canonical=pairs[keyword]))
        # A keyword that is not in the vocabulary is ignored.
        mappings.append(enrich_node.KeywordMapping(keyword="not listed", canonical="whatever"))
        return enrich_node.KeywordVocabulary(mappings=mappings)

    return handler


async def test_keywords_are_canonicalised(monkeypatch):
    fake = FakeWorker(
        {
            "KeywordVocabulary": _vocab_handler(
                {
                    "large language models": "LLM",
                    "llms": " llm ",
                    "graph neural networks": "graph neural network",
                    # Too long to be a keyword: ignored, raw keyword kept.
                    "rag": "retrieval augmented generation for knowledge intensive tasks",
                }
            )
        }
    )
    monkeypatch.setattr(enrich_node, "worker_llm", lambda *a, **k: fake)
    nodes = [
        node("a", 2020, ["llm", "large language models", "rag"]),
        node("b", 2021, ["llms", "graph neural networks"]),
        node("c", 2022, ["graph neural network", "rag"]),
    ]
    mapping = await enrich_node.canonical_keywords(nodes, {})
    assert mapping == {
        "large language models": "llm",
        "llms": "llm",
        "graph neural networks": "graph neural network",
    }
    out = enrich_node.apply_vocabulary(nodes, mapping)
    assert out[0].keywords == ["llm", "rag"]  # de-duplicated, order kept
    assert out[1].keywords == ["llm", "graph neural network"]
    assert out[2].keywords == ["graph neural network", "rag"]
    assert fake.calls == ["KeywordVocabulary"]


async def test_vocabulary_failure_keeps_raw_keywords(monkeypatch):
    def broken(messages):
        raise RuntimeError("overloaded")

    fake = FakeWorker({"KeywordVocabulary": broken})
    monkeypatch.setattr(enrich_node, "worker_llm", lambda *a, **k: fake)
    nodes = [node("a", 2020, ["llm", "rag"]), node("b", 2021, ["llms"])]
    mapping = await enrich_node.canonical_keywords(nodes, {})
    assert mapping == {}
    assert enrich_node.apply_vocabulary(nodes, mapping) == nodes


async def test_vocabulary_skipped_for_a_single_keyword(monkeypatch):
    fake = FakeWorker({})
    monkeypatch.setattr(enrich_node, "worker_llm", lambda *a, **k: fake)
    assert await enrich_node.canonical_keywords([node("a", 2020, ["x"])], {}) == {}
    assert fake.calls == []


@pytest.mark.parametrize(
    "keyword, canonical, ok",
    [
        ("vision transformers", "vision transformer", True),
        ("pre-training", "pretraining", True),
        ("self-supervised", "self-supervised learning", True),
        ("infonce loss", "infonce", True),
        ("large language models", "llm", True),
        ("momentum contrast", "moco", True),
        ("rag", "retrieval-augmented generation", True),
        # Broadening a specific method into its family — proposed by a real
        # canonicalisation call — must be refused.
        ("contrastive predictive coding", "contrastive learning", False),
        ("simclrv2", "simclr", False),
        ("unsupervised representation learning", "representation learning", False),
        ("transformer", "attention", False),
    ],
)
def test_canonical_form_must_be_a_lexical_variant(keyword, canonical, ok):
    assert enrich_node.compatible(keyword, canonical) is ok


async def test_vocabulary_refuses_broadening_merges(monkeypatch):
    fake = FakeWorker(
        {
            "KeywordVocabulary": _vocab_handler(
                {"contrastive predictive coding": "contrastive learning", "moco": "momentum contrast"}
            )
        }
    )
    monkeypatch.setattr(enrich_node, "worker_llm", lambda *a, **k: fake)
    nodes = [
        node("a", 2018, ["contrastive predictive coding", "moco"]),
        node("b", 2020, ["contrastive learning", "momentum contrast"]),
    ]
    assert await enrich_node.canonical_keywords(nodes, {}) == {"moco": "momentum contrast"}
