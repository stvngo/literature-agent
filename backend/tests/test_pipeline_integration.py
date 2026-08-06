"""Runs the whole agent pipeline with stubbed models and stubbed paper sources.

This exercises routing, enrichment, edge building, root selection, depth
computation, persistence and versioning end to end — everything except the
quality of the real model output — so it runs without an ANTHROPIC_API_KEY.
Requires MongoDB (docker compose up -d).
"""

import uuid

import pytest

from app.agent import build_graph as build_graph_module
from app.agent.nodes import edges as edges_node
from app.agent.nodes import enrich as enrich_node
from app.agent.nodes import intent as intent_node
from app.agent.nodes import queries as queries_node
from app.agent.nodes import rank as rank_node
from app.agent.nodes import respond as respond_node
from app.agent.nodes import root as root_node
from app.agent.nodes import search as search_node
from app.agent.state import AgentState
from app.db import get_db
from app.models.schemas import RawPaper
from app.services import graph_store

PAPERS = [
    RawPaper(
        source="semantic_scholar", s2_id="seminal", title="Chain-of-Thought Prompting",
        abstract="We introduce chain-of-thought prompting.", year=2022, date="2022-01-28",
        venue="NeurIPS", citation_count=20000, authors=["J. Wei", "X. Wang"],
        url="https://example.org/cot", pdf_url="https://example.org/cot.pdf",
    ),
    RawPaper(
        source="semantic_scholar", s2_id="selfcons", title="Self-Consistency Improves CoT",
        abstract="Sampling multiple reasoning paths improves accuracy.", year=2022,
        date="2022-03-21", venue="ICLR", citation_count=7000, authors=["X. Wang"],
    ),
    RawPaper(
        source="arxiv", arxiv_id="2305.10601", title="Tree of Thoughts",
        abstract="We generalise chain-of-thought to a search tree.", year=2023,
        date="2023-05-17", venue="arXiv", authors=["S. Yao"],
    ),
    RawPaper(
        source="arxiv", arxiv_id="2210.03629", title="ReAct: Reasoning and Acting",
        abstract="Interleaving reasoning traces with actions.", year=2022,
        date="2022-10-06", venue="ICLR", authors=["S. Yao"],
    ),
]

# "Tree of Thoughts" and "ReAct" both cite the seminal CoT paper.
REFERENCES = {"selfcons": ["seminal"], "tot": ["seminal", "selfcons"]}


class FakeStructured:
    """Stands in for `llm.with_structured_output(Model)`."""

    def __init__(self, factory):
        self.factory = factory

    async def ainvoke(self, messages, **kwargs):
        return self.factory(messages)


class FakeLLM:
    def __init__(self, factories):
        self.factories = factories

    def with_structured_output(self, model, **kwargs):
        return FakeStructured(self.factories[model.__name__])

    async def astream(self, messages, **kwargs):
        for chunk in ("Built ", "your ", "graph."):
            yield _Chunk(chunk)


class _Chunk:
    def __init__(self, text: str) -> None:
        self.content = text

    def text(self) -> str:
        return self.content


def _intent(_messages):
    return intent_node.IntentDecision(
        action="build", mode="broad_survey", topic="chain-of-thought reasoning"
    )


def _queries(_messages):
    return queries_node.QueryPlan(
        arxiv_queries=["chain of thought prompting"], web_queries=["seminal cot papers"]
    )


def _scores(messages):
    text = messages[-1].content
    indexes = [int(line.split("]")[0][1:]) for line in text.split("\n") if line.startswith("[")]
    return rank_node.ScoreBatch(
        scores=[
            rank_node.PaperScore(index=i, relevance=0.9, reason="core to the topic")
            for i in indexes
        ]
    )


def _enrichment(messages):
    title = next(
        (l.split("Paper title:")[1].strip() for l in messages[-1].content.split("\n") if "Paper title:" in l),
        "",
    )
    kind = "foundational" if "Chain-of-Thought" in title else "recent_advance"
    return enrich_node.Enrichment(
        summary=f"A paper about {title}.",
        keywords=["reasoning", "prompting", "llm"],
        characterization=kind,
    )


def _pairs(messages):
    ids = [int(line.split("]")[0][1:]) for line in messages[-1].content.split("\n") if line.startswith("[")]
    return edges_node.PairBatch(
        judgements=[
            edges_node.PairJudgement(pair_id=i, similar=True, weight=0.7, note="shared method")
            for i in ids
        ]
    )


def _root(_messages):
    return root_node.RootChoice(paper_id="s2:seminal", reason="It introduced the idea.")


FACTORIES = {
    "IntentDecision": _intent,
    "QueryPlan": _queries,
    "ScoreBatch": _scores,
    "Enrichment": _enrichment,
    "PairBatch": _pairs,
    "RootChoice": _root,
}


@pytest.fixture
def stub_everything(monkeypatch):
    fake = FakeLLM(FACTORIES)
    for module in (intent_node, queries_node, rank_node, enrich_node, edges_node, root_node, respond_node):
        if hasattr(module, "planner_llm"):
            monkeypatch.setattr(module, "planner_llm", lambda *a, **k: fake)
        if hasattr(module, "worker_llm"):
            monkeypatch.setattr(module, "worker_llm", lambda *a, **k: fake)

    async def fake_arxiv_many(queries, max_results=15):
        return [p for p in PAPERS if p.source == "arxiv"]

    async def fake_web(topic, queries, model):
        return []

    async def fake_match(title):
        return next((p for p in PAPERS if p.title == title), None)

    async def fake_refs(ids):
        mapping = {"seminal": [], "selfcons": ["seminal"]}
        return {i: mapping.get(i, ["seminal"]) for i in ids}

    monkeypatch.setattr(search_node.arxiv_client, "search_many", fake_arxiv_many)
    monkeypatch.setattr(search_node, "_web_search_titles", fake_web)
    monkeypatch.setattr(enrich_node.s2, "match_title", fake_match)
    monkeypatch.setattr(edges_node.s2, "fetch_references", fake_refs)

    async def seeded_search(state, config):
        return {"raw_papers": list(PAPERS)}

    monkeypatch.setattr(build_graph_module, "search_papers", seeded_search)
    build_graph_module.get_agent.cache_clear()
    yield
    build_graph_module.get_agent.cache_clear()


async def test_full_pipeline_builds_and_persists_a_graph(stub_everything):
    db = get_db()
    chat = await graph_store.create_chat(db, "pytest_user", "Pipeline test")

    try:
        result = await build_graph_module.get_agent().ainvoke(
            AgentState(chat_id=chat.id, user_message="chain of thought reasoning")
        )

        assert result["graph_version"] == 1
        assert result["assistant_reply"] == "Built your graph."

        graph = await graph_store.get_latest_graph(db, chat.id)
        assert graph is not None
        node_ids = {n.id for n in graph.nodes}

        assert len(graph.nodes) == len(PAPERS)
        assert graph.root_id == "s2:seminal"
        assert graph.root_reason
        assert graph.stats.node_count == len(graph.nodes)

        # Every edge must reference real nodes, and citations must exist.
        assert all(e.source in node_ids and e.target in node_ids for e in graph.edges)
        assert any(e.type == "citation" for e in graph.edges)

        # Citation edges run older -> newer so foundations sit near the root.
        citation = next(e for e in graph.edges if e.type == "citation")
        source = next(n for n in graph.nodes if n.id == citation.source)
        target = next(n for n in graph.nodes if n.id == citation.target)
        assert (source.year or 0) <= (target.year or 0)

        root = next(n for n in graph.nodes if n.id == graph.root_id)
        assert root.depth == 0
        assert any(n.depth > 0 for n in graph.nodes)
        assert all(n.summary and n.keywords for n in graph.nodes)

        # Metadata survives enrichment.
        assert root.citation_count == 20000
        assert root.characterization == "foundational"
        assert root.pdf_url

        # A second run creates a new version rather than overwriting.
        await build_graph_module.get_agent().ainvoke(
            AgentState(
                chat_id=chat.id,
                user_message="go deeper",
                existing_version=1,
                existing_nodes=graph.nodes,
                existing_edges=graph.edges,
                existing_graph_summary="version 1",
            )
        )
        versions = await graph_store.list_graph_versions(db, chat.id)
        assert [v.version for v in versions] == [1, 2]
        assert await graph_store.get_graph_version(db, chat.id, 1) is not None
    finally:
        await graph_store.delete_chat(db, chat.id)
        assert await graph_store.list_graph_versions(db, chat.id) == []


async def test_chat_only_answers_without_creating_a_version(stub_everything):
    """A question about an existing graph must not rebuild or re-version it."""
    FACTORIES["IntentDecision"] = lambda _m: intent_node.IntentDecision(
        action="chat_only", mode="broad_survey", topic="cot"
    )
    db = get_db()
    chat = await graph_store.create_chat(db, "pytest_user", "Chat only")
    try:
        existing = await _seed_graph(db, chat.id)

        result = await build_graph_module.get_agent().ainvoke(
            AgentState(
                chat_id=chat.id,
                user_message="which should I read first?",
                existing_nodes=existing,
                existing_version=1,
                existing_graph_summary="version 1",
            )
        )

        assert result.get("graph_version") is None
        assert result["assistant_reply"] == "Built your graph."
        versions = await graph_store.list_graph_versions(db, chat.id)
        assert [v.version for v in versions] == [1]
    finally:
        FACTORIES["IntentDecision"] = _intent
        await graph_store.delete_chat(db, chat.id)


async def _seed_graph(db, chat_id):
    from app.models.schemas import GraphStats, GraphVersion, PaperNode

    nodes = [
        PaperNode(
            id="s2:seminal",
            title="Chain-of-Thought Prompting",
            summary="Introduces CoT.",
            keywords=["reasoning"],
        )
    ]
    await graph_store.save_graph_version(
        db,
        GraphVersion(
            chat_id=chat_id,
            version=1,
            topic="cot",
            root_id="s2:seminal",
            nodes=nodes,
            edges=[],
            stats=GraphStats(node_count=1),
        ),
    )
    return nodes
