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
from app.services import graph_store, paper_resolver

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

# What the stubbed S2 batch endpoint knows. The two arXiv papers resolve to S2
# ids "tot" and "react". Every candidate but the seminal paper cites "classic",
# which is not a candidate — so citation snowballing should pull it in.
S2_IDS = ["seminal", "selfcons", "tot", "react", "classic"]
ARXIV_TO_S2 = {"2305.10601": "tot", "2210.03629": "react"}
REFERENCES = {
    "seminal": [],
    "selfcons": ["seminal", "classic"],
    "tot": ["seminal", "selfcons", "classic"],
    "react": ["seminal", "classic"],
    "classic": [],
}
CLASSIC = RawPaper(
    source="semantic_scholar", s2_id="classic", title="Language Models are Few-Shot Learners",
    abstract="Scaling up language models greatly improves few-shot performance.", year=2020,
    venue="NeurIPS", citation_count=40000, authors=["T. Brown"],
)


def _s2_record(s2_id: str):
    from app.clients.semantic_scholar import PaperRecord

    if s2_id == "classic":
        paper = CLASSIC.model_copy()
    else:
        source = next(
            p for p in PAPERS if p.s2_id == s2_id or ARXIV_TO_S2.get(p.arxiv_id or "") == s2_id
        )
        paper = source.model_copy(update={"s2_id": s2_id, "source": "semantic_scholar"})
        if paper.citation_count is None:
            paper.citation_count = 100
    # Distinct, deterministic unit-ish vectors so MMR has something to compare.
    index = S2_IDS.index(s2_id)
    vector = [1.0 if i == index else 0.1 for i in range(len(S2_IDS))]
    return PaperRecord(paper=paper, references=REFERENCES[s2_id], embedding=vector)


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


ENRICHED_TITLES: list[str] = []


def _enrich_fields(title):
    kind = "foundational" if "Chain-of-Thought" in title else "recent_advance"
    # The snowballed scaling paper is older than the root; with the shared
    # keywords it would get a topic edge *into* the root. "LLMs" and "llm" are
    # the same keyword spelled two ways, for the vocabulary pass to merge.
    if "Few-Shot" in title:
        keywords = ["scaling", "few-shot", "pretraining"]
    elif "Tree" in title:
        keywords = ["reasoning", "prompting", "LLMs"]
    else:
        keywords = ["reasoning", "prompting", "llm"]
    return dict(summary=f"A paper about {title}.", keywords=keywords, characterization=kind)


def _enrichment(messages):
    """Per-paper fallback; the batch path normally handles every paper."""
    title = next(
        (l.split("Paper title:")[1].strip() for l in messages[-1].content.split("\n") if "Paper title:" in l),
        "",
    )
    ENRICHED_TITLES.append(title)
    return enrich_node.Enrichment(**_enrich_fields(title))


def _enrichment_batch(messages):
    papers = []
    index = None
    for line in messages[-1].content.split("\n"):
        if line.startswith("[") and line.endswith("]"):
            index = int(line[1:-1])
        elif line.startswith("Paper title:") and index is not None:
            title = line.split("Paper title:")[1].strip()
            ENRICHED_TITLES.append(title)
            papers.append(enrich_node.PaperEnrichment(index=index, **_enrich_fields(title)))
    return enrich_node.EnrichmentBatch(papers=papers)


VOCAB_CALLS: list[str] = []


def _vocabulary(messages):
    text = messages[-1].content
    VOCAB_CALLS.append(text)
    mappings = []
    for line in text.split("\n"):
        if line.startswith("[") and "] llms (" in line:
            mappings.append(enrich_node.KeywordMapping(index=int(line.split("]")[0][1:]), canonical="LLM"))
    return enrich_node.KeywordVocabulary(mappings=mappings)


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
    "EnrichmentBatch": _enrichment_batch,
    "KeywordVocabulary": _vocabulary,
    "PairBatch": _pairs,
    "RootChoice": _root,
}


async def _clear_cache():
    await get_db().paper_cache.delete_many(
        {"$or": [{"_id": {"$in": S2_IDS}}, {"arxiv_id": {"$in": list(ARXIV_TO_S2)}}]}
    )


@pytest.fixture
async def stub_everything(monkeypatch):
    fake = FakeLLM(FACTORIES)
    for module in (intent_node, queries_node, rank_node, enrich_node, edges_node, root_node, respond_node):
        if hasattr(module, "planner_llm"):
            monkeypatch.setattr(module, "planner_llm", lambda *a, **k: fake)
        if hasattr(module, "worker_llm"):
            monkeypatch.setattr(module, "worker_llm", lambda *a, **k: fake)

    async def fake_arxiv_many(queries, max_results=15):
        return [p for p in PAPERS if p.source == "arxiv"]

    async def fake_openalex_many(queries, per_page=15):
        return []

    async def fake_web(topic, queries, model):
        return []

    async def fake_match(title):
        return next((p for p in PAPERS if p.title == title), None)

    async def fake_batch(ids, **kwargs):
        out = []
        for ident in ids:
            s2_id = ARXIV_TO_S2.get(ident.removeprefix("ARXIV:"), ident)
            out.append(_s2_record(s2_id) if s2_id in REFERENCES else None)
        return out

    monkeypatch.setattr(search_node.arxiv_client, "search_many", fake_arxiv_many)
    monkeypatch.setattr(search_node.openalex, "search_many", fake_openalex_many)
    monkeypatch.setattr(search_node, "_web_search_titles", fake_web)
    monkeypatch.setattr(paper_resolver.s2, "match_title", fake_match)
    monkeypatch.setattr(paper_resolver.s2, "fetch_batch", fake_batch)

    async def seeded_search(state, config):
        return {"raw_papers": [p.model_copy() for p in PAPERS]}

    monkeypatch.setattr(build_graph_module, "search_papers", seeded_search)
    build_graph_module.get_agent.cache_clear()
    ENRICHED_TITLES.clear()
    VOCAB_CALLS.clear()
    await _clear_cache()
    yield
    await _clear_cache()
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

        # Every search hit plus the snowballed paper that three of them cite.
        assert len(graph.nodes) == len(PAPERS) + 1
        snowballed = next(n for n in graph.nodes if n.id == "s2:classic")
        assert snowballed.source == "citation"
        # arXiv hits were resolved to S2 before ranking, ids and all.
        assert {"s2:tot", "s2:react"} <= node_ids
        tot = next(n for n in graph.nodes if n.id == "s2:tot")
        assert tot.arxiv_id == "2305.10601" and tot.citation_count == 100
        assert graph.root_id == "s2:seminal"

        # Embeddings and references are exposed in state for the final node set.
        assert set(result["embeddings"]) == node_ids
        assert set(result["references"]) == {n.s2_id for n in graph.nodes}
        assert result["cocitations"]["s2:seminal"] == 3
        assert all("rank_score" in s for s in result["scores"].values())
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
        # Enrichment was batched: every paper went through the batch path once.
        assert sorted(ENRICHED_TITLES) == sorted(n.title for n in graph.nodes)
        # One vocabulary call put "LLMs" and "llm" on the same keyword.
        assert len(VOCAB_CALLS) == 1
        assert tot.keywords == ["reasoning", "prompting", "llm"]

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


async def test_expand_spends_budget_on_new_papers_and_keeps_existing_ids(stub_everything):
    """An expand must not re-enrich papers already in the graph, must keep their
    ids (reports are keyed on them), and must respect max_nodes_total."""
    from app.models.schemas import PaperNode, Relevance

    FACTORIES["IntentDecision"] = lambda _m: intent_node.IntentDecision(
        action="expand", mode="broad_survey", topic="chain-of-thought reasoning"
    )
    db = get_db()
    chat = await graph_store.create_chat(db, "pytest_user", "Expand")
    # A graph saved before identity fields existed: Tree of Thoughts is stored
    # under its arXiv id, with no S2 id anywhere.
    existing = [
        PaperNode(id="s2:seminal", title="Chain-of-Thought Prompting", year=2022,
                  keywords=["reasoning"], relevance=Relevance(score=0.9)),
        PaperNode(id="arxiv:2305.10601", title="Tree of Thoughts", year=2023,
                  keywords=["reasoning"], relevance=Relevance(score=0.9)),
    ]
    try:
        result = await build_graph_module.get_agent().ainvoke(
            AgentState(
                chat_id=chat.id,
                user_message="add more",
                existing_version=1,
                existing_nodes=existing,
                existing_graph_summary="version 1",
            ),
            config={"configurable": {"settings": {"max_nodes_total": 3}}},
        )
        nodes = {n.id: n for n in result["papers"]}

        # Room for exactly one new paper under the total cap.
        assert len(nodes) == 3
        assert {"s2:seminal", "arxiv:2305.10601"} <= set(nodes)
        # The legacy node kept its id but learned its S2 id, so citations reach it.
        assert nodes["arxiv:2305.10601"].s2_id == "tot"
        assert any(
            e.type == "citation" and e.source == "s2:seminal" and e.target == "arxiv:2305.10601"
            for e in result["edges"]
        )
        # Papers already in the graph were never sent for enrichment again.
        assert "Tree of Thoughts" not in ENRICHED_TITLES
        assert "Chain-of-Thought Prompting" not in ENRICHED_TITLES
        assert len(ENRICHED_TITLES) == 1
        # Embeddings cover the final node set, existing nodes included.
        assert set(result["embeddings"]) == set(nodes)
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
