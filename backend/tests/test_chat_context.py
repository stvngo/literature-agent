"""What a chat_only answer is told: root, history, edges and deep-scan reports.

The planner model is stubbed and captures the prompt, so this runs without an
API key. Reports are read from MongoDB, which must be running.
"""

import asyncio
import uuid
from typing import Any, Callable, Coroutine

import pytest
from fastapi.testclient import TestClient

from app import db as db_module
from app.agent.nodes import respond as respond_node
from app.agent.nodes.respond import (
    CHAT_SYSTEM,
    REPORT_CHARS,
    REPORTS_TOTAL_CHARS,
    _edge_digest,
    _history_digest,
    mention_score,
    reports_digest,
)
from app.agent.state import AgentState
from app.db import get_db
from app.main import app
from app.models.schemas import (
    GraphEdge,
    GraphStats,
    GraphVersion,
    PaperNode,
    PaperReport,
)
from app.services import graph_store, report_store


class _Chunk:
    def __init__(self, text: str) -> None:
        self.content = text


class CapturingLLM:
    def __init__(self) -> None:
        self.messages: list = []

    async def astream(self, messages, **kwargs):
        self.messages = messages
        yield _Chunk("Start with the root.")


@pytest.fixture
def llm(monkeypatch) -> CapturingLLM:
    fake = CapturingLLM()
    monkeypatch.setattr(respond_node, "planner_llm", lambda *a, **k: fake)
    return fake


def _papers(prefix: str) -> tuple[list[PaperNode], list[GraphEdge]]:
    cot = PaperNode(
        id=f"s2:{prefix}-cot",
        title="Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
        year=2022, summary="Introduces CoT.", citation_count=20000, depth=0,
    )
    tot = PaperNode(
        id=f"s2:{prefix}-tot",
        title="Tree of Thoughts: Deliberate Problem Solving with Large Language Models",
        year=2023, summary="Search over thoughts.", citation_count=2000, depth=1,
    )
    react = PaperNode(
        id=f"s2:{prefix}-react",
        title="ReAct: Synergizing Reasoning and Acting in Language Models",
        year=2022, summary="Reasoning plus tool use.", citation_count=3000, depth=1,
    )
    unscanned = PaperNode(
        id=f"s2:{prefix}-sc",
        title="Self-Consistency Improves Chain of Thought Reasoning",
        year=2022, summary="Majority vote over samples.", depth=1,
    )
    edges = [
        GraphEdge(source=tot.id, target=react.id, type="similarity", weight=0.4, note="search vs act"),
        GraphEdge(source=cot.id, target=tot.id, type="citation"),
        GraphEdge(source=cot.id, target=react.id, type="topic", weight=0.75, note="reasoning, prompting"),
    ]
    return [cot, tot, react, unscanned], edges


def _report(node: PaperNode, body: str, status: str = "ready") -> PaperReport:
    return PaperReport(paper_id=node.id, title=node.title, status=status, markdown=body)


# ---------- respond() end to end with a stubbed model ----------


async def test_chat_only_prompt_has_root_history_edges_and_reports(llm):
    prefix = uuid.uuid4().hex[:8]
    nodes, edges = _papers(prefix)
    cot, tot, react, unscanned = nodes
    db = get_db()
    await report_store.save_report(
        db, _report(tot, "TOT-REPORT: BFS and DFS over thoughts.\n\n[[FIGURE:Figure 1]]\n\nMore.")
    )
    await report_store.save_report(db, _report(cot, "COT-REPORT: few-shot exemplars with rationales."))
    await report_store.save_report(db, _report(unscanned, "SC-RUNNING", status="running"))
    try:
        state = AgentState(
            chat_id="c",
            user_message="How does Tree of Thoughts differ from where I should start?",
            action="chat_only",
            topic="cot",
            chat_history=[
                {"role": "user", "content": "OLD-QUESTION " + "x" * 2000},
                {"role": "assistant", "content": "OLD-ANSWER about reasoning"},
            ],
            existing_nodes=nodes,
            existing_edges=edges,
            existing_root_id=cot.id,
            existing_root_reason="ROOT-REASON: it introduced the idea",
        )
        result = await respond_node.respond(state, {})

        assert result["assistant_reply"] == "Start with the root."
        system, human = llm.messages
        assert system.content == CHAT_SYSTEM
        prompt = human.content

        # Root and why.
        assert f"START HERE -> {cot.title}" in prompt
        assert "ROOT-REASON: it introduced the idea" in prompt
        # History, truncated.
        assert "User: OLD-QUESTION" in prompt
        assert "Assistant: OLD-ANSWER about reasoning" in prompt
        assert "x" * 1000 not in prompt
        # Edges by short title, citation first, with notes.
        assert "[citation] Chain-of-Thought Prompting Elicits Reasoning" in prompt
        assert "-> Tree of Thoughts" in prompt
        assert prompt.index("[citation]") < prompt.index("[topic]") < prompt.index("[similarity]")
        assert "(reasoning, prompting)" in prompt
        # Reports: the mentioned paper first, then the root; placeholders stripped;
        # running reports ignored.
        assert "TOT-REPORT" in prompt and "COT-REPORT" in prompt
        assert prompt.index("TOT-REPORT") < prompt.index("COT-REPORT")
        assert "[[FIGURE" not in prompt
        assert "SC-RUNNING" not in prompt
        assert "Deep-scan reports (written from each paper's full text) exist for:" in prompt
        assert react.title not in prompt.split("exist for:")[1].split(".")[0]
    finally:
        for node in nodes:
            await report_store.delete_report(db, node.id)


async def test_chat_only_still_answers_when_reports_cannot_load(llm, monkeypatch):
    async def boom(*_a, **_k):
        raise RuntimeError("mongo down")

    monkeypatch.setattr(report_store, "get_ready_reports", boom)
    nodes, edges = _papers("x")
    state = AgentState(
        chat_id="c", user_message="which first?", action="chat_only",
        existing_nodes=nodes, existing_edges=edges, existing_root_id=nodes[0].id,
    )
    result = await respond_node.respond(state, {})
    assert result["assistant_reply"] == "Start with the root."
    assert "Deep-scan" not in llm.messages[1].content
    assert f"START HERE -> {nodes[0].title}" in llm.messages[1].content


async def test_build_reply_uses_the_new_root(llm):
    nodes, edges = _papers("y")
    state = AgentState(
        chat_id="c", user_message="cot", action="build", topic="cot",
        papers=nodes, edges=edges, root_id=nodes[1].id, root_reason="NEW-ROOT",
        existing_root_id=nodes[0].id,
    )
    await respond_node.respond(state, {})
    prompt = llm.messages[1].content
    assert f"START HERE -> {nodes[1].title}" in prompt
    assert "NEW-ROOT" in prompt


# ---------- the pieces ----------


@pytest.mark.parametrize(
    "message,title,matches",
    [
        ("what does ReAct add?", "ReAct: Synergizing Reasoning and Acting in Language Models", True),
        ("tell me about tree of thoughts", "Tree of Thoughts: Deliberate Problem Solving with Large Language Models", True),
        ("the self-consistency paper", "Self-Consistency Improves Chain of Thought Reasoning", False),
        ("is self consistency better than chain of thought?", "Self-Consistency Improves Chain of Thought Reasoning", True),
        ("which should I read first?", "ReAct: Synergizing Reasoning and Acting in Language Models", False),
        ("reacting to this graph", "ReAct: Synergizing Reasoning and Acting in Language Models", False),
    ],
)
def test_mention_score(message, title, matches):
    assert (mention_score(message, title) > 0) is matches


def test_reports_digest_respects_budgets_and_priority():
    nodes, _ = _papers("z")
    cot, tot, react, unscanned = nodes
    reports = {n.id: _report(n, n.id + " " + "w" * 10_000) for n in nodes}
    digest = reports_digest(nodes, reports, cot.id, "compare ReAct with the rest")

    sections = digest.split("=== Deep-scan report: ")[1:]
    assert sections[0].startswith(react.title)  # mentioned
    assert sections[1].startswith(cot.title)    # then the root
    bodies_text = [s.split("===\n", 1)[1].strip() for s in sections]
    for body in bodies_text:
        assert len(body) <= REPORT_CHARS
    bodies = sum(len(b) for b in bodies_text)
    assert bodies <= REPORTS_TOTAL_CHARS
    # Every paper with a report is named in the note, including any left out.
    note = digest.split("\n\n")[0]
    assert all(n.title in note for n in nodes)
    assert "left out for length" in note


def test_reports_digest_is_empty_without_reports():
    nodes, _ = _papers("e")
    assert reports_digest(nodes, {}, nodes[0].id, "anything") == ""


def test_history_digest_keeps_recent_messages_only():
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " + "y" * 900} for i in range(10)]
    digest = _history_digest(history).split("\n")
    assert len(digest) == 6
    assert digest[0].startswith("User: m4")
    assert digest[-1].startswith("Assistant: m9")
    assert all(len(line) <= len("Assistant: ") + 600 for line in digest)


def test_edge_digest_caps_and_puts_citations_first():
    nodes = [PaperNode(id=f"n{i}", title=f"Paper {i}") for i in range(30)]
    edges = [GraphEdge(source=f"n{i}", target=f"n{i+1}", type="topic", weight=0.5) for i in range(29)]
    edges.append(GraphEdge(source="n0", target="n29", type="citation"))
    edges.append(GraphEdge(source="ghost", target="n1", type="citation"))
    lines = _edge_digest(nodes, edges, limit=10).split("\n")
    assert lines[0] == "- [citation] Paper 0 -> Paper 29"
    assert len(lines) == 11 and lines[-1] == "(and 20 more)"


# ---------- the router passes the existing root through ----------


def _run_db(operation: Callable[[Any], Coroutine]) -> Any:
    async def wrapper():
        db_module._client = None
        db = db_module.get_db()
        try:
            return await operation(db)
        finally:
            if db_module._client is not None:
                db_module._client.close()
                db_module._client = None

    return asyncio.run(wrapper())


def test_router_loads_existing_root_into_state(monkeypatch):
    captured: dict[str, AgentState] = {}

    class FakeAgent:
        async def ainvoke(self, state, config=None):
            captured["state"] = state
            return {"assistant_reply": "ok"}

    monkeypatch.setattr("app.routers.agent.get_agent", lambda: FakeAgent())
    chat = _run_db(lambda db: graph_store.create_chat(db, "ctx_user", "Context test"))
    nodes, edges = _papers("r")

    async def seed(db):
        await graph_store.save_graph_version(
            db,
            GraphVersion(
                chat_id=chat.id, version=1, topic="cot", root_id=nodes[0].id,
                root_reason="seminal", nodes=nodes, edges=edges,
                stats=GraphStats(node_count=len(nodes)),
            ),
        )

    _run_db(seed)
    try:
        with TestClient(app) as client:
            response = client.post(
                f"/api/chats/{chat.id}/messages", json={"content": "which first?"}
            )
            assert response.status_code == 200
        state = captured["state"]
        assert state.existing_root_id == nodes[0].id
        assert state.existing_root_reason == "seminal"
    finally:
        _run_db(lambda db: graph_store.delete_chat(db, chat.id))
