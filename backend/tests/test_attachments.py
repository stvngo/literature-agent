"""Attachment extraction, the API surface, and the pin-attached-papers rule."""

import asyncio
import io
import re

import pytest
from fastapi.testclient import TestClient

from app import db as db_module
from app.agent.context import (
    PER_ATTACHMENT_CHARS,
    TOTAL_CHARS,
    attachment_context,
)
from app.agent.nodes import rank as rank_node
from app.agent.state import AgentState
from app.main import app
from app.models.schemas import RawPaper
from app.services import extract as extract_service
from app.services import graph_store

# A structurally valid PDF with no extractable text — pypdf finds nothing here,
# which is exactly the case the visual fallback exists for.
BLANK_PDF = (
    b"%PDF-1.4\n"
    b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
    b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]>>endobj\n"
    b"trailer<</Root 1 0 R>>\n%%EOF\n"
)


def run_db(operation):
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


# ---------- extraction ----------


async def test_plain_text_is_taken_directly():
    result = await extract_service.extract("notes.txt", b"Chain of thought prompting notes.")
    assert result.method == "direct"
    assert result.kind == "text"
    assert "Chain of thought" in result.text


async def test_unsupported_binary_is_refused_with_a_reason():
    result = await extract_service.extract("weights.bin", bytes(range(256)) * 8)
    assert result.text == ""
    assert result.warning and "not supported" in result.warning


async def test_long_text_is_capped_and_flagged():
    result = await extract_service.extract(
        "big.txt", b"a" * (extract_service.MAX_STORED_CHARS + 5000)
    )
    assert result.truncated is True
    assert len(result.text) == extract_service.MAX_STORED_CHARS


async def test_pdf_with_no_extractable_text_falls_back_to_vision(monkeypatch):
    calls: list[str] = []

    async def fake_ask(blocks, prompt, max_tokens=8000):
        calls.append(blocks[0]["type"])
        return (
            "Deep Residual Learning for Image Recognition. We present a residual framework.",
            False,
        )

    monkeypatch.setattr(extract_service, "_ask_claude", fake_ask)
    result = await extract_service.extract("scan.pdf", BLANK_PDF)

    assert calls == ["document"], "the PDF itself should be handed to the model"
    assert result.method == "claude-pdf"
    assert "Residual" in result.text


async def test_pdf_with_good_text_never_calls_the_model(monkeypatch):
    class FakePage:
        def extract_text(self):
            return (
                "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. "
                "We explore how generating a chain of thought improves the ability of "
                "large language models to perform complex reasoning tasks. " * 3
            )

    class FakeReader:
        def __init__(self, _stream):
            self.pages = [FakePage()]

    import pypdf

    monkeypatch.setattr(pypdf, "PdfReader", FakeReader)

    async def explode(*args, **kwargs):
        raise AssertionError("the vision fallback must not run on a readable PDF")

    monkeypatch.setattr(extract_service, "_ask_claude", explode)
    result = await extract_service.extract("paper.pdf", BLANK_PDF)

    assert result.method == "pypdf"
    assert "Chain-of-Thought" in result.text


async def test_forcing_vision_skips_pypdf_entirely(monkeypatch):
    """--force-vision must ignore a perfectly good text layer."""

    class FakePage:
        def extract_text(self):
            return "A readable text layer that would normally pass the gate. " * 20

    class FakeReader:
        def __init__(self, _stream):
            self.pages = [FakePage()]

    import pypdf

    monkeypatch.setattr(pypdf, "PdfReader", FakeReader)

    async def fake_ask(blocks, prompt, max_tokens=8000):
        return "Transcribed visually instead.", False

    monkeypatch.setattr(extract_service, "_ask_claude", fake_ask)

    normal = await extract_service.extract("paper.pdf", BLANK_PDF)
    assert normal.method == "pypdf"

    forced = await extract_service.extract("paper.pdf", BLANK_PDF, force_vision=True)
    assert forced.method == "claude-pdf"
    assert forced.text == "Transcribed visually instead."
    assert forced.pages == 1, "page count still comes from pypdf"


async def test_transcription_hitting_the_token_limit_is_flagged(monkeypatch):
    """A transcript cut off by max_tokens must not look complete."""

    async def fake_ask(blocks, prompt, max_tokens=8000):
        assert max_tokens == extract_service.TRANSCRIBE_MAX_TOKENS
        return "Half a paper that stops mid-sen", True

    monkeypatch.setattr(extract_service, "_ask_claude", fake_ask)
    result = await extract_service.extract("scan.pdf", BLANK_PDF)

    assert result.truncated is True
    assert result.warning and "output limit" in result.warning


async def test_vision_failure_degrades_instead_of_raising(monkeypatch):
    async def explode(*args, **kwargs):
        raise RuntimeError("no credit")

    monkeypatch.setattr(extract_service, "_ask_claude", explode)
    result = await extract_service.extract("scan.pdf", BLANK_PDF)
    assert result.warning and "no credit" in result.warning


# ---------- prompt context budget ----------


def test_attachment_context_is_budgeted():
    state = AgentState(
        chat_id="c",
        user_message="m",
        attachments=[
            {"filename": "a.pdf", "kind": "pdf", "text": "x" * 50_000},
            {"filename": "b.txt", "kind": "text", "text": "y" * 50_000},
        ],
    )
    context = attachment_context(state)
    assert "a.pdf" in context and "b.txt" in context
    assert "truncated" in context

    # Measure the excerpts themselves — counting characters across the whole
    # string would also pick up the surrounding prose and the filenames.
    longest_run = max(len(run) for run in re.findall(r"x+|y+", context))
    assert longest_run <= PER_ATTACHMENT_CHARS
    assert len(context) <= TOTAL_CHARS + 1000, "total context must stay budgeted"


def test_no_attachments_yields_no_context():
    assert attachment_context(AgentState(chat_id="c", user_message="m")) == ""


# ---------- pinning ----------


async def test_attached_papers_survive_the_relevance_cut(monkeypatch):
    """A paper the user attached must appear even when scored as irrelevant."""

    class FakeScorer:
        async def ainvoke(self, messages, **kwargs):
            text = messages[-1].content
            indexes = [
                int(line.split("]")[0][1:])
                for line in text.split("\n")
                if line.startswith("[")
            ]
            return rank_node.ScoreBatch(
                scores=[
                    rank_node.PaperScore(index=i, relevance=0.01, reason="unrelated")
                    for i in indexes
                ]
            )

    class FakeLLM:
        def with_structured_output(self, _model):
            return FakeScorer()

    monkeypatch.setattr(rank_node, "worker_llm", lambda *a, **k: FakeLLM())

    seed = RawPaper(source="web", title="A Paper The User Attached")
    others = [RawPaper(arxiv_id=f"{i}", title=f"Unrelated {i}") for i in range(5)]

    state = AgentState(
        chat_id="c",
        user_message="m",
        topic="t",
        mode="broad_survey",
        raw_papers=[seed, *others],
        seed_papers=[seed],
        pinned_ids=[seed.node_id],
    )
    result = await rank_node.rank_filter(state, {"configurable": {}})

    kept = [p.title for p in result["raw_papers"]]
    assert "A Paper The User Attached" in kept
    assert result["scores"][seed.node_id]["score"] == 1.0


# ---------- API ----------


def test_attachment_endpoints_round_trip():
    chat = run_db(lambda db: graph_store.create_chat(db, "attach_user", "Attachments"))
    try:
        with TestClient(app) as client:
            upload = client.post(
                f"/api/chats/{chat.id}/attachments",
                files={"file": ("notes.txt", io.BytesIO(b"Some notes on reasoning."), "text/plain")},
            )
            assert upload.status_code == 200, upload.text
            meta = upload.json()
            assert meta["filename"] == "notes.txt"
            assert meta["kind"] == "text"
            # The extracted text must never be sent to the client.
            assert "text" not in meta

            listed = client.get(f"/api/chats/{chat.id}/attachments").json()
            assert [a["id"] for a in listed] == [meta["id"]]

            # The chat carries it, so the next agent run picks it up.
            stored = run_db(lambda db: graph_store.list_attachments(db, chat.id))
            assert "Some notes on reasoning." in stored[0].text

            removed = client.delete(f"/api/chats/{chat.id}/attachments/{meta['id']}")
            assert removed.json() == {"deleted": True}
            assert client.get(f"/api/chats/{chat.id}/attachments").json() == []
    finally:
        run_db(lambda db: graph_store.delete_chat(db, chat.id))


def test_empty_upload_is_rejected():
    chat = run_db(lambda db: graph_store.create_chat(db, "attach_user", "Empty"))
    try:
        with TestClient(app) as client:
            response = client.post(
                f"/api/chats/{chat.id}/attachments",
                files={"file": ("empty.txt", io.BytesIO(b""), "text/plain")},
            )
        assert response.status_code == 400
    finally:
        run_db(lambda db: graph_store.delete_chat(db, chat.id))


def test_upload_to_unknown_chat_is_404():
    with TestClient(app) as client:
        response = client.post(
            "/api/chats/nope/attachments",
            files={"file": ("a.txt", io.BytesIO(b"hello"), "text/plain")},
        )
    assert response.status_code == 404
