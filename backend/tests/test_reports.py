"""Deep-scan reports: placeholder reconciliation, persistence, and the wire.

The scan pipeline is stubbed — a real scan is one large model call — so what is
under test here is the plumbing around it: the per-paper lock, the cache path
that must make no model call, and the rule that a cached PDF is never
addressable from the browser.
"""

import asyncio
import json
from typing import Any, Callable, Coroutine

import pytest
from fastapi.testclient import TestClient

from app import db as db_module
from app.agent.progress import ProgressReporter
from app.main import app
from app.models.schemas import PaperReport, ReportFigure
from app.scan.nodes.pdf import ensure_pdf
from app.scan.nodes.persist import reconcile
from app.scan.state import ScanState
from app.services import blob_store, report_store

PAPER_ID = "doi:10.1145/3178876.3186150"  # a DOI, so the id contains a slash


def run_db(operation: Callable[[Any], Coroutine]) -> Any:
    """Run one DB operation on a private event loop with a fresh client."""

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


def figure(label: str) -> ReportFigure:
    return ReportFigure(
        label=label, key=f"papers/x/{label.replace(' ', '_')}.png",
        page=1, width=800, height=300, caption=f"{label}: something",
    )


# ---------- placeholder reconciliation ----------


def test_valid_placeholder_survives():
    out = reconcile("Text.\n\n[[FIGURE:Figure 1]]\n\nMore.", ["Figure 1"])
    assert "[[FIGURE:Figure 1]]" in out


def test_placeholder_for_a_figure_we_do_not_have_is_dropped():
    out = reconcile("A [[FIGURE:Figure 9]] B", ["Figure 1"])
    assert "Figure 9" not in out
    # …and Figure 1 is still shown rather than silently lost.
    assert out.count("[[FIGURE:Figure 1]]") == 1


def test_an_unreferenced_figure_is_appended_rather_than_orphaned():
    out = reconcile("No placeholders here.", ["Figure 1", "Figure 2"])
    assert out.count("[[FIGURE:Figure 1]]") == 1
    assert out.count("[[FIGURE:Figure 2]]") == 1
    assert "## Figures" in out


def test_a_repeated_placeholder_renders_once():
    out = reconcile("[[FIGURE:Figure 1]] and again [[FIGURE:Figure 1]]", ["Figure 1"])
    assert out.count("[[FIGURE:Figure 1]]") == 1


def test_whitespace_inside_a_placeholder_is_tolerated():
    assert "[[FIGURE:Figure 1]]" in reconcile("[[FIGURE: Figure 1 ]]", ["Figure 1"])


# ---------- pipeline guards ----------


def test_no_pdf_anywhere_is_an_error_not_an_exception():
    state = ScanState(paper_id="test:nothing", title="Nowhere")
    result = asyncio.run(ensure_pdf(state, None))
    assert "No open-access PDF" in result["error"]


def test_supplied_bytes_skip_the_fetch():
    state = ScanState(paper_id="test:local", pdf_bytes=b"%PDF-1.4 ...")
    assert asyncio.run(ensure_pdf(state, None)) == {"source": "supplied"}


def test_an_attachment_supplies_text_and_needs_no_pdf():
    state = ScanState(paper_id="test:att", attachment_text="the paper text")
    result = asyncio.run(ensure_pdf(state, None))
    assert result["text"] == "the paper text"
    assert result["source"] == "attachment"


# ---------- persistence ----------


def test_report_round_trip_and_url_filling(tmp_path, monkeypatch):
    report = PaperReport(
        paper_id=PAPER_ID,
        title="Variational Autoencoders for Collaborative Filtering",
        status="ready",
        markdown="## What problem it solves\n[[FIGURE:Figure 1]]",
        figures=[figure("Figure 1")],
        model="claude-opus-5",
        source="pdf_url",
    )
    try:
        run_db(lambda db: report_store.save_report(db, report))
        saved = run_db(lambda db: report_store.get_report(db, PAPER_ID))
        assert saved.title == report.title
        assert saved.status == "ready"
        assert [f.label for f in saved.figures] == ["Figure 1"]
        # A URL would expire inside the document, so it is never stored.
        assert saved.figures[0].url is None

        monkeypatch.setattr(
            blob_store, "get_blob_store", lambda: blob_store.LocalBackend(str(tmp_path))
        )
        with_urls = asyncio.run(report_store.with_urls(saved))
        assert with_urls.figures[0].url == f"/api/blobs/{saved.figures[0].key}"
    finally:
        run_db(lambda db: report_store.delete_report(db, PAPER_ID))


def test_deleting_a_missing_report_is_false():
    assert run_db(lambda db: report_store.delete_report(db, "test:never-existed")) is False


# ---------- the wire ----------


class FakeScanner:
    """Emits the events a real scan produces, without a model call."""

    async def ainvoke(self, state, config=None):
        reporter: ProgressReporter = config["configurable"]["progress"]
        db = config["configurable"]["db"]
        await reporter.stage("ensure_pdf", "Fetching the paper…")
        await reporter.stage("extract_figures", "Found 3 figures", count=3)
        for token in ("## What ", "problem ", "it solves"):
            await reporter.token(token)
        await report_store.save_report(
            db,
            PaperReport(
                paper_id=state.paper_id,
                title=state.title,
                status="ready",
                markdown="## What problem it solves\n[[FIGURE:Figure 1]]",
                figures=[figure("Figure 1")],
                model="stub",
            ),
        )
        await reporter.report_ready(state.paper_id)
        return {}


@pytest.fixture
def stub_scanner(monkeypatch):
    monkeypatch.setattr("app.routers.reports.get_scanner", lambda: FakeScanner())


def parse_sse(raw: str) -> list[tuple[str, dict]]:
    """sse-starlette frames are CRLF-terminated; splitting on \\n\\n matches nothing."""
    events = []
    for block in raw.replace("\r\n", "\n").split("\n\n"):
        name = data = None
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data = line[5:].strip()
        if name and data:
            events.append((name, json.loads(data)))
    return events


class ExplodingScanner:
    async def ainvoke(self, state, config=None):
        raise AssertionError("a cached scan must not run the pipeline")


def test_scan_streams_then_serves_from_cache(stub_scanner, monkeypatch):
    try:
        with TestClient(app) as client:
            response = client.post(
                f"/api/papers/{PAPER_ID}/scan",
                json={"title": "VAEs for CF", "pdf_url": "https://example.org/x.pdf"},
            )
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            events = parse_sse(response.text)
            names = [name for name, _ in events]
            assert "progress" in names and "token" in names
            assert names.count("report_ready") == 1
            assert names[-1] == "done"
            assert names.index("report_ready") < names.index("done")

            # The report is now readable, with a usable figure URL.
            got = client.get(f"/api/papers/{PAPER_ID}/report")
            assert got.status_code == 200
            body = got.json()
            assert body["status"] == "ready"
            assert body["figures"][0]["url"].startswith("/api/blobs/")

            # A cached report must cost nothing: the pipeline is replaced with
            # one that raises, and the second scan must still succeed.
            monkeypatch.setattr(
                "app.routers.reports.get_scanner", lambda: ExplodingScanner()
            )
            cached = parse_sse(
                client.post(f"/api/papers/{PAPER_ID}/scan", json={"title": "x"}).text
            )
            assert [n for n, _ in cached] == ["report_ready", "done"]
    finally:
        run_db(lambda db: report_store.delete_report(db, PAPER_ID))


def test_report_404_when_never_scanned():
    with TestClient(app) as client:
        assert client.get("/api/papers/test:absent/report").status_code == 404


def test_figures_are_servable_but_cached_pdfs_are_not(tmp_path, monkeypatch):
    monkeypatch.setattr(blob_store, "_store", blob_store.LocalBackend(str(tmp_path)))
    store = blob_store.LocalBackend(str(tmp_path))
    asyncio.run(store.put(blob_store.figure_key("s2:abc", "Figure 1"), b"PNGDATA", "image/png"))
    asyncio.run(store.put(blob_store.pdf_key("s2:abc"), b"%PDF-1.4", "application/pdf"))

    with TestClient(app) as client:
        ok = client.get("/api/blobs/" + blob_store.figure_key("s2:abc", "Figure 1"))
        assert ok.status_code == 200
        assert ok.content == b"PNGDATA"
        assert ok.headers["content-type"] == "image/png"

        # Re-serving a publisher's PDF is a different thing from caching it.
        assert client.get("/api/blobs/" + blob_store.pdf_key("s2:abc")).status_code == 404
        assert client.get("/api/blobs/papers/s2:abc/missing.png").status_code == 404
    blob_store.reset_blob_store()
