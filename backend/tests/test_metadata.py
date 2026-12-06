"""Metadata resolution: S2 client parsing, title verification, the paper cache
and the cache -> batch -> title-match resolver. No network; the cache tests
need MongoDB."""

import uuid
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from app.clients import semantic_scholar as s2
from app.clients.semantic_scholar import PaperRecord
from app.db import get_db
from app.models.schemas import PaperNode, RawPaper
from app.services import paper_cache, paper_resolver


def s2_item(paper_id: str, title: str, *, arxiv=None, doi=None, refs=(), vector=None, cites=10):
    item = {
        "paperId": paper_id,
        "title": title,
        "abstract": f"Abstract of {title}",
        "year": 2021,
        "publicationDate": "2021-01-01",
        "venue": "NeurIPS",
        "authors": [{"name": "A. Author"}],
        "externalIds": {k: v for k, v in (("ArXiv", arxiv), ("DOI", doi)) if v},
        "citationCount": cites,
        "url": f"https://www.semanticscholar.org/paper/{paper_id}",
        "openAccessPdf": {"url": "", "status": None},
        "references": [{"paperId": r} for r in refs] + [{"paperId": None}],
    }
    if vector is not None:
        item["embedding"] = {"model": "specter_v2", "vector": vector}
    return item


def response(status: int, payload) -> httpx.Response:
    return httpx.Response(status, json=payload, request=httpx.Request("POST", "https://x"))


# ---------- title verification ----------


@pytest.mark.parametrize(
    "a,b,same",
    [
        ("Attention Is All You Need", "attention is all you need.", True),
        ("Chain-of-Thought Prompting Elicits Reasoning", "Chain of Thought Prompting Elicits Reasoning", True),
        ("BERT: Pre-training of Deep Bidirectional Transformers", "BERT: Pretraining of Deep Bidirectional Transformers", True),
        ("Language modelling with transformers", "Language modeling with transformers", True),
        ("Attention Is All You Need", "Attention Is Not All You Need", False),
        ("GPT-4 Technical Report", "GPT-3 Technical Report", False),
        ("Tree of Thoughts", "Graph of Thoughts", False),
        ("Deep Residual Learning", "Deep Residual Learning for Image Recognition", False),
        ("", "Anything", False),
    ],
)
def test_titles_match(a, b, same):
    assert s2.titles_match(a, b) is same


async def test_match_title_rejects_a_different_paper(monkeypatch):
    async def fake_request(client, method, path, **kwargs):
        return response(200, {"data": [s2_item("p1", "Attention Is Not All You Need")]})

    monkeypatch.setattr(s2, "_request", fake_request)
    assert await s2.match_title("Attention Is All You Need") is None


async def test_match_title_accepts_the_same_paper(monkeypatch):
    async def fake_request(client, method, path, **kwargs):
        return response(200, {"data": [s2_item("p1", "Attention is All you Need", cites=99)]})

    monkeypatch.setattr(s2, "_request", fake_request)
    hit = await s2.match_title("Attention Is All You Need")
    assert hit is not None and hit.s2_id == "p1" and hit.citation_count == 99


# ---------- batch ----------


async def test_fetch_batch_parses_and_aligns(monkeypatch):
    calls = []

    async def fake_request(client, method, path, **kwargs):
        calls.append(kwargs)
        ids = kwargs["json"]["ids"]
        return response(
            200,
            [
                None if i == "ARXIV:missing" else s2_item(f"id-{i}", f"Paper {i}", refs=["r1", "r2"], vector=[0.5, 0.25])
                for i in ids
            ],
        )

    monkeypatch.setattr(s2, "_request", fake_request)
    records = await s2.fetch_batch(["ARXIV:1", "ARXIV:missing", "DOI:10.1/x"])
    assert [r.s2_id if r else None for r in records] == ["id-ARXIV:1", None, "id-DOI:10.1/x"]
    assert records[0].references == ["r1", "r2"]
    assert records[0].paper.reference_ids == ["r1", "r2"]
    assert records[0].embedding == [0.5, 0.25]
    assert records[0].paper.pdf_url is None  # {"url": ""} is not a PDF
    fields = calls[0]["params"]["fields"]
    assert "references.paperId" in fields and "embedding.specter_v2" in fields


async def test_fetch_batch_chunks_and_halves_on_oversize(monkeypatch):
    monkeypatch.setattr(s2, "BATCH_CHUNK", 4)
    sizes = []

    async def fake_request(client, method, path, **kwargs):
        ids = kwargs["json"]["ids"]
        sizes.append(len(ids))
        if len(ids) > 2:  # pretend anything over two papers exceeds 10MB
            raise httpx.HTTPStatusError("too big", request=None, response=response(400, {}))
        return response(200, [s2_item(i, f"Paper {i}") for i in ids])

    monkeypatch.setattr(s2, "_request", fake_request)
    ids = [str(i) for i in range(6)]
    records = await s2.fetch_batch(ids)
    assert [r.s2_id for r in records] == ids
    assert max(sizes) == 4 and sizes.count(2) == 3


async def test_fetch_batch_does_not_split_when_no_id_resolves(monkeypatch):
    calls = []

    async def fake_request(client, method, path, **kwargs):
        calls.append(kwargs["json"]["ids"])
        bad = response(400, {"error": "No valid paper ids given"})
        raise httpx.HTTPStatusError("400", request=bad.request, response=bad)

    monkeypatch.setattr(s2, "_request", fake_request)
    assert await s2.fetch_batch(["DOI:10.1/a", "DOI:10.1/b", "DOI:10.1/c"]) == [None] * 3
    assert len(calls) == 1


async def test_fetch_batch_degrades_to_none_on_failure(monkeypatch):
    async def fake_request(client, method, path, **kwargs):
        raise s2.RetryableStatus("429")

    monkeypatch.setattr(s2, "_request", fake_request)
    assert await s2.fetch_batch(["a", "b"]) == [None, None]


def test_batch_id_prefers_strongest_identifier():
    assert s2.batch_id(RawPaper(s2_id="x", arxiv_id="1", doi="d", title="t")) == "x"
    assert s2.batch_id(RawPaper(arxiv_id="1", doi="d", title="t")) == "ARXIV:1"
    assert s2.batch_id(RawPaper(doi="10.1/d", title="t")) == "DOI:10.1/d"
    assert s2.batch_id(RawPaper(title="t")) is None


# ---------- stable identity ----------


def test_paper_node_recovers_identity_from_legacy_id():
    assert PaperNode(id="s2:abc", title="t").s2_id == "abc"
    assert PaperNode(id="arxiv:2201.11903", title="t").arxiv_id == "2201.11903"
    assert PaperNode(id="doi:10.1/x", title="t").doi == "10.1/x"
    # Explicit fields win over the prefix.
    node = PaperNode(id="arxiv:2201.11903", s2_id="zzz", arxiv_id="2201.11903", title="t")
    assert node.s2_id == "zzz"
    assert set(node.identity_keys()) >= {"s2:zzz", "arxiv:2201.11903", "title:t"}


# ---------- paper cache (MongoDB) ----------


def record(s2_id: str, title: str, **kwargs) -> PaperRecord:
    refs = kwargs.pop("refs", [])
    return PaperRecord(
        paper=RawPaper(s2_id=s2_id, title=title, citation_count=5, **kwargs),
        references=refs,
        embedding=[0.1, 0.2],
    )


@pytest.fixture
async def cache_ids():
    tag = uuid.uuid4().hex[:8]
    yield tag
    await get_db().paper_cache.delete_many({"_id": {"$regex": f"^{tag}"}})


async def test_cache_round_trip_by_every_identifier(cache_ids):
    db = get_db()
    tag = cache_ids
    await paper_cache.store(
        db,
        [
            record(f"{tag}-a", f"Alpha paper {tag}", arxiv_id=f"{tag}.0001", refs=["r1"]),
            record(f"{tag}-b", f"Beta paper {tag}", doi=f"10.1/{tag}B"),
            record(f"{tag}-c", f"Gamma paper {tag}"),
        ],
    )
    found = await paper_cache.lookup(
        db,
        [
            RawPaper(arxiv_id=f"{tag}.0001", title="whatever"),
            RawPaper(doi=f"10.1/{tag}b", title="case-insensitive doi"),
            RawPaper(title=f"gamma paper {tag}!"),  # title-only falls back to title
            RawPaper(s2_id=f"{tag}-a"),
            RawPaper(arxiv_id="not-cached", title=f"Gamma paper {tag}"),  # has an id: no title fallback
        ],
    )
    assert [r.s2_id if r else None for r in found] == [
        f"{tag}-a", f"{tag}-b", f"{tag}-c", f"{tag}-a", None,
    ]
    assert found[0].references == ["r1"] and found[0].embedding == [0.1, 0.2]
    assert found[0].paper.citation_count == 5
    assert await paper_cache.references_for(db, [f"{tag}-a", "nope"]) == {f"{tag}-a": ["r1"]}


async def test_cache_treats_stale_entries_as_misses(cache_ids):
    db = get_db()
    tag = cache_ids
    await paper_cache.store(db, [record(f"{tag}-old", "Old")])
    await db.paper_cache.update_one(
        {"_id": f"{tag}-old"},
        {"$set": {"fetched_at": datetime.now(timezone.utc) - timedelta(days=30)}},
    )
    assert await paper_cache.lookup(db, [RawPaper(s2_id=f"{tag}-old")]) == [None]
    fresh = await paper_cache.lookup(db, [RawPaper(s2_id=f"{tag}-old")], max_age=timedelta(days=60))
    assert fresh[0] is not None
    # Reference lists never go stale for edge building.
    assert f"{tag}-old" in await paper_cache.references_for(db, [f"{tag}-old"])


# ---------- resolver ----------


async def test_resolver_uses_cache_then_batch_then_title_match(cache_ids, monkeypatch):
    db = get_db()
    tag = cache_ids
    await paper_cache.store(db, [record(f"{tag}-cached", "Cached", arxiv_id=f"{tag}.1")])

    batch_calls: list[list[str]] = []
    match_calls: list[str] = []

    async def fake_batch(ids, **kwargs):
        batch_calls.append(list(ids))
        out = []
        for i in ids:
            if i == f"ARXIV:{tag}.2":
                out.append(record(f"{tag}-fromarxiv", "From arXiv", arxiv_id=f"{tag}.2"))
            elif i == f"{tag}-web":
                out.append(record(f"{tag}-web", "Web Paper Canonical Title"))
            elif i == f"DOI:10.9/{tag}":
                out.append(record(f"{tag}-bydoi", "By DOI", doi=f"10.9/{tag}"))
            else:
                out.append(None)
        return out

    async def fake_match(title):
        match_calls.append(title)
        if title == "web paper canonical title":
            return RawPaper(s2_id=f"{tag}-web", title="Web Paper Canonical Title")
        return None

    monkeypatch.setattr(paper_resolver.s2, "fetch_batch", fake_batch)
    monkeypatch.setattr(paper_resolver.s2, "match_title", fake_match)

    papers = [
        RawPaper(source="arxiv", arxiv_id=f"{tag}.1", title="Cached"),
        RawPaper(source="arxiv", arxiv_id=f"{tag}.2", title="From arXiv"),
        RawPaper(source="web", title="web paper canonical title"),
        RawPaper(source="web", title="nothing like it"),
        # Unknown to S2 by arXiv id, but has a DOI: retried by DOI.
        RawPaper(source="arxiv", arxiv_id=f"{tag}.3", doi=f"10.9/{tag}", title="By DOI"),
    ]
    records = await paper_resolver.resolve(papers)
    assert [r.s2_id if r else None for r in records] == [
        f"{tag}-cached", f"{tag}-fromarxiv", f"{tag}-web", None, f"{tag}-bydoi",
    ]
    # The cached paper never hit the network; titles were only matched for id-less papers.
    assert f"ARXIV:{tag}.1" not in batch_calls[0]
    assert match_calls == ["web paper canonical title", "nothing like it"]
    assert sorted(batch_calls[1]) == sorted([f"{tag}-web", f"DOI:10.9/{tag}"])

    # Second run: everything resolved is now cached, so no network at all.
    batch_calls.clear()
    match_calls.clear()
    again = await paper_resolver.resolve(papers[:3])
    assert all(again)
    assert batch_calls in ([], [[]]) and match_calls == []


def test_apply_record_merges_without_losing_the_arxiv_abstract():
    paper = RawPaper(source="arxiv", arxiv_id="1", title="T", abstract="full arXiv abstract", venue="arXiv")
    found = PaperRecord(
        paper=RawPaper(s2_id="s", title="T (S2)", abstract="short", venue="ICLR", citation_count=42, doi="10.1/x"),
        references=["r"],
    )
    paper_resolver.apply_record(paper, found)
    assert paper.s2_id == "s" and paper.node_id == "s2:s"
    assert paper.abstract == "full arXiv abstract"
    assert paper.title == "T"
    assert paper.venue == "ICLR" and paper.citation_count == 42 and paper.doi == "10.1/x"
    assert paper.reference_ids == ["r"]

    web = RawPaper(source="web", title="t lowercase")
    paper_resolver.apply_record(web, found)
    assert web.title == "T (S2)"  # a title-only hit takes the canonical title


def test_api_key_is_sent_but_never_speeds_up_the_limiter(monkeypatch):
    """S2 keys are limited to 1 request/second across all endpoints, so a key
    must add the header without shortening the 1.1s interval."""
    from types import SimpleNamespace

    from app.clients import semantic_scholar as s2_module

    before = s2_module._limiter.min_interval
    monkeypatch.setattr(s2_module, "get_settings", lambda: SimpleNamespace(s2_api_key="s2k-test"))
    assert s2_module._headers() == {"x-api-key": "s2k-test"}
    assert s2_module._limiter.min_interval == before >= 1.0

    monkeypatch.setattr(s2_module, "get_settings", lambda: SimpleNamespace(s2_api_key=""))
    assert s2_module._headers() == {}
