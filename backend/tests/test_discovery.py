"""Discovery and ranking: OpenAlex mapping, resolve_metadata, citation
snowballing, combined ranking / MMR / budgets, the identity-based merge and
citation edges over s2_id. No network or model calls."""

import httpx
import pytest

from app.agent.nodes import rank as rank_node
from app.agent.nodes import resolve as resolve_node
from app.agent.nodes import snowball as snowball_node
from app.agent.nodes.edges import citation_edges
from app.agent.nodes.enrich import _merge_with_existing, _prune_vectors
from app.agent.state import AgentState
from app.clients import openalex
from app.clients.semantic_scholar import PaperRecord
from app.models.schemas import PaperNode, RawPaper, Relevance

# ---------- OpenAlex ----------

WORK = {
    "id": "https://openalex.org/W1",
    "doi": "https://doi.org/10.52202/068431-1800",
    "display_name": "Chain-Of-Thought Prompting Elicits <i>Reasoning</i>",
    "publication_year": 2022,
    "publication_date": "2022-01-28",
    "cited_by_count": 41049,
    "authorships": [{"author": {"display_name": "Jason Wei"}}, {"author": {}}],
    "primary_location": {
        "landing_page_url": "https://doi.org/10.52202/068431-1800",
        "pdf_url": None,
        "source": {"display_name": "NeurIPS"},
    },
    "locations": [
        {"landing_page_url": "http://arxiv.org/abs/2201.11903v6", "pdf_url": "https://arxiv.org/pdf/2201.11903"},
    ],
    "best_oa_location": {"pdf_url": "https://arxiv.org/pdf/2201.11903"},
    "ids": {},
    "abstract_inverted_index": {"We": [0], "explore": [1], "chains": [2, 4], "of": [3]},
}


def test_openalex_maps_a_work():
    paper = openalex.to_raw_paper(WORK)
    assert paper.source == "openalex"
    assert paper.title == "Chain-Of-Thought Prompting Elicits Reasoning"
    assert paper.doi == "10.52202/068431-1800"
    assert paper.arxiv_id == "2201.11903"  # from a location, version stripped
    assert paper.abstract == "We explore chains of chains"
    assert paper.venue == "NeurIPS" and paper.year == 2022
    assert paper.citation_count == 41049
    assert paper.authors == ["Jason Wei"]
    assert paper.pdf_url == "https://arxiv.org/pdf/2201.11903"


def test_openalex_arxiv_id_from_datacite_doi():
    work = {"display_name": "X", "doi": "https://doi.org/10.48550/arXiv.2311.09277"}
    paper = openalex.to_raw_paper(work)
    assert paper.arxiv_id == "2311.09277"
    assert paper.pdf_url == "https://arxiv.org/pdf/2311.09277"
    assert paper.abstract is None


async def test_openalex_degrades_on_spent_budget(monkeypatch):
    async def fake_get(client, path, params):
        raise httpx.HTTPStatusError(
            "429", request=httpx.Request("GET", "https://x"), response=httpx.Response(429)
        )

    monkeypatch.setattr(openalex, "_get", fake_get)
    assert await openalex.search("anything") == []


async def test_openalex_retries_only_short_429s(monkeypatch):
    from tenacity import wait_none

    monkeypatch.setattr(openalex._limiter, "min_interval", 0.0)
    get = openalex._get.retry_with(wait=wait_none())

    calls = []

    def handler(retry_after):
        def respond(request):
            calls.append(request.url)
            if len(calls) == 1:
                return httpx.Response(429, headers={"Retry-After": retry_after})
            return httpx.Response(200, json={"results": []})
        return respond

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler("0.01"))) as client:
        response = await get(client, "/works", {})
    assert response.status_code == 200 and len(calls) == 2

    calls.clear()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler("40"))) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await get(client, "/works", {})
    assert len(calls) == 1  # a long Retry-After is not waited out


async def test_openalex_sends_key_only_when_configured(monkeypatch):
    seen = {}

    async def fake_get(client, path, params):
        seen.update(params)
        return httpx.Response(200, json={"results": [WORK, {"display_name": ""}]})

    monkeypatch.setattr(openalex, "_get", fake_get)
    papers = await openalex.search("cot")
    assert len(papers) == 1
    assert "api_key" not in seen and "mailto" not in seen


# ---------- resolve_metadata ----------


def record(s2_id, title, *, arxiv=None, cites=10, refs=(), vector=(1.0, 0.0)):
    return PaperRecord(
        paper=RawPaper(s2_id=s2_id, arxiv_id=arxiv, title=title, citation_count=cites),
        references=list(refs),
        embedding=list(vector) if vector else None,
    )


async def test_resolve_dedups_drops_in_graph_and_tracks_pins(monkeypatch):
    async def fake_resolve(papers, **kwargs):
        out = []
        for p in papers:
            if p.arxiv_id == "1":
                out.append(record("A", "Paper A", arxiv="1", refs=["Z"]))
            elif p.title == "paper a":  # a web title for the same paper
                out.append(record("A", "Paper A", arxiv="1", refs=["Z"]))
            elif p.arxiv_id == "2":
                out.append(record("B", "Paper B", arxiv="2", vector=(0.0, 1.0)))
            elif p.arxiv_id == "9" or p.s2_id == "OLD":
                out.append(record("OLD", "Old Paper", arxiv="9", refs=["A"]))
            else:
                out.append(None)
        return out

    monkeypatch.setattr(resolve_node.paper_resolver, "resolve", fake_resolve)
    state = AgentState(
        chat_id="c",
        user_message="m",
        action="expand",
        existing_nodes=[PaperNode(id="arxiv:9", title="Old Paper")],
        raw_papers=[
            RawPaper(source="arxiv", arxiv_id="1", title="Paper A"),
            RawPaper(source="web", title="paper a"),
            RawPaper(source="arxiv", arxiv_id="2", title="Paper B"),
            RawPaper(source="web", title="Unverifiable"),
            RawPaper(source="openalex", arxiv_id="9", title="Old Paper (OpenAlex)"),
            RawPaper(source="web", title="My Attached Paper"),
        ],
        seed_papers=[RawPaper(source="web", title="My Attached Paper")],
        pinned_ids=["title:my attached paper"],
    )
    out = await resolve_node.resolve_metadata(state, {})
    ids = [p.node_id for p in out["raw_papers"]]
    # A and its web duplicate collapse; the unverifiable web title is dropped;
    # the paper already in the graph is dropped; the pinned seed survives.
    assert ids == ["s2:A", "s2:B", "title:my attached paper"]
    assert out["pinned_ids"] == ["title:my attached paper"]
    assert out["existing_s2_ids"] == {"arxiv:9": "OLD"}
    assert set(out["embeddings"]) == {"s2:A", "s2:B", "arxiv:9"}
    assert out["references"]["A"] == ["Z"] and out["references"]["OLD"] == ["A"]
    assert out["raw_papers"][0].reference_ids == ["Z"]


# ---------- snowballing ----------


def cand(s2_id, refs, **kwargs):
    return RawPaper(s2_id=s2_id, title=f"Paper {s2_id}", reference_ids=list(refs), **kwargs)


def test_snowball_threshold_scales_with_candidate_count():
    assert snowball_node.citation_threshold(10, 3, 0.10) == 3
    assert snowball_node.citation_threshold(45, 3, 0.10) == 5


def test_snowball_picks_frequently_cited_non_candidates():
    papers = [
        cand("a", ["X", "Y", "b"]),
        cand("b", ["X", "Y"]),
        cand("c", ["X", "Y", "b"]),
        cand("d", ["X", "b", "W"]),
        cand("e", []),  # no references: does not count toward the threshold
    ]
    picks, threshold = snowball_node.snowball_picks(
        papers, {"a", "b", "c", "d", "e"}, top_k=5, min_citing=3, min_fraction=0.1
    )
    assert threshold == 3
    # X (4 citing) before Y (3); b is a candidate already; W has only one.
    assert picks == [("X", 4), ("Y", 3)]
    limited, _ = snowball_node.snowball_picks(
        papers, {"a", "b", "c", "d", "e"}, top_k=1, min_citing=3, min_fraction=0.1
    )
    assert limited == [("X", 4)]


def test_cocitation_counts_ignore_self_citation():
    papers = [cand("a", ["a", "b"]), cand("b", ["a"]), cand("c", ["a", "b"])]
    assert snowball_node.cocitation_counts(papers) == {"s2:a": 2, "s2:b": 2, "s2:c": 0}


async def test_snowball_node_adds_citation_candidates(monkeypatch):
    async def fake_resolve(papers, **kwargs):
        assert kwargs.get("match_titles") is False
        return [record(p.s2_id, f"Classic {p.s2_id}", cites=5000, refs=[]) for p in papers]

    monkeypatch.setattr(snowball_node.paper_resolver, "resolve", fake_resolve)
    papers = [cand(i, ["X", "Y"]) for i in "abc"] + [cand("d", ["X"])]
    state = AgentState(chat_id="c", user_message="m", raw_papers=papers, embeddings={"s2:a": [1.0]})
    out = await snowball_node.snowball_citations(state, {})
    added = [p for p in out["raw_papers"] if p.source == "citation"]
    assert [p.node_id for p in added] == ["s2:X", "s2:Y"]
    assert added[0].title == "Classic X" and added[0].citation_count == 5000
    assert out["cocitations"]["s2:X"] == 4 and out["cocitations"]["s2:a"] == 0
    assert {"s2:a", "s2:X", "s2:Y"} <= set(out["embeddings"])


# ---------- ranking ----------


def test_signals_are_normalised():
    papers = [RawPaper(title="a", citation_count=0), RawPaper(title="b", citation_count=999), RawPaper(title="c")]
    signal = rank_node.citation_signal(papers)
    assert signal[1] == 1.0 and signal[0] == 0.0 and signal[2] == 0.0
    assert rank_node.cocitation_signal(papers, {}) == [0.0, 0.0, 0.0]


def test_weights_sum_to_one_and_relevance_dominates():
    assert abs(rank_node.W_RELEVANCE + rank_node.W_CITATIONS + rank_node.W_COCITATION - 1) < 1e-9
    # A perfectly relevant obscure paper beats a mediocre famous one.
    assert rank_node.combined_score(1.0, 0.0, 0.0) > rank_node.combined_score(0.5, 1.0, 1.0)


def test_stratified_batches_spread_strong_candidates():
    indexed = [(i, RawPaper(title=str(i))) for i in range(30)]
    priors = [float(i) for i in range(30)]  # 29 is the strongest
    batches = rank_node.stratified_batches(indexed, priors, size=15)
    assert len(batches) == 2 and sorted(len(b) for b in batches) == [15, 15]
    first = {i for i, _ in batches[0]}
    # The two strongest are split, rather than both landing in one slice.
    assert (29 in first) != (28 in first)
    assert sorted(i for b in batches for i, _ in b) == list(range(30))


def test_mmr_prefers_diverse_papers():
    ranked = [("a", 0.9), ("a2", 0.89), ("b", 0.8)]
    vectors = {"a": [1.0, 0.0], "a2": [0.99, 0.01], "b": [0.0, 1.0]}
    assert rank_node.mmr_select(ranked, vectors, 2) == ["a", "b"]
    # Without embeddings it is plain score order.
    assert rank_node.mmr_select(ranked, {}, 2) == ["a", "a2"]
    assert rank_node.mmr_select(ranked, vectors, 0) == []


def test_budget_shrinks_as_the_graph_grows():
    existing = [PaperNode(id=f"s2:{i}", title=str(i)) for i in range(90)]
    build = AgentState(chat_id="c", user_message="m", action="build", existing_nodes=existing)
    expand = AgentState(chat_id="c", user_message="m", action="expand", existing_nodes=existing)
    assert rank_node.new_paper_budget(build, 50, 100) == 50
    assert rank_node.new_paper_budget(expand, 50, 100) == 10
    assert rank_node.new_paper_budget(expand, 50, 80) == 0


class _ScoreLLM:
    def __init__(self, relevance):
        self.relevance = relevance
        self.batches = []

    def with_structured_output(self, model, **kwargs):
        return self

    async def ainvoke(self, messages, **kwargs):
        text = messages[-1].content
        idx = [int(line.split("]")[0][1:]) for line in text.split("\n") if line.startswith("[")]
        self.batches.append(idx)
        assert "Use this fixed scale" in messages[0].content
        return rank_node.ScoreBatch(
            scores=[rank_node.PaperScore(index=i, relevance=self.relevance[i]) for i in idx]
        )


async def test_rank_filter_combines_signals_and_keeps_the_floor(monkeypatch):
    papers = [
        RawPaper(s2_id="relevant_obscure", title="A", citation_count=1),
        RawPaper(s2_id="relevant_famous", title="B", citation_count=50000),
        RawPaper(s2_id="famous_offtopic", title="C", citation_count=90000),
        RawPaper(s2_id="pinned", title="D", citation_count=0),
    ]
    llm = _ScoreLLM({0: 0.8, 1: 0.8, 2: 0.2, 3: 0.0})
    monkeypatch.setattr(rank_node, "worker_llm", lambda *a, **k: llm)
    state = AgentState(
        chat_id="c",
        user_message="m",
        mode="deep_dive",
        raw_papers=papers,
        pinned_ids=["s2:pinned"],
        cocitations={"s2:relevant_obscure": 3},
    )
    out = await rank_node.rank_filter(state, {"configurable": {"settings": {"max_nodes_deep": 2}}})
    kept = [p.node_id for p in out["raw_papers"]]
    # Pinned first, then the best combined score; the famous off-topic paper
    # is below the relevance floor no matter its citations.
    assert kept[0] == "s2:pinned" and len(kept) == 2
    assert "s2:famous_offtopic" not in kept
    assert out["scores"]["s2:pinned"]["score"] == 1.0
    # Equal relevance: three in-candidate citations outweigh 50k global ones
    # here, because the famous off-topic paper sets the citation scale.
    assert kept[1] == "s2:relevant_obscure"
    assert out["scores"]["s2:relevant_obscure"]["score"] == 0.8  # LLM relevance alone


async def test_rank_filter_with_no_budget_keeps_only_pins(monkeypatch):
    llm = _ScoreLLM({0: 0.9, 1: 0.9})
    monkeypatch.setattr(rank_node, "worker_llm", lambda *a, **k: llm)
    state = AgentState(
        chat_id="c",
        user_message="m",
        action="expand",
        mode="broad_survey",
        existing_nodes=[PaperNode(id=f"s2:e{i}", title=f"E{i}") for i in range(5)],
        raw_papers=[RawPaper(s2_id="n", title="New"), RawPaper(s2_id="p", title="Pinned")],
        pinned_ids=["s2:p"],
    )
    out = await rank_node.rank_filter(state, {"configurable": {"settings": {"max_nodes_total": 5}}})
    assert [p.node_id for p in out["raw_papers"]] == ["s2:p"]


# ---------- merge and edges ----------


def test_merge_matches_any_identity_and_keeps_existing_ids():
    existing = [
        PaperNode(id="arxiv:2305.10601", title="Tree of Thoughts", relevance=Relevance(score=0.3)),
        PaperNode(id="doi:10.1/x", title="Some Journal Paper"),
        PaperNode(id="s2:keep", title="Untouched"),
    ]
    new = [
        PaperNode(id="s2:tot", s2_id="tot", arxiv_id="2305.10601", title="Tree of Thoughts",
                  summary="fresh", relevance=Relevance(score=0.9)),
        PaperNode(id="s2:j", s2_id="j", doi="10.1/X", title="Some Journal Paper (v2)"),
        PaperNode(id="s2:new", s2_id="new", title="Brand New"),
    ]
    state = AgentState(
        chat_id="c", user_message="m", action="expand", existing_nodes=existing,
        existing_s2_ids={"s2:keep": "ignored-already-has-one"},
        embeddings={"s2:tot": [1.0], "s2:new": [2.0], "s2:loser": [3.0]},
        references={"tot": ["x"], "loser": ["y"], "j": []},
    )
    merged, renamed = _merge_with_existing(state, new)
    by_id = {n.id: n for n in merged}
    assert set(by_id) == {"arxiv:2305.10601", "doi:10.1/x", "s2:keep", "s2:new"}
    tot = by_id["arxiv:2305.10601"]
    assert tot.summary == "fresh" and tot.s2_id == "tot"  # fresh data, old id
    assert by_id["doi:10.1/x"].s2_id == "j"
    assert renamed == {"s2:tot": "arxiv:2305.10601", "s2:j": "doi:10.1/x"}

    embeddings, references = _prune_vectors(state, merged, renamed)
    assert embeddings == {"arxiv:2305.10601": [1.0], "s2:new": [2.0]}
    assert set(references) == {"tot", "j"}


def test_merge_learns_s2_ids_for_legacy_nodes():
    state = AgentState(
        chat_id="c", user_message="m", action="expand",
        existing_nodes=[PaperNode(id="arxiv:1", title="Legacy")],
        existing_s2_ids={"arxiv:1": "L"},
    )
    merged, _ = _merge_with_existing(state, [])
    assert merged[0].id == "arxiv:1" and merged[0].s2_id == "L"


def test_merge_is_a_no_op_for_a_fresh_build():
    state = AgentState(chat_id="c", user_message="m", action="rebuild",
                       existing_nodes=[PaperNode(id="s2:old", title="Old")])
    new = [PaperNode(id="s2:n", title="N")]
    assert _merge_with_existing(state, new) == (new, {})


def test_citation_edges_use_s2_id_not_the_id_prefix():
    old = PaperNode(id="arxiv:1706.03762", s2_id="attn", title="Attention", year=2017)
    new = PaperNode(id="doi:10.1/bert", s2_id="bert", title="BERT", year=2018)
    edges = citation_edges([old, new], {"bert": ["attn"]})
    assert [(e.source, e.target) for e in edges] == [("arxiv:1706.03762", "doi:10.1/bert")]


@pytest.mark.parametrize("node_id", ["s2:abc"])
def test_legacy_s2_nodes_still_get_citation_edges(node_id):
    a = PaperNode(id=node_id, title="A", year=2017)
    b = PaperNode(id="s2:def", title="B", year=2020)
    assert len(citation_edges([a, b], {"def": ["abc"]})) == 1
