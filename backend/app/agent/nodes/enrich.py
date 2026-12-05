"""Enrich surviving papers into graph nodes.

Worker-model calls produce a one-sentence summary, keywords and a
characterization for each paper that survived the ranking cut, ENRICH_BATCH
papers per call with the same index-based structured output rank_filter uses.
A paper a batch omits — or every paper of a batch that fails — is retried on
its own, so one bad response never costs a paper its summary.

Keywords are then put on a shared vocabulary: one more worker call maps the
distinct keywords of the whole graph to canonical forms, so "llm" and "large
language models" become one keyword. Per-paper keywords are generated with no
shared vocabulary, and without this the keyword overlap that temporal edges
and the UI filters rely on mostly fails to match.

There is no network lookup here any more: S2 ids, citation counts and
references were resolved for the whole candidate pool by resolve_metadata.

On expand / partial_update the previous graph's papers are merged back in,
matched on any identity (S2 id, arXiv id, DOI, normalised title) and always
keeping the existing node's id — reports are keyed on that id.
"""

import asyncio
import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from app.agent.existing import kept_existing_nodes
from app.agent.llm import worker_llm
from app.agent.progress import get_reporter, get_settings_override
from app.agent.state import AgentState
from app.config import get_settings
from app.models.schemas import Characterization, PaperNode, RawPaper, Relevance

logger = logging.getLogger(__name__)

SYSTEM = """You summarize a research paper for a literature-review knowledge graph.

Return:
- summary: ONE sentence (max 30 words) describing what the paper does.
- keywords: 3-6 short technical keywords (lowercase, no duplicates).
- characterization: how this paper relates to the research topic. Pick exactly one:
  * foundational - introduced a core idea the field builds on
  * survey - reviews or systematizes an area
  * recent_advance - a new result advancing the state of the art
  * different_method - tackles the topic with a notably different approach
  * similar_idea - closely parallel to the main topic
  * application - applies existing methods to a domain or task
  * benchmark - a dataset, evaluation or measurement contribution"""


BATCH_SYSTEM = (
    SYSTEM.replace(
        "You summarize a research paper", "You summarize research papers"
    ).replace("Return:", "For EACH paper return:\n- index: the number shown before the paper")
    + "\n\nReturn one entry per paper shown. Judge every paper on its own."
)

VOCAB_SYSTEM = """You normalise the keyword vocabulary of a literature-review graph.

Different papers were tagged independently, so the same concept appears under
different spellings. Map each keyword to a canonical form so that keywords
meaning the same thing become identical:
- synonyms and near-duplicates ("llm", "large language models", "large language model")
- plurals ("graph neural networks" -> "graph neural network")
- acronym / expansion pairs: use the acronym when it is the field's standard
  name (llm, gnn, rag, vae, bert), otherwise the expansion
- spelling and hyphenation variants ("self supervised" / "self-supervised")

Within a group, prefer the form used most often (counts are shown). Do NOT
merge keywords that are merely related ("transformer" and "attention" stay
separate), and never make a keyword broader than it was: a specific method
keeps its own name ("contrastive predictive coding" is NOT "contrastive
learning", "simclrv2" is NOT "simclr").

Canonical forms must be lowercase and short (at most 4 words).

Return mappings only for keywords whose canonical form differs from the
keyword itself, each as:
- keyword: the keyword exactly as listed (without the count)
- canonical: its canonical form"""

ENRICH_BATCH = 10
# Longest keyword the canonicaliser may produce; anything longer is ignored.
MAX_KEYWORD_WORDS = 4
MAX_KEYWORD_CHARS = 40


class Enrichment(BaseModel):
    summary: str = Field(description="One sentence, max 30 words")
    keywords: list[str] = Field(description="3-6 lowercase technical keywords")
    characterization: Characterization


class PaperEnrichment(Enrichment):
    index: int


class EnrichmentBatch(BaseModel):
    papers: list[PaperEnrichment]


class KeywordMapping(BaseModel):
    keyword: str
    canonical: str


class KeywordVocabulary(BaseModel):
    mappings: list[KeywordMapping]


def _paper_block(paper: RawPaper) -> str:
    abstract = (paper.abstract or "")[:1500]
    return (
        f"Paper title: {paper.title}\n"
        f"Year: {paper.year or 'unknown'}\n"
        f"Abstract: {abstract or '(no abstract available - infer from the title)'}"
    )


async def _enrich_one(llm, topic: str, paper: RawPaper, semaphore: asyncio.Semaphore) -> Enrichment | None:
    async with semaphore:
        prompt = f"Research topic: {topic}\n\n{_paper_block(paper)}"
        try:
            return await llm.ainvoke([SystemMessage(SYSTEM), HumanMessage(prompt)])
        except Exception as exc:
            logger.warning("enrichment failed for %r: %s", paper.title[:60], exc)
            return None


async def _enrich_batch(
    batch_llm,
    single_llm,
    topic: str,
    batch: list[tuple[int, RawPaper]],
    semaphore: asyncio.Semaphore,
) -> dict[int, Enrichment | None]:
    """Enrich up to ENRICH_BATCH papers in one call, keyed by global index.

    Papers the response omits (or a whole failed batch) are retried one at a
    time. The semaphore is released before those retries, which take it again
    themselves.
    """
    rendered = "\n\n".join(f"[{i}]\n{_paper_block(p)}" for i, p in batch)
    wanted = {i for i, _ in batch}
    found: dict[int, Enrichment | None] = {}
    async with semaphore:
        try:
            result: EnrichmentBatch = await batch_llm.ainvoke(
                [
                    SystemMessage(BATCH_SYSTEM),
                    HumanMessage(f"Research topic: {topic}\n\nPapers:\n\n{rendered}"),
                ]
            )
            for entry in result.papers:
                if entry.index in wanted and entry.summary.strip() and entry.keywords:
                    found.setdefault(
                        entry.index,
                        Enrichment(
                            summary=entry.summary,
                            keywords=entry.keywords,
                            characterization=entry.characterization,
                        ),
                    )
        except Exception as exc:
            logger.warning("enrichment batch of %s failed: %s", len(batch), exc)

    missing = [(i, p) for i, p in batch if i not in found]
    if missing:
        logger.info("enrichment batch omitted %s of %s papers; retrying singly", len(missing), len(batch))
        retried = await asyncio.gather(
            *(_enrich_one(single_llm, topic, p, semaphore) for _, p in missing)
        )
        found.update({i: e for (i, _), e in zip(missing, retried)})
    return found


async def enrich_all(
    papers: list[RawPaper], topic: str, overrides: dict, concurrency: int
) -> list[Enrichment | None]:
    """One Enrichment (or None) per paper, in order."""
    if not papers:
        return []
    batch_llm = worker_llm(overrides, max_tokens=4096).with_structured_output(EnrichmentBatch)
    single_llm = worker_llm(overrides).with_structured_output(Enrichment)
    semaphore = asyncio.Semaphore(concurrency)
    indexed = list(enumerate(papers))
    batches = [indexed[i : i + ENRICH_BATCH] for i in range(0, len(indexed), ENRICH_BATCH)]
    results = await asyncio.gather(
        *(_enrich_batch(batch_llm, single_llm, topic, b, semaphore) for b in batches)
    )
    merged: dict[int, Enrichment | None] = {}
    for found in results:
        merged.update(found)
    return [merged.get(i) for i in range(len(papers))]


def _clean_keyword(keyword: str) -> str:
    return " ".join(keyword.lower().strip().strip(".,;:").split())


def _usable(keyword: str) -> bool:
    return (
        0 < len(keyword) <= MAX_KEYWORD_CHARS
        and len(keyword.split()) <= MAX_KEYWORD_WORDS
    )


# Words a canonical form may add or drop without changing what a keyword means
# ("self-supervised" -> "self-supervised learning", "infonce loss" -> "infonce").
GENERIC_WORDS = {"learning", "loss", "model", "method", "network", "approach", "technique"}


def _stems(phrase: str) -> list[str]:
    words = phrase.replace("-", " ").replace("/", " ").split()
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]


def _is_acronym(short: str, long_words: list[str]) -> bool:
    """True if `short` is a prefix of each word in turn: llm, gnn, moco, byol."""
    if len(long_words) < 2:
        return False

    def match(rest: str, words: list[str]) -> bool:
        if not words:
            return not rest
        return any(
            words[0].startswith(rest[:n]) and match(rest[n:], words[1:])
            for n in range(1, len(rest) - len(words) + 2)
        )

    return match(short, long_words)


def compatible(keyword: str, canonical: str) -> bool:
    """Whether `canonical` is a lexical variant of `keyword`, not a different idea.

    The model proposes merges and this check disposes, because a worker model
    asked to normalise a vocabulary also "normalises" specific methods into
    their broader family (measured: "contrastive predictive coding" ->
    "contrastive learning", "simclrv2" -> "simclr"), which would then create
    false keyword overlap. Accepted: the same content words up to plurals,
    hyphenation, spacing and generic words; or an acronym of the other form.
    Rejected: everything else, including true synonyms with no lexical link —
    a missed merge leaves the keyword as it was, a wrong one corrupts it.
    """
    k, c = _stems(keyword), _stems(canonical)
    if "".join(k) == "".join(c):
        return True
    if set(k) - GENERIC_WORDS == set(c) - GENERIC_WORDS:
        return True
    return (len(k) == 1 and _is_acronym(k[0], c)) or (len(c) == 1 and _is_acronym(c[0], k))


async def canonical_keywords(nodes: list[PaperNode], overrides: dict) -> dict[str, str]:
    """keyword -> canonical form, for keywords that change. {} on any failure."""
    counts: dict[str, int] = {}
    for node in nodes:
        for keyword in node.keywords:
            counts[keyword] = counts.get(keyword, 0) + 1
    vocabulary = sorted(counts)
    if len(vocabulary) < 2:
        return {}
    # Mappings name the keyword itself rather than a list index: over a list
    # of 100+ keywords an off-by-one index would silently rename the wrong one.
    rendered = "\n".join(f"- {k} (x{counts[k]})" for k in vocabulary)
    llm = worker_llm(overrides, max_tokens=4096).with_structured_output(KeywordVocabulary)
    try:
        result: KeywordVocabulary = await llm.ainvoke(
            [SystemMessage(VOCAB_SYSTEM), HumanMessage(f"Keywords:\n{rendered}")]
        )
    except Exception as exc:
        logger.warning("keyword canonicalisation failed; keeping raw keywords: %s", exc)
        return {}

    mapping: dict[str, str] = {}
    known = set(vocabulary)
    for entry in result.mappings:
        keyword = entry.keyword if entry.keyword in known else _clean_keyword(entry.keyword)
        canonical = _clean_keyword(entry.canonical)
        if (
            keyword in known
            and canonical != keyword
            and _usable(canonical)
            and compatible(keyword, canonical)
        ):
            mapping[keyword] = canonical
    return mapping


def apply_vocabulary(nodes: list[PaperNode], mapping: dict[str, str]) -> list[PaperNode]:
    """Rewrite each node's keywords through `mapping`, de-duplicating in order."""
    if not mapping:
        return nodes
    out: list[PaperNode] = []
    for node in nodes:
        rewritten: list[str] = []
        for keyword in node.keywords:
            canonical = mapping.get(keyword, keyword)
            if canonical not in rewritten:
                rewritten.append(canonical)
        if rewritten != node.keywords:
            node = node.model_copy(update={"keywords": rewritten[:6]})
        out.append(node)
    return out


def _fallback_keywords(title: str) -> list[str]:
    stop = {
        "the", "a", "an", "of", "for", "and", "with", "in", "on", "to", "via",
        "using", "towards", "toward", "is", "are", "from", "by", "at",
    }
    words = [w.strip(":,.()").lower() for w in title.split()]
    return [w for w in words if len(w) > 3 and w not in stop][:5]


def _to_node(paper: RawPaper, enrichment: Enrichment | None, score: dict) -> PaperNode:
    authors = paper.authors[:6]
    if len(paper.authors) > 6:
        authors = authors + ["et al."]
    return PaperNode(
        id=paper.node_id,
        s2_id=paper.s2_id,
        arxiv_id=paper.arxiv_id,
        doi=paper.doi,
        title=paper.title,
        abstract=paper.abstract,
        summary=(enrichment.summary if enrichment else paper.title),
        keywords=(
            list(dict.fromkeys(k for k in map(_clean_keyword, enrichment.keywords) if k))[:6]
            if enrichment
            else _fallback_keywords(paper.title)
        ),
        authors=authors,
        year=paper.year,
        date=paper.date,
        venue=paper.venue,
        url=paper.url,
        pdf_url=paper.pdf_url,
        source=paper.source,
        citation_count=paper.citation_count,
        characterization=(
            enrichment.characterization if enrichment else "recent_advance"
        ),
        relevance=Relevance(
            score=float(score.get("score", 0.5)),
            explanation=str(score.get("reason", "")),
        ),
    )


async def enrich_papers(state: AgentState, config: RunnableConfig) -> dict:
    reporter = get_reporter(config)
    papers = state.raw_papers

    nodes: list[PaperNode] = []
    if papers:
        settings = get_settings()
        overrides = get_settings_override(config)
        await reporter.stage(
            "enriching",
            f"Summarizing {len(papers)} papers…",
            done=0,
            total=len(papers),
        )
        enrichments = await enrich_all(
            papers, state.topic or "", overrides, settings.enrich_concurrency
        )
        nodes = [
            _to_node(paper, enrichment, state.scores.get(paper.node_id, {}))
            for paper, enrichment in zip(papers, enrichments)
        ]

    merged, renamed = _merge_with_existing(state, nodes)
    embeddings, references = _prune_vectors(state, merged, renamed)

    if papers:
        # Over the merged set, so an expand's new keywords land on the forms
        # the existing graph already uses.
        before = len({k for n in merged for k in n.keywords})
        mapping = await canonical_keywords(merged, overrides)
        merged = apply_vocabulary(merged, mapping)
        logger.info(
            "keyword vocabulary: %s distinct keywords -> %s (%s remapped)",
            before,
            len({k for n in merged for k in n.keywords}),
            len(mapping),
        )
        await reporter.stage(
            "enriched",
            f"Summarized {len(nodes)} papers",
            done=len(nodes),
            total=len(nodes),
        )
    return {
        "papers": merged,
        "raw_papers": papers,
        "embeddings": embeddings,
        "references": references,
    }


def _prune_vectors(
    state: AgentState, nodes: list[PaperNode], renamed: dict[str, str]
) -> tuple[dict[str, list[float]], dict[str, list[str]]]:
    """Cut embeddings and references down to the final node set.

    Candidates that lost the ranking cut are dropped, and a new paper merged
    into an existing node hands its embedding over to the existing node's id.
    """
    embeddings: dict[str, list[float]] = {}
    for old_id, new_id in renamed.items():
        if old_id in state.embeddings and new_id not in state.embeddings:
            embeddings[new_id] = state.embeddings[old_id]
    for node in nodes:
        if node.id in state.embeddings:
            embeddings.setdefault(node.id, state.embeddings[node.id])
    s2_ids = {n.s2_id for n in nodes if n.s2_id}
    references = {k: v for k, v in state.references.items() if k in s2_ids}
    return embeddings, references


def _merge_with_existing(
    state: AgentState, new_nodes: list[PaperNode]
) -> tuple[list[PaperNode], dict[str, str]]:
    """Carry forward the previous graph's papers when expanding or refocusing.

    A new node is the same paper as an existing one if they share any identity
    key — S2 id, arXiv id, DOI or normalised title — not just the node id,
    which differs whenever the two runs resolved the paper differently. On a
    match the freshly scored data wins but the existing node's **id is kept**,
    so reports keyed on that id survive re-versioning.

    Returns the merged nodes and a map of new id -> existing id for every new
    node that was folded into an existing one.

    Edges are rebuilt over the merged set downstream, so old and new papers end
    up connected rather than sitting in two disjoint clusters.
    """
    kept = kept_existing_nodes(state)
    if not kept:
        return new_nodes, {}

    merged: list[PaperNode] = []
    slot_by_key: dict[str, int] = {}
    for node in kept:
        s2_id = state.existing_s2_ids.get(node.id)
        if s2_id and not node.s2_id:
            # Learned this run (e.g. a node saved under its arXiv id); lets
            # citation edges reach it.
            node = node.model_copy(update={"s2_id": s2_id})
        merged.append(node)
        for key in node.identity_keys():
            slot_by_key.setdefault(key, len(merged) - 1)

    renamed: dict[str, str] = {}
    for node in new_nodes:
        slot = next((slot_by_key[k] for k in node.identity_keys() if k in slot_by_key), None)
        if slot is None:
            merged.append(node)
            for key in node.identity_keys():
                slot_by_key.setdefault(key, len(merged) - 1)
            continue
        existing = merged[slot]
        updated = node.model_copy(
            update={
                "id": existing.id,
                "s2_id": node.s2_id or existing.s2_id,
                "arxiv_id": node.arxiv_id or existing.arxiv_id,
                "doi": node.doi or existing.doi,
            }
        )
        merged[slot] = updated
        if node.id != existing.id:
            renamed[node.id] = existing.id
        for key in updated.identity_keys():
            slot_by_key.setdefault(key, slot)
    return merged, renamed
