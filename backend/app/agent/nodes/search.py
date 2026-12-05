"""Multi-source paper discovery.

arXiv is the primary discovery source: it is reliable unauthenticated and
returns full abstracts plus PDF links. OpenAlex runs a subset of the same
queries and reaches the journal and conference literature arXiv never sees,
with DOIs and venues attached. Semantic Scholar's /paper/search endpoint is
only usable with an API key (the shared unauthenticated pool returns 429), so
it is used for discovery only when S2_API_KEY is configured — S2's real job is
metadata, references and embeddings, resolved in one batch by resolve_metadata.

Web search runs through Anthropic's server-side web_search tool and contributes
paper *titles only*. They leave this node as title-only candidates and are
resolved (with title verification) alongside everything else in
resolve_metadata, so S2 remains the source of truth for their metadata.
"""

import asyncio
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from app.agent.llm import worker_llm
from app.agent.progress import get_reporter, get_settings_override
from app.agent.state import AgentState
from app.clients import arxiv_client, openalex, semantic_scholar as s2
from app.config import get_settings
from app.models.schemas import RawPaper
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

WEB_PROMPT = """Find influential and highly-cited academic papers about: {topic}

Search the web, then list the exact titles of the most important papers you found.
Include foundational/origin papers as well as recent significant work.

Respond with ONLY a list of paper titles, one per line, prefixed with "TITLE: ".
No commentary, no numbering, no other text."""

TITLE_LINE = re.compile(r"^\s*TITLE:\s*(.+?)\s*$", re.MULTILINE)


async def _web_search_titles(topic: str, queries: list[str], model: str) -> list[str]:
    """Use Anthropic's server-side web_search tool to surface paper titles."""
    try:
        from anthropic import AsyncAnthropic
    except ImportError:  # pragma: no cover
        return []

    key = get_settings().anthropic_api_key
    if not key:
        return []

    query_text = topic if not queries else f"{topic} ({'; '.join(queries)})"
    client = AsyncAnthropic(api_key=key)
    try:
        response = await client.messages.create(
            model=model,
            max_tokens=4000,
            tools=[{"type": "web_search_20260209", "name": "web_search", "max_uses": 5}],
            messages=[{"role": "user", "content": WEB_PROMPT.format(topic=query_text)}],
        )
        # A long server-tool turn can stop with pause_turn; resume once.
        if response.stop_reason == "pause_turn":
            response = await client.messages.create(
                model=model,
                max_tokens=4000,
                tools=[
                    {"type": "web_search_20260209", "name": "web_search", "max_uses": 5}
                ],
                messages=[
                    {"role": "user", "content": WEB_PROMPT.format(topic=query_text)},
                    {"role": "assistant", "content": response.content},
                ],
            )
        if response.stop_reason == "refusal":
            logger.warning("web search refused for topic %r", topic)
            return []
    except Exception as exc:
        logger.warning("web search unavailable (%s) — continuing without it", exc)
        return []

    text = "\n".join(
        block.text for block in response.content if getattr(block, "type", "") == "text"
    )
    titles = [t.strip() for t in TITLE_LINE.findall(text)]
    return [t for t in titles if len(t) > 12][:12]


def _title_candidates(titles: list[str]) -> list[RawPaper]:
    """Web titles become title-only candidates; resolve_metadata looks them up."""
    seen: set[str] = set()
    papers: list[RawPaper] = []
    for title in titles:
        if title.lower() not in seen:
            seen.add(title.lower())
            papers.append(RawPaper(source="web", title=title))
    return papers


class AttachedPaper(BaseModel):
    """Whether an attachment is itself a paper, and what it is called."""

    is_paper: bool = Field(description="True only if this is an academic paper")
    title: str | None = Field(default=None, description="Exact paper title if present")


async def _seed_from_attachments(state: AgentState, overrides: dict) -> list[RawPaper]:
    """Resolve attached papers so they can be pinned into the graph.

    A paper the user supplied has to appear in the result — otherwise the
    relevance cut can quietly drop the very thing they asked us to build around.
    """
    if not state.attachments:
        return []

    llm = worker_llm(overrides).with_structured_output(AttachedPaper)
    titles: list[str] = []
    for attachment in state.attachments:
        text = (attachment.get("text") or "").strip()
        if len(text) < 200:
            continue
        try:
            found: AttachedPaper = await llm.ainvoke(
                [
                    SystemMessage(
                        "Decide whether this document is an academic paper. If it is, "
                        "return its exact title. If it is notes, an abstract fragment, "
                        "or anything else, set is_paper to false."
                    ),
                    HumanMessage(text[:2500]),
                ]
            )
            if found.is_paper and found.title:
                titles.append(found.title.strip())
        except Exception as exc:
            logger.warning("could not identify attachment as a paper: %s", exc)

    if not titles:
        return []

    resolved = await asyncio.gather(
        *(s2.match_title(t) for t in titles), return_exceptions=True
    )
    seeds: list[RawPaper] = []
    for title, item in zip(titles, resolved):
        if isinstance(item, RawPaper):
            seeds.append(item)
        else:
            # Unresolvable, but the user still handed us this paper — keep it as
            # a title-only node rather than dropping it.
            seeds.append(RawPaper(source="web", title=title))
    return seeds


async def search_papers(state: AgentState, config: RunnableConfig) -> dict:
    reporter = get_reporter(config)
    settings = get_settings()
    overrides = get_settings_override(config)
    planner_model = overrides.get("planner_model") or settings.planner_model

    arxiv_queries = [q.text for q in state.queries if q.source == "arxiv"]
    web_queries = [q.text for q in state.queries if q.source == "web"]
    if not arxiv_queries:
        arxiv_queries = [state.topic or state.user_message]

    await reporter.stage("searching_arxiv", "Fetching articles from arXiv and OpenAlex…")

    tasks: list[asyncio.Future] = [
        asyncio.ensure_future(arxiv_client.search_many(arxiv_queries, max_results=15))
    ]
    # A subset only: keyless OpenAlex has a small shared daily budget.
    openalex_count = int(overrides.get("openalex_queries", settings.openalex_queries))
    if openalex_count > 0:
        tasks.append(
            asyncio.ensure_future(
                openalex.search_many(arxiv_queries[:openalex_count], per_page=15)
            )
        )
    if settings.s2_api_key:
        tasks.append(
            asyncio.ensure_future(s2.search_many(arxiv_queries[:4], limit=15))
        )
    tasks.append(
        asyncio.ensure_future(
            _web_search_titles(state.topic or state.user_message, web_queries, planner_model)
        )
    )

    seed_task = asyncio.ensure_future(_seed_from_attachments(state, overrides))
    results = await asyncio.gather(*tasks, return_exceptions=True)
    seeds = await seed_task

    papers: list[RawPaper] = []
    web_titles: list[str] = []
    for result in results:
        if isinstance(result, BaseException):
            logger.warning("a search source failed: %s", result)
            continue
        if result and isinstance(result[0], str):
            web_titles = result  # type: ignore[assignment]
        else:
            papers.extend(result)  # type: ignore[arg-type]

    if web_titles:
        await reporter.stage(
            "searching_web",
            f"Found {len(web_titles)} more papers on the web",
            count=len(web_titles),
        )
        papers.extend(_title_candidates(web_titles))

    if seeds:
        await reporter.stage(
            "seeded",
            f"Pinned {len(seeds)} paper(s) you attached",
            count=len(seeds),
        )
        papers = seeds + papers

    await reporter.stage(
        "papers_found", f"Found {len(papers)} candidate papers", count=len(papers)
    )
    return {
        "raw_papers": papers,
        "seed_papers": seeds,
        "pinned_ids": [p.node_id for p in seeds],
    }
