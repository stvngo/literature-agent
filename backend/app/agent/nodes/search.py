"""Multi-source paper discovery.

arXiv is the primary discovery source: it is reliable unauthenticated and
returns full abstracts plus PDF links. Semantic Scholar's /paper/search endpoint
is only usable with an API key (the shared unauthenticated pool returns 429), so
it is used for discovery only when S2_API_KEY is configured — S2's real job here
is metadata and citation edges later in the pipeline.

Web search runs through Anthropic's server-side web_search tool and contributes
paper *titles only*, which are then resolved to canonical metadata via S2, so
S2/arXiv remain the source of truth for paper data.
"""

import asyncio
import logging
import re

from langchain_core.runnables import RunnableConfig

from app.agent.progress import get_reporter, get_settings_override
from app.agent.state import AgentState
from app.clients import arxiv_client, semantic_scholar as s2
from app.config import get_settings
from app.models.schemas import RawPaper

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


async def _resolve_titles(titles: list[str]) -> list[RawPaper]:
    if not titles:
        return []
    resolved = await asyncio.gather(
        *(s2.match_title(t) for t in titles), return_exceptions=True
    )
    papers: list[RawPaper] = []
    for item in resolved:
        if isinstance(item, RawPaper):
            item.source = "web"
            papers.append(item)
    return papers


async def search_papers(state: AgentState, config: RunnableConfig) -> dict:
    reporter = get_reporter(config)
    settings = get_settings()
    overrides = get_settings_override(config)
    planner_model = overrides.get("planner_model") or settings.planner_model

    arxiv_queries = [q.text for q in state.queries if q.source == "arxiv"]
    web_queries = [q.text for q in state.queries if q.source == "web"]
    if not arxiv_queries:
        arxiv_queries = [state.topic or state.user_message]

    await reporter.stage("searching_arxiv", "Fetching articles from arXiv…")

    tasks: list[asyncio.Future] = [
        asyncio.ensure_future(arxiv_client.search_many(arxiv_queries, max_results=15))
    ]
    if settings.s2_api_key:
        tasks.append(
            asyncio.ensure_future(s2.search_many(arxiv_queries[:4], limit=15))
        )
    tasks.append(
        asyncio.ensure_future(
            _web_search_titles(state.topic or state.user_message, web_queries, planner_model)
        )
    )

    results = await asyncio.gather(*tasks, return_exceptions=True)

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
            f"Resolving {len(web_titles)} papers found on the web…",
            count=len(web_titles),
        )
        papers.extend(await _resolve_titles(web_titles))

    await reporter.stage(
        "papers_found", f"Found {len(papers)} candidate papers", count=len(papers)
    )
    return {"raw_papers": papers}
