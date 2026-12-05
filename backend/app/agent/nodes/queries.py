"""Turn the topic into concrete search queries (worker model)."""

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from app.agent.llm import worker_llm
from app.agent.context import attachment_context
from app.agent.progress import get_reporter, get_settings_override
from app.agent.state import AgentState, SearchQuery

logger = logging.getLogger(__name__)

SYSTEM = """You generate literature search queries for academic paper APIs (arXiv, OpenAlex and Semantic Scholar).

Rules:
- Queries are keyword phrases, not questions. No boolean operators, no quotes.
- For a broad survey: cover the foundational/origin work, survey papers, the main sub-directions, and recent advances.
- For a deep dive: target the specific method and its closest neighbours, plus the foundational work it builds on.
- Include 4-6 arxiv queries and 2-3 web queries. List the arxiv queries most
  central to the topic first: the first few are also sent to OpenAlex.
- web queries are for finding influential/seminal paper titles that keyword search might miss.
- Keep each query between 2 and 8 words."""


class QueryPlan(BaseModel):
    arxiv_queries: list[str] = Field(description="4-6 keyword queries for arXiv")
    web_queries: list[str] = Field(description="2-3 queries for finding seminal paper titles")


async def generate_queries(state: AgentState, config: RunnableConfig) -> dict:
    reporter = get_reporter(config)
    await reporter.stage("planning_queries", "Planning search queries…")

    prompt = [
        f"Topic: {state.topic}",
        f"Mode: {state.mode}",
        f"User message: {state.user_message}",
    ]
    attachments = attachment_context(state)
    if attachments:
        prompt.append(f"\n{attachments}")

    if state.focus_hint:
        prompt.append(f"Focus specifically on: {state.focus_hint}")
    if state.existing_nodes:
        titles = "; ".join(n.title for n in state.existing_nodes[:15])
        prompt.append(
            f"The graph already contains these papers, so find NEW work that extends "
            f"or complements them: {titles}"
        )

    llm = worker_llm(get_settings_override(config)).with_structured_output(QueryPlan)
    try:
        plan: QueryPlan = await llm.ainvoke(
            [SystemMessage(SYSTEM), HumanMessage("\n".join(prompt))]
        )
        arxiv_qs = plan.arxiv_queries[:6]
        web_qs = plan.web_queries[:3]
    except Exception as exc:
        logger.warning("query generation failed, falling back to topic: %s", exc)
        arxiv_qs, web_qs = [state.topic or state.user_message], []

    queries = [SearchQuery(text=q, source="arxiv") for q in arxiv_qs if q.strip()]
    queries += [SearchQuery(text=q, source="web") for q in web_qs if q.strip()]

    await reporter.stage(
        "planned_queries",
        f"Searching {len(queries)} queries across sources…",
        count=len(queries),
    )
    return {"queries": queries}
