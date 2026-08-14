"""Decide what the agent should do with this message (planner model)."""

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from app.agent.llm import planner_llm
from app.agent.context import attachment_context
from app.agent.progress import get_reporter, get_settings_override
from app.agent.state import AgentState
from app.models.schemas import Action, Mode

logger = logging.getLogger(__name__)

SYSTEM = """You plan a literature-review agent that builds knowledge graphs of research papers.

Given the user's message (and any graph that already exists for this conversation), decide:

action:
- "build": no graph exists yet, or the user asks for a graph on a new topic.
- "expand": a graph exists and the user wants more depth/breadth on it (e.g. "go deeper on X", "add more recent work"). Existing papers are kept.
- "partial_update": a graph exists but the user wants it re-scoped or refocused; some existing papers may no longer belong.
- "rebuild": a graph exists but the user has moved to a substantially different topic.
- "chat_only": the user is asking a question that can be answered from the existing graph or is conversational (e.g. "which one should I read first?", "what is this graph showing?"). Do NOT choose this if no graph exists and the user named a topic.

mode:
- "broad_survey": the user has an open question or wants to understand a field.
- "deep_dive": the user has a specific idea, method, abstract, or narrow problem.

If the user attached files, the topic should describe what that material is about — they
have handed you the subject matter, so use it rather than the wording of a short message.

topic: a concise, search-friendly description of the research area to map (a phrase, not a sentence).
focus_hint: for expand/partial_update, what specifically to focus the new search on. Otherwise null."""


class IntentDecision(BaseModel):
    action: Action = Field(description="build | expand | partial_update | rebuild | chat_only")
    mode: Mode = Field(description="broad_survey | deep_dive")
    topic: str = Field(description="Concise search-friendly topic")
    focus_hint: str | None = Field(default=None, description="What to focus on for expand/partial_update")


async def analyze_intent(state: AgentState, config: RunnableConfig) -> dict:
    reporter = get_reporter(config)
    await reporter.stage("analyzing", "Analyzing your request…")

    context = [f"User message: {state.user_message}"]
    if state.chat_history:
        recent = state.chat_history[-6:]
        history = "\n".join(f"{m['role']}: {m['content'][:400]}" for m in recent)
        context.append(f"\nRecent conversation:\n{history}")
    attachments = attachment_context(state)
    if attachments:
        context.append(f"\n{attachments}")

    if state.existing_graph_summary:
        context.append(f"\nExisting graph:\n{state.existing_graph_summary}")
    else:
        context.append("\nExisting graph: none — this conversation has no graph yet.")

    llm = planner_llm(get_settings_override(config)).with_structured_output(IntentDecision)
    try:
        decision: IntentDecision = await llm.ainvoke(
            [SystemMessage(SYSTEM), HumanMessage("\n".join(context))]
        )
    except Exception as exc:
        logger.exception("analyze_intent failed")
        return {"error": f"Could not interpret the request: {exc}"}

    # Guard against chat_only when there is nothing to talk about yet.
    action = decision.action
    if action == "chat_only" and not state.existing_nodes:
        action = "build"

    await reporter.stage(
        "analyzed",
        f"Planning a {'deep dive' if decision.mode == 'deep_dive' else 'broad survey'}"
        f" on “{decision.topic}”",
        detail=action,
    )
    return {
        "action": action,
        "mode": decision.mode,
        "topic": decision.topic,
        "focus_hint": decision.focus_hint,
    }


def route_after_intent(state: AgentState) -> str:
    if state.error:
        return "respond"
    return "respond" if state.action == "chat_only" else "generate_queries"
