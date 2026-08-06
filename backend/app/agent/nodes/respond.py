"""Write the user-facing reply, streamed token by token."""

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from app.agent.llm import planner_llm
from app.agent.progress import get_reporter, get_settings_override
from app.agent.state import AgentState

logger = logging.getLogger(__name__)

PLAIN_TEXT_RULE = """Write plain prose. The chat renders text literally, so use no markdown
whatsoever: no **bold**, no headings, no bullet points, no numbered lists. Refer to papers by
title in the flow of a sentence."""

BUILD_SYSTEM = f"""You are a research librarian who has just built a knowledge graph of papers for a researcher.

Write a short reply (3-5 sentences) that:
1. Says what the graph covers and how many papers it holds.
2. Names the starting paper and why to begin there.
3. Points out one or two notable threads visible in the graph.
4. Ends with a concrete suggestion for what they could ask next.

Be specific and use the actual paper titles. Do not invent papers that are not listed.

{PLAIN_TEXT_RULE}"""

CHAT_SYSTEM = f"""You are a research librarian answering a question about a literature graph you built.

Answer from the papers listed below. Be concise (2-5 sentences) and name paper titles directly.
If the graph does not contain the answer, say so and suggest what to add to it.

{PLAIN_TEXT_RULE}"""


def _chunk_text(chunk) -> str:
    """Pull user-facing text out of a streaming chunk.

    Content arrives as a list of typed blocks on thinking-enabled models, so
    only `text` blocks may be forwarded — stringifying the raw content would
    leak block dicts (and reasoning) into the chat.
    """
    content = getattr(chunk, "content", None)

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)

    text = getattr(chunk, "text", None)
    if isinstance(text, str):
        return text
    return ""


def _graph_digest(state: AgentState, limit: int = 40) -> str:
    nodes = state.papers or state.existing_nodes
    if not nodes:
        return "(the graph is empty)"
    root = next((n for n in nodes if n.id == state.root_id), None)
    lines = []
    if root:
        lines.append(f"START HERE -> {root.title} ({root.year}) — {root.summary}")
    for node in sorted(nodes, key=lambda n: n.depth)[:limit]:
        if root and node.id == root.id:
            continue
        lines.append(
            f"- {node.title} ({node.year or 'n.d.'}) [{node.characterization}] — {node.summary}"
        )
    return "\n".join(lines)


async def respond(state: AgentState, config: RunnableConfig) -> dict:
    reporter = get_reporter(config)

    if state.error:
        message = (
            f"I ran into a problem building that graph: {state.error}. "
            "Try rephrasing your topic, or ask me something narrower."
        )
        await reporter.token(message)
        return {"assistant_reply": message}

    is_chat_only = state.action == "chat_only"
    if not is_chat_only and not state.papers:
        message = (
            "I couldn't find papers for that topic. Try naming the research area more "
            "specifically, or give me a paper title or abstract to start from."
        )
        await reporter.token(message)
        return {"assistant_reply": message}

    await reporter.stage("writing", "Writing up what I found…")

    context = [
        f"Topic: {state.topic}",
        f"User asked: {state.user_message}",
        f"Papers in the graph ({len(state.papers or state.existing_nodes)}):",
        _graph_digest(state),
    ]
    if state.root_reason:
        context.append(f"Why that starting paper: {state.root_reason}")
    if state.action in ("expand", "partial_update", "rebuild"):
        context.append(f"This was an update to an existing graph ({state.action}).")

    llm = planner_llm(get_settings_override(config), max_tokens=4000)
    system = CHAT_SYSTEM if is_chat_only else BUILD_SYSTEM

    chunks: list[str] = []
    try:
        async for chunk in llm.astream(
            [SystemMessage(system), HumanMessage("\n".join(context))]
        ):
            text = _chunk_text(chunk)
            if text:
                chunks.append(text)
                await reporter.token(text)
    except Exception as exc:
        logger.exception("reply generation failed")
        fallback = (
            f"I built a graph of {len(state.papers)} papers on {state.topic}, but had "
            f"trouble writing the summary ({exc})."
        )
        await reporter.token(fallback)
        return {"assistant_reply": fallback}

    return {"assistant_reply": "".join(chunks)}
