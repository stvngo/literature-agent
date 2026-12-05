"""Write the user-facing reply, streamed token by token.

A `chat_only` turn re-runs none of the pipeline, so everything the answer needs
has to be assembled here from the existing graph: its starting paper and why,
the connections between papers, the recent conversation, and any deep-scan
reports already written for papers in the graph. All of it goes to the planner
model, which is the expensive one, so each part is capped.
"""

import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from app.agent.llm import planner_llm
from app.agent.progress import get_reporter, get_settings_override
from app.agent.state import AgentState
from app.db import get_db
from app.models.schemas import GraphEdge, PaperNode, PaperReport
from app.services import report_store

logger = logging.getLogger(__name__)

# Budgets for the chat_only context. Reports dominate the cost, so they are
# capped per report and in total.
HISTORY_MESSAGES = 6
HISTORY_CHARS = 600
EDGE_LIMIT = 40
SHORT_TITLE_CHARS = 60
REPORT_CHARS = 4000
REPORTS_TOTAL_CHARS = 12000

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

Below are the papers in the graph (the one marked START HERE is the recommended starting
paper), the connections between them, the recent conversation, and, for some papers, excerpts
of a deep-scan report written from the full text. Answer from that material. Prefer a deep-scan
report over a one-line summary when the question needs detail, and do not claim to have read
the full text of a paper that has no report.

Be concise (2-5 sentences) and name paper titles directly. If the graph does not contain the
answer, say so and suggest what to add to it.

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


def _truncate(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _graph_digest(
    nodes: list[PaperNode], root_id: str | None, limit: int = 40
) -> str:
    if not nodes:
        return "(the graph is empty)"
    root = next((n for n in nodes if n.id == root_id), None)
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


def _short_title(title: str) -> str:
    return _truncate(title.split(":")[0] if ":" in title[:80] else title, SHORT_TITLE_CHARS)


def _edge_digest(nodes: list[PaperNode], edges: list[GraphEdge], limit: int = EDGE_LIMIT) -> str:
    titles = {n.id: _short_title(n.title) for n in nodes}
    usable = [e for e in edges if e.source in titles and e.target in titles]
    if not usable:
        return "(no connections)"
    ranked = sorted(usable, key=lambda e: (e.type != "citation", -e.weight))
    lines = []
    for edge in ranked[:limit]:
        line = f"- [{edge.type}] {titles[edge.source]} -> {titles[edge.target]}"
        if edge.note:
            line += f" ({_truncate(edge.note, 100)})"
        lines.append(line)
    if len(usable) > limit:
        lines.append(f"(and {len(usable) - limit} more)")
    return "\n".join(lines)


def _history_digest(history: list[dict[str, str]]) -> str:
    lines = []
    for message in history[-HISTORY_MESSAGES:]:
        content = (message.get("content") or "").strip()
        if not content:
            continue
        speaker = "User" if message.get("role") == "user" else "Assistant"
        lines.append(f"{speaker}: {_truncate(' '.join(content.split()), HISTORY_CHARS)}")
    return "\n".join(lines)


# ---- deep-scan reports ----

_STOPWORDS = {
    "the", "and", "for", "with", "from", "into", "via", "are", "is", "of", "on",
    "in", "to", "a", "an", "by", "towards", "toward", "using", "its", "their",
    "language", "model", "models", "large", "learning", "paper", "approach",
}


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def _significant(text: str) -> set[str]:
    return {t for t in _norm(text).split() if len(t) >= 3 and t not in _STOPWORDS}


def mention_score(message: str, title: str) -> float:
    """How strongly `message` refers to the paper titled `title` (0 = not at all).

    Matches the full title, the part before a colon ("ReAct" for "ReAct:
    Synergizing Reasoning and Acting…"), or most of the title's distinctive
    words, so a paraphrased or partial title still counts.
    """
    msg = f" {_norm(message)} "
    full = _norm(title)
    if not full or msg.strip() == "":
        return 0.0
    if f" {full} " in msg:
        return 1.0
    short = _norm(title.split(":")[0])
    if short != full and len(short) >= 4 and f" {short} " in msg:
        return 0.9
    words = _significant(title)
    if not words:
        return 0.0
    hits = words & set(msg.split())
    ratio = len(hits) / len(words)
    if len(hits) >= 2 and ratio >= 0.6:
        return 0.5 + 0.3 * ratio
    return 0.0


def _report_excerpt(report: PaperReport, limit: int) -> str:
    # Figure placeholders mean nothing without the images.
    text = re.sub(r"\[\[FIGURE:[^\]]*\]\]", "", report.markdown)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return _truncate(text, limit)


def _order_for_reports(
    nodes: list[PaperNode], root_id: str | None, message: str
) -> list[PaperNode]:
    """Papers the user names first (best match first), then the root, then the
    rest in graph order (shallowest, then most cited)."""
    scored = [(mention_score(message, n.title), n) for n in nodes]
    mentioned = [n for s, n in sorted(scored, key=lambda x: -x[0]) if s > 0]
    seen = {n.id for n in mentioned}
    ordered = list(mentioned)
    root = next((n for n in nodes if n.id == root_id), None)
    if root and root.id not in seen:
        ordered.append(root)
        seen.add(root.id)
    rest = sorted(
        (n for n in nodes if n.id not in seen),
        key=lambda n: (n.depth, -(n.citation_count or 0)),
    )
    return ordered + rest


def reports_digest(
    nodes: list[PaperNode],
    reports: dict[str, PaperReport],
    root_id: str | None,
    message: str,
    per_report: int = REPORT_CHARS,
    total: int = REPORTS_TOTAL_CHARS,
) -> str:
    """Report excerpts within budget, plus a note on which papers have reports."""
    with_report = [n for n in _order_for_reports(nodes, root_id, message) if n.id in reports]
    if not with_report:
        return ""

    included: list[str] = []
    sections: list[str] = []
    remaining = total
    for node in with_report:
        if remaining < 500:
            break
        excerpt = _report_excerpt(reports[node.id], min(per_report, remaining))
        if not excerpt:
            continue
        sections.append(f"=== Deep-scan report: {node.title} ===\n{excerpt}")
        included.append(node.title)
        remaining -= len(excerpt)

    omitted = [n.title for n in with_report if n.title not in included]
    note = (
        "Deep-scan reports (written from each paper's full text) exist for: "
        + "; ".join(n.title for n in with_report)
        + "."
    )
    if omitted:
        note += (
            " Only excerpts for the papers below are included here; the others "
            "were left out for length, so say so if the question needs them."
        )
    return "\n\n".join([note, *sections])


async def _load_reports(nodes: list[PaperNode]) -> dict[str, PaperReport]:
    if not nodes:
        return {}
    try:
        return await report_store.get_ready_reports(get_db(), [n.id for n in nodes])
    except Exception:
        # Reports are an enrichment; answering without them beats not answering.
        logger.warning("could not load deep-scan reports", exc_info=True)
        return {}


async def _chat_context(state: AgentState) -> list[str]:
    nodes = state.existing_nodes or state.papers
    edges = state.existing_edges or state.edges
    root_id = state.existing_root_id or state.root_id
    root_reason = state.existing_root_reason or state.root_reason

    context = [f"Topic: {state.topic}"]
    history = _history_digest(state.chat_history)
    if history:
        context += ["Conversation so far (most recent last):", history, ""]
    context += [
        f"User asks now: {state.user_message}",
        "",
        f"Papers in the graph ({len(nodes)}):",
        _graph_digest(nodes, root_id),
    ]
    if root_id and root_reason:
        context.append(f"Why that starting paper: {root_reason}")
    context += [
        "",
        "Connections (A -> B means B builds on A; for citation edges, B cites A):",
        _edge_digest(nodes, edges),
    ]
    reports = reports_digest(
        nodes, await _load_reports(nodes), root_id, state.user_message
    )
    if reports:
        context += ["", reports]
    return context


def _build_context(state: AgentState) -> list[str]:
    nodes = state.papers or state.existing_nodes
    context = [
        f"Topic: {state.topic}",
        f"User asked: {state.user_message}",
        f"Papers in the graph ({len(nodes)}):",
        _graph_digest(nodes, state.root_id),
    ]
    if state.root_reason:
        context.append(f"Why that starting paper: {state.root_reason}")
    if state.action in ("expand", "partial_update", "rebuild"):
        context.append(f"This was an update to an existing graph ({state.action}).")
    return context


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

    context = await _chat_context(state) if is_chat_only else _build_context(state)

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
            f"I had trouble answering that ({exc}). Please try asking again."
            if is_chat_only
            else f"I built a graph of {len(state.papers)} papers on {state.topic}, but "
            f"had trouble writing the summary ({exc})."
        )
        await reporter.token(fallback)
        return {"assistant_reply": fallback}

    return {"assistant_reply": "".join(chunks)}
