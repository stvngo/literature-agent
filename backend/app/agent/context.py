"""Render attachments into prompt context.

Attachment text can be enormous — a transcribed 40-page paper easily runs past
100k characters. It is only injected into the two nodes that shape the search
(intent and query generation), and always under a budget, so a big upload can
never crowd out the conversation or blow up the request.
"""

from app.agent.state import AgentState

PER_ATTACHMENT_CHARS = 6000
TOTAL_CHARS = 20000


def attachment_context(state: AgentState) -> str:
    """A prompt-ready block describing what the user attached, or ''."""
    if not state.attachments:
        return ""

    budget = TOTAL_CHARS
    blocks: list[str] = []

    for attachment in state.attachments:
        text = (attachment.get("text") or "").strip()
        if not text or budget <= 0:
            continue
        allowance = min(PER_ATTACHMENT_CHARS, budget)
        excerpt = text[:allowance]
        budget -= len(excerpt)
        label = f"{attachment.get('filename', 'attachment')} ({attachment.get('kind', 'text')})"
        suffix = "\n[…truncated]" if len(text) > len(excerpt) else ""
        blocks.append(f"--- {label} ---\n{excerpt}{suffix}")

    if not blocks:
        return ""

    return (
        "The user attached the following material. Treat it as the primary "
        "description of what they care about, and ground the topic in it:\n\n"
        + "\n\n".join(blocks)
    )
