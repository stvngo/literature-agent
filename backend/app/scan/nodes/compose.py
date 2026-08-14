"""Write the report.

The whole scan exists for this one call, so the prompt assembly matters more
than anything else here. Content blocks are an ordered sequence with no
filenames attached: **every image must be immediately preceded by a text block
naming it**, or the model will confidently describe Figure 3 as Figure 1.

Text *and* crops are sent, rather than re-reading pages visually. Measured on
the test paper, the three figures cost ~1,660 tokens against ~16,400 for the
text — figures are nearly free, and the text layer is far more accurate than
transcription.
"""

import base64
import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from app.agent.llm import report_llm
from app.agent.nodes.respond import _chunk_text
from app.agent.progress import get_reporter
from app.config import get_settings
from app.scan.state import ScanState

logger = logging.getLogger(__name__)

MAX_TEXT_CHARS = 120_000

SYSTEM = """You are writing a condensed read-instead-of-the-paper report for a \
researcher. Be faithful: report what the paper claims and shows, never what you \
believe about the topic. Explain jargon the first time it appears.

Write 800-1400 words of Markdown with these sections, in this order:

## What problem it solves
## How it works
## What they found
## Limitations
## Why it matters

Rules:
- Use `##` headings only, exactly as written above. No title, no preamble.
- Give concrete numbers from the paper — datasets, metrics, deltas, baselines.
- Place a figure by putting `[[FIGURE:Figure 2]]` on its own line, using the \
exact label given to you, at the point in the text where it helps. Use each \
figure at most once, and only figures that were supplied.
- If a supplied figure looks clipped, blank or unreadable, do not guess what it \
shows — say so in one sentence in the section where you would have used it."""


def _blocks(state: ScanState) -> list[dict]:
    header = [f"# {state.title or state.paper_id}"]
    if state.authors:
        header.append("Authors: " + ", ".join(state.authors[:12]))
    for label, value in (
        ("Year", state.year),
        ("Venue", state.venue),
        ("Citations", state.citation_count),
    ):
        if value:
            header.append(f"{label}: {value}")

    blocks: list[dict] = [{"type": "text", "text": "\n".join(header)}]
    if state.abstract:
        blocks.append({"type": "text", "text": f"Abstract:\n{state.abstract}"})
    blocks.append(
        {"type": "text", "text": f"Full text:\n{state.text[:MAX_TEXT_CHARS]}"}
    )

    for image in state.figure_images:
        caption = next(
            (f.caption for f in state.figures if f.label == image["label"]), ""
        )
        blocks.append(
            {
                "type": "text",
                "text": (
                    f"{image['label']} (page {image['page']}) — extracted from the "
                    f"PDF. Caption: {caption or 'none found'}"
                ),
            }
        )
        blocks.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.b64encode(image["png"]).decode(),
                },
            }
        )

    labels = ", ".join(f.label for f in state.figures) or "none"
    blocks.append(
        {
            "type": "text",
            "text": (
                f"Figures available to place: {labels}.\n"
                "Write the report now."
            ),
        }
    )
    return blocks


async def compose_report(state: ScanState, config: RunnableConfig | None = None) -> dict:
    reporter = get_reporter(config)
    await reporter.stage("compose_report", "Writing the report…")

    llm = report_llm()
    chunks: list[str] = []
    try:
        async for chunk in llm.astream(
            [SystemMessage(content=SYSTEM), HumanMessage(content=_blocks(state))]
        ):
            text = _chunk_text(chunk)
            if text:
                chunks.append(text)
                await reporter.token(text)
    except Exception as exc:
        logger.exception("report generation failed for %s", state.paper_id)
        return {"error": f"Could not write the report ({exc})."}

    markdown = "".join(chunks).strip()
    if not markdown:
        return {"error": "The model returned an empty report."}
    return {"markdown": markdown, "model": get_settings().report_model}
