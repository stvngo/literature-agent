"""Reconcile placeholders with figures, then save the report."""

import logging
import re

from langchain_core.runnables import RunnableConfig

from app.agent.progress import get_reporter
from app.models.schemas import PaperReport
from app.scan.state import ScanState
from app.services import report_store

logger = logging.getLogger(__name__)

PLACEHOLDER = re.compile(r"\[\[FIGURE:\s*([^\]]+?)\s*\]\]")


def reconcile(markdown: str, labels: list[str]) -> str:
    """Drop placeholders naming a figure we do not have, and make sure every
    figure we do have appears somewhere — an extracted figure that no placeholder
    references would otherwise be stored and never seen."""
    known = set(labels)
    used: set[str] = set()

    def replace(match: re.Match) -> str:
        label = match.group(1)
        if label not in known:
            logger.info("dropping placeholder for unknown figure %r", label)
            return ""
        if label in used:
            return ""
        used.add(label)
        return f"[[FIGURE:{label}]]"

    out = PLACEHOLDER.sub(replace, markdown)
    orphans = [label for label in labels if label not in used]
    if orphans:
        out += "\n\n## Figures\n\n" + "\n\n".join(
            f"[[FIGURE:{label}]]" for label in orphans
        )
    return re.sub(r"\n{3,}", "\n\n", out).strip()


async def persist(state: ScanState, config: RunnableConfig | None = None) -> dict:
    reporter = get_reporter(config)
    configurable = (config or {}).get("configurable") or {}
    db = configurable.get("db")

    if state.error:
        report = PaperReport(
            paper_id=state.paper_id,
            title=state.title,
            status="error",
            error=state.error,
        )
    else:
        report = PaperReport(
            paper_id=state.paper_id,
            title=state.title,
            status="ready",
            markdown=reconcile(state.markdown, [f.label for f in state.figures]),
            figures=state.figures,
            model=state.model,
            source=state.source,
            text_method=state.text_method,
        )

    if db is not None:
        await report_store.save_report(db, report)

    if report.status == "error":
        await reporter.error(report.error or "Scan failed")
    else:
        await reporter.report_ready(state.paper_id)

    return {"markdown": report.markdown}
