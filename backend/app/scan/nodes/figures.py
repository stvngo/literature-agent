"""Crop the paper's figures and park them in the blob store.

Deterministic and model-free, so a re-scan after a prompt change costs one model
call rather than a re-extraction. Failure here is never fatal: a scanned paper
has no vector objects and simply yields no figures.
"""

import asyncio
import logging

from langchain_core.runnables import RunnableConfig

from app.agent.progress import get_reporter
from app.models.schemas import ReportFigure
from app.scan.state import ScanState
from app.services.blob_store import figure_key, get_blob_store
from app.services.figures import extract_figures as crop_figures

logger = logging.getLogger(__name__)


async def extract_figures(state: ScanState, config: RunnableConfig | None = None) -> dict:
    if not state.pdf_bytes:
        return {}

    reporter = get_reporter(config)
    await reporter.stage("extract_figures", "Locating figures…")

    try:
        # Rasterising pages is CPU-bound; keep it off the loop that is streaming
        # this run's own progress events.
        cropped = await asyncio.to_thread(crop_figures, state.pdf_bytes)
    except Exception as exc:
        logger.warning("figure extraction failed for %s: %s", state.paper_id, exc)
        return {}

    store = get_blob_store()
    figures: list[ReportFigure] = []
    images: list[dict] = []
    for figure in cropped:
        key = figure_key(state.paper_id, figure.label)
        try:
            await store.put(key, figure.png, "image/png")
        except Exception as exc:
            logger.warning("could not store figure %s: %s", key, exc)
            continue
        figures.append(
            ReportFigure(
                label=figure.label,
                key=key,
                page=figure.page,
                width=figure.width,
                height=figure.height,
                caption=figure.caption,
            )
        )
        images.append({"label": figure.label, "page": figure.page, "png": figure.png})

    await reporter.stage(
        "extract_figures",
        f"Found {len(figures)} figure{'s' if len(figures) != 1 else ''}",
        count=len(figures),
    )
    return {"figures": figures, "figure_images": images}
