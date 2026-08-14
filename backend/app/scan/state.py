from typing import Any

from pydantic import BaseModel, Field

from app.models.schemas import ReportFigure


class ScanState(BaseModel):
    """State threaded through the deep-scan pipeline.

    Deliberately separate from `AgentState`: a scan is keyed on a paper, runs on
    its own lock, and shares nothing with a graph build but the progress
    reporter.
    """

    model_config = {"arbitrary_types_allowed": True}

    paper_id: str
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    citation_count: int | None = None
    abstract: str | None = None

    # Where the PDF might come from, in the order they are tried.
    pdf_url: str | None = None
    arxiv_id: str | None = None
    attachment_text: str | None = None

    # Pipeline data. `pdf_bytes` never leaves the process — it goes to the blob
    # store and to the extractors, never into Mongo or over the wire.
    pdf_bytes: bytes | None = None
    source: str = ""  # cache | pdf_url | arxiv | attachment
    text: str = ""
    text_method: str = ""
    text_warning: str | None = None
    figures: list[ReportFigure] = Field(default_factory=list)
    figure_images: list[dict[str, Any]] = Field(default_factory=list)

    markdown: str = ""
    model: str = ""
    error: str | None = None
