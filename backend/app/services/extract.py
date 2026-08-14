"""Turn an uploaded file into plain text, once, at upload time.

The agent pipeline never sees a file — only the text produced here. Doing the
conversion at upload means an expensive fallback is paid once per file rather
than once per agent run, and re-runs or follow-ups cost nothing extra.

PDFs are the awkward case. pypdf is fast and free but fails on scanned pages,
two-column layouts and heavy maths, often returning a page of ligature soup or
nothing at all. So its output is quality-checked, and anything that looks like a
bad extraction is re-read by Claude, which reads the PDF visually.
"""

import base64
import io
import logging
import re

from pydantic import BaseModel

from app.config import get_settings

logger = logging.getLogger(__name__)

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".csv", ".json", ".bib", ".rst", ".tex"}
IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
# 200K-context models accept 100 PDF pages; stay under it and say so out loud.
MAX_PDF_PAGES = 100
# Cap what we persist. Chats hold their attachments inline, and Mongo documents
# top out at 16MB.
MAX_STORED_CHARS = 120_000
# A transcription is far longer than a normal reply. haiku-4-5 allows 64K output
# tokens; a 10-page paper needs well over the 8K a chat-sized default would give,
# and running out silently cuts the transcript off mid-sentence.
TRANSCRIBE_MAX_TOKENS = 48_000

# Below either bar, pypdf's output is treated as a failed extraction.
MIN_CHARS_PER_PAGE = 120
MIN_TOTAL_CHARS = 200

TRANSCRIBE_PROMPT = (
    "Transcribe this document to plain text. Preserve the title, authors, abstract, "
    "section headings and body text in reading order. Describe figures and tables "
    "briefly in square brackets. Output only the transcription."
)

DESCRIBE_IMAGE_PROMPT = (
    "Describe this image for a researcher who cannot see it. If it is a diagram, "
    "flowchart, plot or table, explain what it shows, its axes or stages, and any "
    "labels or values you can read. Transcribe any visible text verbatim."
)


class Extraction(BaseModel):
    text: str
    kind: str  # text | pdf | image
    pages: int | None = None
    method: str  # direct | pypdf | claude-pdf | claude-vision
    warning: str | None = None
    truncated: bool = False


def _looks_like_prose(text: str) -> bool:
    """Reject extractions that are mostly punctuation, symbols or glyph noise."""
    if not text:
        return False
    letters = sum(ch.isalpha() or ch.isspace() for ch in text)
    return letters / len(text) > 0.6


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _cap(text: str) -> tuple[str, bool]:
    if len(text) <= MAX_STORED_CHARS:
        return text, False
    return text[:MAX_STORED_CHARS], True


async def _ask_claude(
    blocks: list[dict], prompt: str, max_tokens: int = 8000
) -> tuple[str, bool]:
    """Returns the text and whether the model ran out of output budget."""
    from anthropic import AsyncAnthropic

    settings = get_settings()
    if not settings.anthropic_api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")

    client = AsyncAnthropic(api_key=settings.anthropic_api_key)
    # Streamed, because the SDK refuses a non-streaming request whose max_tokens
    # could exceed its 10-minute timeout — and a full transcription needs a large
    # budget. get_final_message() reassembles it, so the caller sees one result.
    async with client.messages.stream(
        model=settings.worker_model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": [*blocks, {"type": "text", "text": prompt}]}],
    ) as stream:
        response = await stream.get_final_message()

    if response.stop_reason == "refusal":
        raise RuntimeError("the model declined to read this file")
    text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text")
    return text, response.stop_reason == "max_tokens"


async def _extract_pdf(data: bytes, force_vision: bool = False) -> Extraction:
    """Extract a PDF's text, falling back to reading it visually.

    `force_vision` skips pypdf's text layer entirely and always reads the pages
    as images. Useful when the text layer exists but is wrong — a mis-ordered
    two-column paper, or one where the embedded fonts decode to nonsense that
    still passes the quality gate.
    """
    from pypdf import PdfReader

    pages = 0
    text = ""
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = len(reader.pages)
        # Page count is needed either way for the page-limit check below, but
        # the text layer is only worth reading if we might use it.
        if not force_vision:
            text = _clean("\n\n".join(page.extract_text() or "" for page in reader.pages))
    except Exception as exc:
        logger.warning("pypdf could not open the PDF: %s", exc)

    good = (
        not force_vision
        and len(text) >= MIN_TOTAL_CHARS
        and (pages == 0 or len(text) / pages >= MIN_CHARS_PER_PAGE)
        and _looks_like_prose(text)
    )
    if good:
        capped, truncated = _cap(text)
        return Extraction(
            text=capped, kind="pdf", pages=pages, method="pypdf", truncated=truncated
        )

    # pypdf produced nothing usable — read it visually instead.
    if pages > MAX_PDF_PAGES:
        return Extraction(
            text=text,
            kind="pdf",
            pages=pages,
            method="pypdf",
            warning=(
                f"This PDF has {pages} pages and its text could not be extracted "
                f"cleanly. Only the first {MAX_PDF_PAGES} pages can be read visually, "
                "so it was left as-is. Try attaching a shorter extract."
            ),
        )

    try:
        transcript, hit_limit = await _ask_claude(
            [
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": base64.standard_b64encode(data).decode(),
                    },
                }
            ],
            TRANSCRIBE_PROMPT,
            max_tokens=TRANSCRIBE_MAX_TOKENS,
        )
        capped, capped_flag = _cap(_clean(transcript))
        warning = None
        if not capped:
            warning = "No text could be read from this PDF."
        elif hit_limit:
            warning = (
                "The transcription reached the output limit, so the tail of this "
                "PDF is missing. Attach a shorter extract if the end matters."
            )
        return Extraction(
            text=capped,
            kind="pdf",
            pages=pages,
            method="claude-pdf",
            # Report truncation from either cause, or the caller cannot tell the
            # text stops early.
            truncated=capped_flag or hit_limit,
            warning=warning,
        )
    except Exception as exc:
        logger.warning("visual PDF extraction failed: %s", exc)
        capped, truncated = _cap(text)
        return Extraction(
            text=capped,
            kind="pdf",
            pages=pages,
            method="pypdf",
            truncated=truncated,
            warning=f"This PDF's text could not be extracted ({exc}).",
        )


async def _extract_image(data: bytes, media_type: str) -> Extraction:
    try:
        description, _ = await _ask_claude(
            [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": base64.standard_b64encode(data).decode(),
                    },
                }
            ],
            DESCRIBE_IMAGE_PROMPT,
            max_tokens=2000,
        )
        return Extraction(text=_clean(description), kind="image", method="claude-vision")
    except Exception as exc:
        logger.warning("image description failed: %s", exc)
        return Extraction(
            text="", kind="image", method="claude-vision",
            warning=f"This image could not be read ({exc}).",
        )


async def extract(
    filename: str, data: bytes, force_vision: bool = False
) -> Extraction:
    """Convert an uploaded file to text. Never raises for content reasons.

    `force_vision` only affects PDFs: it skips the pypdf text layer and reads
    the pages visually instead.
    """
    suffix = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""

    if suffix == ".pdf" or data[:5] == b"%PDF-":
        return await _extract_pdf(data, force_vision=force_vision)

    if suffix in IMAGE_TYPES:
        return await _extract_image(data, IMAGE_TYPES[suffix])

    if suffix in TEXT_SUFFIXES or not suffix:
        text = _clean(data.decode("utf-8", errors="replace"))
        capped, truncated = _cap(text)
        return Extraction(text=capped, kind="text", method="direct", truncated=truncated)

    # Unknown extension: try it as text rather than refusing outright.
    text = _clean(data.decode("utf-8", errors="replace"))
    if _looks_like_prose(text) and len(text) >= MIN_TOTAL_CHARS:
        capped, truncated = _cap(text)
        return Extraction(text=capped, kind="text", method="direct", truncated=truncated)

    return Extraction(
        text="", kind="text", method="direct",
        warning=f"{suffix or 'This file type'} is not supported. Attach a PDF, image or text file.",
    )
