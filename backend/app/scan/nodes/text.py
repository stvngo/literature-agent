"""Read the PDF's text layer, reusing the upload-time extractor.

`services/extract.py` already knows how to tell good pypdf output from ligature
soup, and how to fall back to reading the PDF visually. Calling it here means a
scan and an upload agree on what a paper says.
"""

from langchain_core.runnables import RunnableConfig

from app.agent.progress import get_reporter
from app.scan.state import ScanState
from app.services.extract import extract


async def extract_text(state: ScanState, config: RunnableConfig | None = None) -> dict:
    if state.text:
        return {}

    reporter = get_reporter(config)
    await reporter.stage("extract_text", "Reading the paper…")

    result = await extract(f"{state.paper_id}.pdf", state.pdf_bytes or b"")
    if not result.text.strip():
        return {"error": "The PDF has no readable text."}
    return {
        "text": result.text,
        "text_method": result.method,
        "text_warning": result.warning,
    }
