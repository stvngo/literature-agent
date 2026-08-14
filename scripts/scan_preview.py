#!/usr/bin/env python3
"""Run a deep scan end to end without HTTP or MongoDB.

    python scripts/scan_preview.py CollaborativeFiltering.pdf
    python scripts/scan_preview.py --pdf-url https://arxiv.org/pdf/1802.05814
    python scripts/scan_preview.py paper.pdf --no-model   # extraction only, free

Writes the report to `scan_out/report.md` with the figure crops beside it, so
you can see exactly what the model was given and what it did with it.
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.agent.progress import ProgressReporter  # noqa: E402
from app.models.events import SSEMessage  # noqa: E402
from app.scan.build_graph import get_scanner  # noqa: E402
from app.scan.nodes.figures import extract_figures  # noqa: E402
from app.scan.nodes.pdf import ensure_pdf  # noqa: E402
from app.scan.nodes.text import extract_text  # noqa: E402
from app.scan.state import ScanState  # noqa: E402


class PrintingReporter(ProgressReporter):
    """Prints stages and streams the report as it is written."""

    def __init__(self) -> None:
        super().__init__(asyncio.Queue())
        self.streaming = False

    async def stage(self, stage, label, **kwargs) -> None:
        if self.streaming:
            print()
            self.streaming = False
        count = kwargs.get("count")
        print(f"  · {label}" + (f" ({count})" if count is not None else ""))

    async def token(self, text: str) -> None:
        self.streaming = True
        print(text, end="", flush=True)

    async def report_ready(self, paper_id: str) -> None:
        print(f"\n\n  ✓ report ready for {paper_id}")

    async def error(self, message: str) -> None:
        print(f"\n  ✗ {message}")


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", nargs="?", help="local PDF to scan")
    parser.add_argument("--pdf-url", help="fetch the PDF from here instead")
    parser.add_argument("--arxiv-id")
    parser.add_argument("--title", default="")
    parser.add_argument("--paper-id", default="preview")
    parser.add_argument(
        "--no-model",
        action="store_true",
        help="stop after extraction — no API key needed, no cost",
    )
    parser.add_argument("-o", "--out", default="scan_out")
    args = parser.parse_args()

    if not (args.pdf or args.pdf_url or args.arxiv_id):
        parser.error("give a local PDF, --pdf-url or --arxiv-id")

    state = ScanState(
        paper_id=args.paper_id,
        title=args.title or (Path(args.pdf).stem if args.pdf else args.paper_id),
        pdf_url=args.pdf_url,
        arxiv_id=args.arxiv_id,
    )
    reporter = PrintingReporter()
    config = {"configurable": {"progress": reporter}}

    if args.pdf:
        # Skip ensure_pdf: a local file is neither cached nor downloadable.
        state = state.model_copy(
            update={"pdf_bytes": Path(args.pdf).read_bytes(), "source": "local"}
        )
    else:
        state = state.model_copy(update=await ensure_pdf(state, config))
        if state.error:
            print(f"  ✗ {state.error}")
            return 1

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.no_model:
        state = state.model_copy(update=await extract_figures(state, config))
        for figure in state.figure_images:
            path = outdir / f"{figure['label'].replace(' ', '_').replace('.', '')}.png"
            path.write_bytes(figure["png"])
            print(f"    {path} (page {figure['page']})")
        text = await extract_text(state, config)
        (outdir / "text.txt").write_text(text.get("text", ""))
        print(f"    {outdir / 'text.txt'} ({len(text.get('text', '')):,} chars"
              f", via {text.get('text_method')})")
        return 0

    result = await get_scanner().ainvoke(state, config=config)
    final = ScanState(**result) if isinstance(result, dict) else result
    if final.error:
        return 1

    for figure in final.figure_images:
        (outdir / f"{figure['label'].replace(' ', '_').replace('.', '')}.png").write_bytes(
            figure["png"]
        )
    report = outdir / "report.md"
    report.write_text(final.markdown)
    print(f"\n  {report}  ({len(final.markdown.split())} words, "
          f"{len(final.figures)} figures, text via {final.text_method})")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
