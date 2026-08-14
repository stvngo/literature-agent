#!/usr/bin/env python3
"""Inspect what the attachment extractor actually produces for a file.

    python scripts/extract_preview.py paper.pdf
    python scripts/extract_preview.py paper.pdf --raw-pypdf      # what pypdf alone saw
    python scripts/extract_preview.py paper.pdf --force-vision   # skip pypdf, read it visually
    python scripts/extract_preview.py paper.pdf -o out.txt       # dump the full text

Reports which route was taken (pypdf, the visual fallback, or direct), the
quality-gate measurements that decided it, and a preview of the text the agent
would receive.

Use --raw-pypdf to see why the gate rejected a PDF, and --force-vision when the
text layer passes the gate but is still wrong — mis-ordered columns, or fonts
that decode to plausible-looking nonsense. --force-vision always costs one API
call; the other modes only call out when pypdf's output fails the gate.
"""

import argparse
import asyncio
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.services import extract as ex  # noqa: E402

GREEN, RED, YELLOW, DIM, RESET = (
    "\033[32m",
    "\033[31m",
    "\033[33m",
    "\033[2m",
    "\033[0m",
)


def pypdf_report(data: bytes, out: Path | None = None) -> None:
    """Show pypdf's raw output and how it scores against the quality gate."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        pages = len(reader.pages)
        text = ex._clean("\n\n".join(p.extract_text() or "" for p in reader.pages))
    except Exception as exc:
        print(f"{RED}pypdf could not open this file: {exc}{RESET}")
        return

    per_page = (len(text) / pages) if pages else 0
    letters = (
        sum(c.isalpha() or c.isspace() for c in text) / len(text) if text else 0
    )

    def verdict(ok: bool) -> str:
        return f"{GREEN}pass{RESET}" if ok else f"{RED}fail{RESET}"

    print(f"\n{DIM}--- pypdf alone ---{RESET}")
    print(f"  pages            : {pages}")
    print(f"  characters       : {len(text):,}")
    print(
        f"  chars/page       : {per_page:.0f} "
        f"(needs ≥{ex.MIN_CHARS_PER_PAGE}) {verdict(per_page >= ex.MIN_CHARS_PER_PAGE)}"
    )
    print(
        f"  total chars      : {len(text):,} "
        f"(needs ≥{ex.MIN_TOTAL_CHARS}) {verdict(len(text) >= ex.MIN_TOTAL_CHARS)}"
    )
    print(
        f"  letters ratio    : {letters:.2f} "
        f"(needs >0.60) {verdict(ex._looks_like_prose(text))}"
    )
    if out:
        out.write_text(text)
        print(f"\n  raw pypdf text written to {out} ({len(text):,} chars)")

    print(f"\n{DIM}first 600 chars of pypdf output:{RESET}")
    print(text[:600] if text else f"{RED}(nothing){RESET}")


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--raw-pypdf", action="store_true", help="show pypdf's own output")
    parser.add_argument(
        "--force-vision",
        action="store_true",
        help="skip pypdf and read the PDF visually (always costs one API call)",
    )
    parser.add_argument("--chars", type=int, default=1200, help="preview length")
    parser.add_argument("-o", "--out", type=Path, help="write the full extracted text here")
    args = parser.parse_args()

    if not args.path.exists():
        print(f"{RED}No such file: {args.path}{RESET}")
        return 1

    data = args.path.read_bytes()
    print(f"{args.path.name} — {len(data):,} bytes")

    if args.raw_pypdf and args.force_vision:
        print(f"{RED}--raw-pypdf and --force-vision are opposites; pick one.{RESET}")
        return 1

    is_pdf = data[:5] == b"%PDF-" or args.path.suffix.lower() == ".pdf"
    if args.force_vision:
        if not is_pdf:
            print(f"{YELLOW}--force-vision only applies to PDFs; extracting normally.{RESET}")
        else:
            print(f"{YELLOW}  forcing the visual route — pypdf's text layer is ignored{RESET}")

    if args.raw_pypdf:
        if data[:5] != b"%PDF-":
            print(f"{YELLOW}Not a PDF, so --raw-pypdf does not apply.{RESET}")
        else:
            pypdf_report(data, args.out)
            return 0

    result = await ex.extract(args.path.name, data, force_vision=args.force_vision)

    routes = {
        "direct": "read as plain text",
        "pypdf": f"{GREEN}pypdf succeeded{RESET} (no model call)",
        "claude-pdf": (
            f"{YELLOW}forced → read visually by Claude{RESET}"
            if args.force_vision
            else f"{YELLOW}pypdf rejected → read visually by Claude{RESET}"
        ),
        "claude-vision": "described by Claude vision",
    }
    print(f"\n  route            : {routes.get(result.method, result.method)}")
    print(f"  kind             : {result.kind}")
    if result.pages is not None:
        print(f"  pages            : {result.pages}")
    print(f"  characters       : {len(result.text):,}")
    print(f"  truncated        : {result.truncated}"
          + (f" (cap {ex.MAX_STORED_CHARS:,})" if result.truncated else ""))
    if result.warning:
        print(f"  {YELLOW}warning          : {result.warning}{RESET}")

    if args.force_vision and result.method != "claude-pdf":
        print(f"  {RED}the forced visual route did not run — see the warning above{RESET}")

    if result.method == "claude-pdf" and not args.force_vision:
        print(f"\n{DIM}Re-run with --raw-pypdf to see why pypdf's output was rejected.{RESET}")

    if args.out:
        args.out.write_text(result.text)
        print(f"\n  full text written to {args.out} ({len(result.text):,} chars)")

    print(f"\n{DIM}--- text the agent would receive (first {args.chars} chars) ---{RESET}")
    print(result.text[:args.chars] if result.text else f"{RED}(empty){RESET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
