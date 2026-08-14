"""Locate and crop a paper's figures, without asking a model where they are.

The intuitive rule — "a figure is the whitespace above its caption" — does not
work on real papers. A plot's axis labels, tick labels and legend are themselves
text runs, so there is no whitespace gap; that rule finds only label-sparse
diagrams and misses every plot.

What actually delimits a figure is the *drawing* content. This walks the page's
drawing objects, clusters their bounding boxes, and names each cluster from the
nearest caption. Everything here is geometry, so it is deterministic, free, and
cacheable independently of the model.
"""

import io
import logging
import re
from ctypes import byref, c_float

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_raw
from PIL import Image, ImageChops
from pydantic import BaseModel
from pypdf import PdfReader

logger = logging.getLogger(__name__)

CAPTION = re.compile(r"^(Figure|Fig\.|Table)\s+(\d+)\s*[:.]")

# Form XObjects matter as much as loose paths: a figure included via
# \includegraphics arrives as a single form, which is how most journal figures
# are embedded. Omitting this type silently misses them.
DRAWING_TYPES = {
    pdfium_raw.FPDF_PAGEOBJ_PATH,
    pdfium_raw.FPDF_PAGEOBJ_IMAGE,
    pdfium_raw.FPDF_PAGEOBJ_SHADING,
    pdfium_raw.FPDF_PAGEOBJ_FORM,
}

SCALE = 3              # ~216 dpi: enough for a model to read axis labels
MERGE_GAP = 18         # points; drawing objects this close belong together
MIN_HEIGHT = 38        # points; thinner clusters are rules and table borders
MIN_WIDTH = 80
CAPTION_REACH = 70     # points; how far to look for the caption naming a cluster
TRIM_PAD = 10          # pixels kept around the trimmed content
MAX_FIGURES = 12       # a runaway page should not produce hundreds of crops


class ExtractedFigure(BaseModel):
    """A cropped figure. `png` is handed to the blob store, never to Mongo."""

    label: str
    page: int
    caption: str = ""
    width: int
    height: int
    png: bytes


def _drawing_boxes(page) -> list[tuple[float, float, float, float]]:
    boxes = []
    for obj in page.get_objects(max_depth=4):
        if obj.type not in DRAWING_TYPES:
            continue
        left, bottom, right, top = c_float(), c_float(), c_float(), c_float()
        # PdfObject has no get_pos(); the bounds come from the raw binding.
        if pdfium_raw.FPDFPageObj_GetBounds(
            obj.raw, byref(left), byref(bottom), byref(right), byref(top)
        ):
            boxes.append((left.value, bottom.value, right.value, top.value))
    return boxes


def _cluster(boxes: list[tuple[float, float, float, float]]) -> list[dict]:
    """Merge drawing boxes whose vertical extents touch into figure regions."""
    clusters: list[dict] = []
    for x0, y0, x1, y1 in sorted(boxes, key=lambda b: -b[3]):
        for c in clusters:
            if y1 >= c["y0"] - MERGE_GAP and y0 <= c["y1"] + MERGE_GAP:
                c["x0"], c["y0"] = min(c["x0"], x0), min(c["y0"], y0)
                c["x1"], c["y1"] = max(c["x1"], x1), max(c["y1"], y1)
                break
        else:
            clusters.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1})

    # Merging is order-dependent, so repeat until nothing more combines.
    merged = True
    while merged:
        merged = False
        for i, a in enumerate(clusters):
            for b in clusters[i + 1 :]:
                if a["y1"] >= b["y0"] - MERGE_GAP and a["y0"] <= b["y1"] + MERGE_GAP:
                    b["x0"], b["y0"] = min(a["x0"], b["x0"]), min(a["y0"], b["y0"])
                    b["x1"], b["y1"] = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
                    clusters.remove(a)
                    merged = True
                    break
            if merged:
                break
    return clusters


def _text_runs(page) -> list[dict]:
    runs: list[dict] = []

    def visitor(text, cm, tm, font_dict, font_size):
        stripped = text.strip()
        if stripped:
            runs.append({"text": stripped, "x": tm[4], "y": tm[5]})

    page.extract_text(visitor_text=visitor)
    return runs


def _captions(runs: list[dict]) -> list[dict]:
    found = []
    for run in runs:
        match = CAPTION.match(run["text"])
        if not match:
            continue
        # A caption starts its line. Without this, a sentence such as
        # "…as shown in Figure 3. This summarises…" is read as a caption.
        if any(
            other is not run
            and abs(other["y"] - run["y"]) < 2.5
            and other["x"] < run["x"] - 1
            for other in runs
        ):
            continue
        # Gather the caption's own lines for context to send with the image.
        lines = [
            r
            for r in runs
            if run["y"] - 26 <= r["y"] <= run["y"] + 1
        ]
        text = " ".join(r["text"] for r in sorted(lines, key=lambda r: (-r["y"], r["x"])))
        found.append(
            {
                "label": match.group(0).rstrip(":. "),
                "y": run["y"],
                "caption": " ".join(text.split())[:400],
            }
        )
    return found


def _assign_captions(regions: list[dict], captions: list[dict]) -> list[tuple[dict, dict]]:
    """Pair each region with the caption that names it, one caption per region.

    Nearest-caption-wins independently is not enough: on a page holding two
    tables, both regions can pick the same caption, which mislabels one of them
    and — because the label becomes the storage key — makes the second crop
    overwrite the first. Matching greedily from the closest pair outwards, with
    each caption consumed once, keeps labels unique.

    A region left without a caption is dropped, which is what rejects footnote
    rules and inline maths.
    """
    pairs = []
    for region in regions:
        for caption in captions:
            gap = min(
                abs(region["y0"] - caption["y"]), abs(caption["y"] - region["y1"])
            )
            if gap < CAPTION_REACH:
                pairs.append((gap, region, caption))

    matched: list[tuple[dict, dict]] = []
    used_regions, used_captions = [], []
    for _gap, region, caption in sorted(pairs, key=lambda p: p[0]):
        if any(r is region for r in used_regions):
            continue
        if any(c is caption for c in used_captions):
            continue
        used_regions.append(region)
        used_captions.append(caption)
        matched.append((region, caption))
    return matched


def _trim_white(image: Image.Image) -> Image.Image:
    box = ImageChops.invert(image.convert("L")).getbbox()
    if not box:
        return image
    left, upper, right, lower = box
    return image.crop(
        (
            max(0, left - TRIM_PAD),
            max(0, upper - TRIM_PAD),
            min(image.width, right + TRIM_PAD),
            min(image.height, lower + TRIM_PAD),
        )
    )


def extract_figures(pdf_bytes: bytes) -> list[ExtractedFigure]:
    """Crop every captioned figure. Synchronous and CPU-bound: call in a thread."""
    figures: list[ExtractedFigure] = []
    seen_labels: set[str] = set()
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        document = pdfium.PdfDocument(pdf_bytes)
    except Exception as exc:
        logger.warning("could not open PDF for figure extraction: %s", exc)
        return []

    for index, pypdf_page in enumerate(reader.pages):
        if len(figures) >= MAX_FIGURES:
            break
        try:
            pdfium_page = document[index]
            regions = [
                c
                for c in _cluster(_drawing_boxes(pdfium_page))
                if c["y1"] - c["y0"] >= MIN_HEIGHT and c["x1"] - c["x0"] >= MIN_WIDTH
            ]
            if not regions:
                continue

            captions = _captions(_text_runs(pypdf_page))
            page_width = float(pypdf_page.mediabox.width)
            page_height = float(pypdf_page.mediabox.height)
            rendered = pdfium_page.render(scale=SCALE).to_pil()
        except Exception as exc:
            logger.warning("figure extraction failed on page %s: %s", index + 1, exc)
            continue

        matched = _assign_captions(regions, captions)
        for region, caption in sorted(matched, key=lambda m: -m[0]["y1"]):
            crop = _trim_white(
                rendered.crop(
                    (
                        int(max(0.0, region["x0"] - 4) * SCALE),
                        int(max(0.0, page_height - region["y1"] - 4) * SCALE),
                        int(min(page_width, region["x1"] + 4) * SCALE),
                        int(min(page_height, page_height - region["y0"] + 4) * SCALE),
                    )
                )
            )
            if crop.width < 60 or crop.height < 40:
                continue

            # A label is the storage key, so the same one twice would overwrite
            # a crop. Across pages this means a continuation; keep the first.
            if caption["label"] in seen_labels:
                continue
            seen_labels.add(caption["label"])

            buffer = io.BytesIO()
            crop.save(buffer, format="PNG", optimize=True)
            figures.append(
                ExtractedFigure(
                    label=caption["label"],
                    page=index + 1,
                    caption=caption["caption"],
                    width=crop.width,
                    height=crop.height,
                    png=buffer.getvalue(),
                )
            )

    return figures
