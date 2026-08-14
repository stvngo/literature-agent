"""Figure location and cropping.

The fixtures are PDFs built byte by byte in the test, so the suite does not
depend on a paper being present in the working tree.
"""

from pathlib import Path

import pytest

from app.services.figures import CAPTION, extract_figures

REPO_PAPER = Path(__file__).resolve().parents[2] / "CollaborativeFiltering.pdf"


def build_pdf(content: str, width: int = 300, height: int = 300) -> bytes:
    """Assemble a one-page PDF around a content stream, with a valid xref."""
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        (
            f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 {width} {height}]"
            f"/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>"
        ).encode(),
        f"<</Length {len(content)}>>\nstream\n{content}\nendstream".encode(),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"

    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<</Size {len(objects) + 1}/Root 1 0 R>>\nstartxref\n{xref_at}\n%%EOF\n"
    ).encode()
    return bytes(out)


def text_at(x: int, y: int, body: str) -> str:
    return f"BT /F1 10 Tf {x} {y} Td ({body}) Tj ET\n"


# ---------- caption recognition ----------


@pytest.mark.parametrize(
    "line,expected",
    [
        ("Figure 1: Validation metrics", "Figure 1"),
        ("Fig. 2. A taxonomy", "Fig. 2"),
        ("Table 3: Results", "Table 3"),
        ("Figures show that", None),
        ("Figure one: spelled out", None),
        ("In Figure 3 we see", None),
    ],
)
def test_caption_pattern(line, expected):
    match = CAPTION.match(line)
    assert (match.group(0).rstrip(":. ") if match else None) == expected


# ---------- geometry ----------


def test_captioned_drawing_becomes_a_figure():
    pdf = build_pdf(
        "0.5 0.5 0.5 rg\n50 150 200 100 re f\n"
        + text_at(50, 130, "Figure 1: A test figure")
        + text_at(50, 60, "Body text well below the figure.")
    )
    figures = extract_figures(pdf)

    assert len(figures) == 1
    figure = figures[0]
    assert figure.label == "Figure 1"
    assert figure.page == 1
    assert "A test figure" in figure.caption
    assert figure.png.startswith(b"\x89PNG")
    assert figure.width > 60 and figure.height > 40


def test_drawing_without_a_caption_is_ignored():
    """A footnote rule or inline-maths glyph must not yield a crop of body text."""
    pdf = build_pdf(
        "0.5 0.5 0.5 rg\n50 150 200 100 re f\n"
        + text_at(50, 40, "Ordinary prose far from the drawing.")
    )
    assert extract_figures(pdf) == []


def test_sentence_reference_is_not_a_caption():
    """'…as shown in Figure 3. This…' is prose, not a caption."""
    pdf = build_pdf(
        "0.5 0.5 0.5 rg\n50 150 200 100 re f\n"
        + text_at(20, 130, "As shown in ")
        + text_at(90, 130, "Figure 3. This summarises the result.")
    )
    assert extract_figures(pdf) == []


def test_thin_rule_is_not_a_figure():
    """Table borders and footnote separators are below the height floor."""
    pdf = build_pdf(
        "0 0 0 rg\n50 200 200 2 re f\n" + text_at(50, 180, "Figure 1: too thin to be real")
    )
    assert extract_figures(pdf) == []


def test_a_broken_pdf_returns_nothing_rather_than_raising():
    assert extract_figures(b"not a pdf at all") == []
    assert extract_figures(b"") == []


# ---------- the real paper, when it is present ----------


@pytest.mark.skipif(not REPO_PAPER.exists(), reason="sample paper not in the repo")
def test_real_paper_yields_its_three_figures():
    figures = extract_figures(REPO_PAPER.read_bytes())
    assert [f.label for f in figures] == ["Figure 1", "Figure 2", "Figure 3"]
    assert [f.page for f in figures] == [4, 5, 9]
    # Legible enough for a model to read axis labels.
    assert all(f.width >= 700 and f.height >= 250 for f in figures)
    assert all(f.caption.startswith(f.label) for f in figures)
