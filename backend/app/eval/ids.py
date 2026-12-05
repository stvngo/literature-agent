"""Paper identity: pulling comparable ids out of a node, and matching papers.

A graph node's id is prefixed (`s2:` / `arxiv:` / `doi:` / `title:`). Newer
pipeline versions may also carry explicit `s2_id` / `arxiv_id` / `doi` fields;
those are used when present (via getattr, so this works against both shapes).

Matching order is s2 id, then arXiv id, then DOI, then normalised title — the
strongest identifier both sides have wins.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from app.models.schemas import normalize_title

_ARXIV_VERSION = re.compile(r"v\d+$")
_ARXIV_DOI = re.compile(r"^10\.48550/arxiv\.(.+)$")
# Short titles ("Introduction", "Attention") collide across papers, so a title
# only counts as an identifier when it is at least this long once normalised.
MIN_TITLE_CHARS = 15


def norm_arxiv(value: str | None) -> str | None:
    if not value:
        return None
    text = value.strip().lower()
    for prefix in ("arxiv:", "https://arxiv.org/abs/", "http://arxiv.org/abs/"):
        if text.startswith(prefix):
            text = text[len(prefix):]
    text = _ARXIV_VERSION.sub("", text)
    return text or None


def norm_doi(value: str | None) -> str | None:
    if not value:
        return None
    text = value.strip().lower()
    for prefix in ("doi:", "https://doi.org/", "http://doi.org/", "https://dx.doi.org/"):
        if text.startswith(prefix):
            text = text[len(prefix):]
    return text or None


def norm_s2(value: str | None) -> str | None:
    if not value:
        return None
    text = value.strip()
    if text.startswith("s2:"):
        text = text[3:]
    return text.lower() or None


@dataclass
class PaperKey:
    """Every identifier we know for one paper, normalised."""

    s2: str | None = None
    arxiv: str | None = None
    doi: str | None = None
    title: str | None = None
    extra_s2: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        # arXiv-minted DOIs (10.48550/arXiv.<id>) are the arXiv id in disguise.
        if self.doi and not self.arxiv:
            match = _ARXIV_DOI.match(self.doi)
            if match:
                self.arxiv = norm_arxiv(match.group(1))

    def s2_ids(self) -> set[str]:
        ids = set(self.extra_s2)
        if self.s2:
            ids.add(self.s2)
        return ids


def key_from_node(node: Any, resolved_s2: str | None = None) -> PaperKey:
    """Identifiers for a `PaperNode` (or anything shaped like one).

    `resolved_s2` is an S2 paperId learned separately (e.g. from the reference
    fetch), for nodes whose own id is an arXiv id or DOI.
    """
    node_id: str = getattr(node, "id", "") or ""
    s2 = getattr(node, "s2_id", None)
    arxiv = getattr(node, "arxiv_id", None)
    doi = getattr(node, "doi", None)
    if node_id.startswith("s2:") and not s2:
        s2 = node_id[3:]
    elif node_id.startswith("arxiv:") and not arxiv:
        arxiv = node_id[6:]
    elif node_id.startswith("doi:") and not doi:
        doi = node_id[4:]
    key = PaperKey(
        s2=norm_s2(s2),
        arxiv=norm_arxiv(arxiv),
        doi=norm_doi(doi),
        title=normalize_title(getattr(node, "title", "") or "") or None,
    )
    if resolved_s2:
        key.extra_s2.add(norm_s2(resolved_s2) or "")
        key.extra_s2.discard("")
    return key


def key_from_record(record: dict[str, Any]) -> PaperKey:
    """Identifiers for a benchmark record ({s2_id, arxiv_id, doi, title})."""
    return PaperKey(
        s2=norm_s2(record.get("s2_id")),
        arxiv=norm_arxiv(record.get("arxiv_id")),
        doi=norm_doi(record.get("doi")),
        title=normalize_title(record.get("title") or "") or None,
    )


def s2_lookup_id(node: Any) -> str | None:
    """The id to send to S2's /paper/batch for this node, or None if it has none."""
    key = key_from_node(node)
    if key.s2:
        return key.s2
    if key.arxiv:
        return f"ARXIV:{key.arxiv}"
    if key.doi:
        return f"DOI:{key.doi}"
    return None


class PaperIndex:
    """Lookup of a set of records by any of their identifiers."""

    def __init__(self, records: Iterable[dict[str, Any]]) -> None:
        self.records = list(records)
        self._by: dict[str, dict[str, int]] = {"s2": {}, "arxiv": {}, "doi": {}, "title": {}}
        for index, record in enumerate(self.records):
            key = key_from_record(record)
            for kind in ("s2", "arxiv", "doi", "title"):
                value = getattr(key, kind)
                if kind == "title" and value and len(value) < MIN_TITLE_CHARS:
                    continue
                if value:
                    self._by[kind].setdefault(value, index)

    def find(self, key: PaperKey) -> int | None:
        """Index of the matching record, trying s2 → arXiv → DOI → title."""
        for s2 in sorted(key.s2_ids()):
            if s2 in self._by["s2"]:
                return self._by["s2"][s2]
        for kind in ("arxiv", "doi", "title"):
            value = getattr(key, kind)
            if kind == "title" and value and len(value) < MIN_TITLE_CHARS:
                continue
            if value and value in self._by[kind]:
                return self._by[kind][value]
        return None
