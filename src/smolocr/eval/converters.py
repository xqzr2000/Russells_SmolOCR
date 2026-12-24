"""Strict single-table conversion for Paddle-style OTSL and SmolDocling DocTags."""

from __future__ import annotations

import re

from smolocr.eval.tables import canonical_html

_MARKER = re.compile(r"<(fcel|ecel|lcel|ucel|xcel|ched|rhed|srow)>")
_LOCATIONS = re.compile(r"(?:<loc_[0-9]+>\s*){4}")
_ANCHORS = {"fcel", "ecel", "ched", "rhed", "srow"}


def _grid(otsl: str):
    """Check the lexical contract before Docling can discard unknown tokens or pad rows."""
    lines = otsl.strip().removesuffix("<nl>").split("<nl>")
    grid = []
    for line in lines:
        prefix, *parts = _MARKER.split(line)
        if prefix.strip() or not parts:
            raise ValueError("Expected OTSL cell markers in each row")
        row = []
        for token, text in zip(parts[::2], parts[1::2], strict=True):
            text = text.strip()
            if "<" in text or bool(text) != (token in _ANCHORS - {"ecel"}):
                raise ValueError(f"Unsupported markup or invalid content after <{token}>")
            row.append((token, text))
        if grid and len(row) != len(grid[0]):
            raise ValueError("Ragged OTSL rows")
        grid.append(row)
    return grid


def _check_spans(grid, cells):
    """Reject orphan extensions, overlapping spans, missing cells and lossy parsing."""
    covered = set()
    for cell in cells:
        y, x = cell.start_row_offset_idx, cell.start_col_offset_idx
        if grid[y][x][0] not in _ANCHORS or grid[y][x][1] != cell.text:
            raise ValueError("Docling changed cell content")
        for i in range(y, y + cell.row_span):
            for j in range(x, x + cell.col_span):
                if (i, j) in covered:
                    raise ValueError("Overlapping OTSL cells")
                covered.add((i, j))
                if (i, j) == (y, x):
                    continue
                token = grid[i][j][0]
                # Docling can mark the entire 2D extension with xcel.
                if token == "xcel" and cell.row_span > 1 and cell.col_span > 1:
                    continue
                if (i == y and token == "lcel") or (j == x and token == "ucel"):
                    continue
                raise ValueError("Invalid OTSL merge")
    if len(covered) != len(grid) * len(grid[0]):
        raise ValueError("Unattached OTSL extension")


def _convert(otsl: str) -> str:
    from docling_core.types.doc import DoclingDocument
    from docling_core.types.doc.document import DocTagsDocument

    grid = _grid(otsl)
    tags = DocTagsDocument.from_doctags_and_image_pairs([f"<otsl>{otsl}</otsl>"], images=None)
    try:
        doc = DoclingDocument.load_from_doctags(tags)
        if len(doc.tables) != 1:
            raise ValueError("Docling did not recover exactly one table")
        table = doc.tables[0]
        _check_spans(grid, table.data.table_cells)
        return canonical_html(table.export_to_html(doc=doc))
    except IndexError as exc:
        raise ValueError("Invalid OTSL cell coordinates") from exc


def otsl_to_html(otsl: str) -> str:
    """Raw OTSL, with an optional final <nl>. Do not pass a whole DocTags page."""
    return _convert(otsl.strip())


def doctags_to_html(doctags: str) -> str:
    """Accept one <otsl> region with optional document wrapper and location quartets."""
    tags = doctags.strip()
    if tags.startswith("<doctag>") and tags.endswith("</doctag>"):
        tags = tags.removeprefix("<doctag>").removesuffix("</doctag>").strip()
    if not tags.startswith("<otsl>") or not tags.endswith("</otsl>") or tags.count("<otsl>") != 1:
        raise ValueError("Expected one isolated <otsl> DocTags table")
    content = tags.removeprefix("<otsl>").removesuffix("</otsl>").strip()
    content = _LOCATIONS.sub("", content, count=1) if content.startswith("<loc_") else content
    content = re.sub(r"(<(?:fcel|ched|rhed|srow)>)" + _LOCATIONS.pattern, r"\1", content)
    return _convert(content)


def detect_table_format(raw: str) -> str:
    """Detect by syntax, never by the name of the model."""
    start = raw.lstrip()
    if start.lower().startswith(("<table", "<html", "<body", "<!doctype html")):
        return "html"
    if start.startswith(("<doctag>", "<otsl>")):
        return "doctags"
    if _MARKER.match(start):
        return "otsl"
    raise ValueError("Unsupported table format")


def table_to_html(raw: str, format: str = "auto") -> str:
    """Return the same canonical HTML representation for all supported inputs."""
    converters = {"html": canonical_html, "otsl": otsl_to_html, "doctags": doctags_to_html}
    if format == "auto":
        format = detect_table_format(raw)
    if format not in converters:
        raise ValueError(f"Unsupported table format: {format}")
    return converters[format](raw)
