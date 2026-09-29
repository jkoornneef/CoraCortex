"""
DOCX → Markdown converter.

Extracts paragraphs and tables from a Word document into readable
Markdown.  Headings map from the Word built-in style names (``Heading 1``,
``Title``, …) so structure survives into the RAG corpus.

Requires ``python-docx``; if it is not installed the converter returns an
empty string and the caller skips the file (the shared dispatch treats an
empty conversion as "nothing readable" rather than indexing a bad decode).

Scope note:  only ``.docx`` (OOXML) is handled.  Legacy ``.doc`` is a
different binary format and is intentionally left unsupported.
"""

from __future__ import annotations

import io
import logging

from src.ingestion.binary_io import FileInput, to_stream

logger = logging.getLogger(__name__)

# Word style name (lower) -> Markdown heading level.  ``Title`` is H1 and
# ``Heading 1`` also maps to H1 so both read sensibly side by side.
_STYLE_HEADINGS = {
    "title": 1,
    "heading 1": 1,
    "heading 2": 2,
    "heading 3": 3,
    "heading 4": 4,
    "heading 5": 5,
    "heading 6": 6,
    "subtitle": 2,
}


def docx_to_markdown(file_input: FileInput) -> str:
    """Convert a .docx document to Markdown.

    Parameters
    ----------
    file_input:
        A file path, raw bytes, or an open binary file-like object.

    Returns
    -------
    str
        Paragraph text and tables rendered as Markdown, in document
        order.  Returns an empty string if the file cannot be read.
    """
    try:
        import docx  # python-docx
    except ImportError:
        logger.debug("python-docx not installed — skipping .docx extraction")
        return ""

    stream = to_stream(file_input)
    stream.seek(0)
    payload = stream.getvalue()

    try:
        document = docx.Document(io.BytesIO(payload))
    except Exception as exc:
        logger.debug("Failed to open .docx: %s", exc)
        return ""

    blocks: list[str] = []
    for block in _iter_blocks(document):
        if block[0] == "p":
            rendered = _render_paragraph(block[1])
            if rendered:
                blocks.append(rendered)
        else:  # table
            rendered = _render_table(block[1])
            if rendered:
                blocks.append(rendered)

    return "\n\n".join(blocks).strip()


def _iter_blocks(document):
    """Yield document body blocks in order as ``("p", para)`` / ``("t", table)``.

    ``python-docx`` exposes paragraphs and tables as separate collections;
    this interleaves them so a table is not pulled away from the paragraphs
    that introduce it.
    """
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    body = document.element.body
    for child in body.iterchildren():
        tag = child.tag.split("}")[-1]  # strip the {ns} prefix
        if tag == "p":
            yield "p", Paragraph(child, document)
        elif tag == "tbl":
            yield "t", Table(child, document)


def _paragraph_style_name(paragraph) -> str:
    try:
        return (paragraph.style.name or "").strip().lower()
    except Exception:
        return ""


def _render_paragraph(paragraph) -> str:
    """Render a single paragraph, mapping heading styles to ``#`` levels."""
    text = (paragraph.text or "").strip()
    if not text:
        return ""

    level = _STYLE_HEADINGS.get(_paragraph_style_name(paragraph))
    if level:
        return f"{'#' * level} {text}"

    # A list paragraph keeps its bullet so structure survives.
    style = _paragraph_style_name(paragraph)
    if "list" in style:
        return f"- {text}"
    return text


def _render_table(table) -> str:
    """Render a Word table as a Markdown pipe table."""
    try:
        rows = [[(cell.text or "").strip() for cell in row.cells] for row in table.rows]
    except Exception as exc:
        logger.debug("Failed to read .docx table: %s", exc)
        return ""

    # Drop fully-empty rows.
    rows = [r for r in rows if any(c for c in r)]
    if not rows:
        return ""

    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    header, body = rows[0], rows[1:]

    lines = ["| " + " | ".join(_escape_cell(c) for c in header) + " |"]
    lines.append("| " + " | ".join("---" for _ in range(width)) + " |")
    for row in body:
        lines.append("| " + " | ".join(_escape_cell(c) for c in row) + " |")
    return "\n".join(lines)


def _escape_cell(value: str) -> str:
    """Make a cell safe inside a Markdown table (escape pipes, newlines)."""
    return str(value).replace("|", "\\|").replace("\n", " ").strip()
