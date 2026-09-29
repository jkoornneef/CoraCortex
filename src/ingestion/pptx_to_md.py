"""
PPTX → Markdown converter.

Renders a PowerPoint deck as Markdown: each slide becomes a section, the
slide title a heading, body placeholders become bullet lists that respect
nesting level, tables become pipe tables, and speaker notes are appended
when present.

Design note — why this exists instead of ``pptx2md``
----------------------------------------------------
``pptx2md`` is a capable converter (1.3k stars, Apache-2.0), but it targets
*presentation publishing*: it preserves colours, bold/italic, fuzzy-matched
tables of contents, multi-column detection, and WMF image conversion, and
it writes to a file plus an image directory rather than returning a string.
For ingestion we need the opposite shape — text good enough to embed and
chunk, returned as a string through the shared
:func:`src.ingestion.content_extract.extract_content` dispatch.  The
capability we need from it (``python-pptx``) is a small, actively
maintained dependency; the rest drags in scipy/pydantic/rapidfuzz for
formatting fidelity a vector store cannot use.  This module keeps the same
contract as :mod:`src.ingestion.docx_to_md` and
:mod:`src.ingestion.xlsx_to_md`: ``FileInput`` in, markdown out.

Scope note:  only ``.pptx`` (OOXML) is handled.  Legacy ``.ppt`` is a
different binary format and is intentionally left unsupported.
"""

from __future__ import annotations

import io
import logging

from src.ingestion.binary_io import FileInput, to_stream

logger = logging.getLogger(__name__)

#: Bullet indent per nesting level (PowerPoint ``paragraph.level``).
_INDENT = "  "

#: Slide separator emitted between slides.  A horizontal rule gives the
#: chunker a clean boundary so one chunk rarely straddles two slides.
_SLIDE_RULE = "---"

#: Heading for the per-slide speaker-notes block.
_NOTES_HEADING = "**Speaker notes:**"


def pptx_to_markdown(file_input: FileInput) -> str:
    """Convert a .pptx presentation to Markdown.

    Parameters
    ----------
    file_input:
        A file path, raw bytes, or an open binary file-like object.

    Returns
    -------
    str
        Markdown with one ``## Slide N`` section per slide, containing the
        title, bullet body, any tables, and speaker notes.  Returns an
        empty string when the file cannot be read.
    """
    try:
        from pptx import Presentation
    except ImportError:
        logger.debug("python-pptx not installed — skipping .pptx extraction")
        return ""

    stream = to_stream(file_input)
    stream.seek(0)
    payload = stream.getvalue()

    try:
        presentation = Presentation(io.BytesIO(payload))
    except Exception as exc:
        logger.debug("Failed to open .pptx: %s", exc)
        return ""

    sections: list[str] = []
    try:
        slides = list(presentation.slides)
    except Exception as exc:
        logger.debug("Failed to iterate .pptx slides: %s", exc)
        return ""

    for number, slide in enumerate(slides, start=1):
        body = _render_slide(slide, number)
        if body:
            sections.append(body)

    if not sections:
        return ""
    return f"\n\n{_SLIDE_RULE}\n\n".join(sections)


def _render_slide(slide, number: int) -> str:
    """Render one slide; returns ``""`` when the slide has no content."""
    parts: list[str] = [f"## Slide {number}"]

    title = _slide_title(slide)
    if title:
        parts.append(f"### {title}")

    bullets: list[str] = []
    tables: list[str] = []
    for shape in _iter_shapes(slide.shapes):
        if getattr(shape, "has_table", False):
            rendered = _render_table(shape.table)
            if rendered:
                tables.append(rendered)
            continue
        if not getattr(shape, "has_text_frame", False):
            continue
        # The title was already emitted as a heading; skip its shape body.
        if title and _is_title_shape(shape, title):
            continue
        bullets.extend(_render_text_frame(shape.text_frame))

    if bullets:
        parts.append("\n".join(bullets))
    parts.extend(tables)

    notes = _render_notes(slide)
    if notes:
        parts.append(notes)

    # A slide with only its number and nothing else is not worth indexing.
    return "\n\n".join(parts) if len(parts) > 1 else ""


def _iter_shapes(shapes):
    """Yield shapes, flattening groups so nested text is not lost."""
    for shape in shapes:
        if getattr(shape, "shape_type", None) is not None and hasattr(
            shape, "shapes"
        ):
            # A group shape holds child shapes; recurse so their text counts.
            try:
                yield from _iter_shapes(shape.shapes)
                continue
            except (AttributeError, TypeError):
                pass
        yield shape


def _slide_title(slide) -> str:
    """The slide's title text, or ``""`` when it has none."""
    try:
        title_shape = slide.shapes.title
    except Exception:
        return ""
    if title_shape is None:
        return ""
    return (title_shape.text_frame.text or "").strip()


def _is_title_shape(shape, title: str) -> bool:
    """True when *shape* is the slide's title placeholder."""
    try:
        if not shape.is_placeholder:
            return False
        return shape.placeholder_format.idx == 0
    except Exception:
        return False


def _render_text_frame(text_frame) -> list[str]:
    """Render a text frame's paragraphs as a bullet list.

    Nesting follows PowerPoint's ``paragraph.level`` (0 = top level).
    Non-bullet paragraphs (plain body text) are emitted without a marker so
    they read as prose rather than an empty-looking bullet.
    """
    lines: list[str] = []
    for paragraph in text_frame.paragraphs:
        text = (paragraph.text or "").strip()
        if not text:
            continue
        level = max(0, int(getattr(paragraph, "level", 0) or 0))
        lines.append(f"{_INDENT * level}- {text}")
    return lines


def _render_table(table) -> str:
    """Render a PowerPoint table as a Markdown pipe table."""
    try:
        rows = [
            [(cell.text or "").strip() for cell in row.cells] for row in table.rows
        ]
    except Exception as exc:
        logger.debug("Failed to read .pptx table: %s", exc)
        return ""

    rows = [r for r in rows if any(c for c in r)]
    if not rows:
        return ""

    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    header, body = rows[0], rows[1:]

    lines = ["| " + " | ".join(_escape(c) for c in header) + " |"]
    lines.append("| " + " | ".join("---" for _ in range(width)) + " |")
    for row in body:
        lines.append("| " + " | ".join(_escape(c) for c in row) + " |")
    return "\n".join(lines)


def _render_notes(slide) -> str:
    """Render the slide's speaker notes, or ``""`` when there are none."""
    try:
        if not slide.has_notes_slide:
            return ""
        notes = (slide.notes_slide.notes_text_frame.text or "").strip()
    except Exception as exc:
        logger.debug("Failed to read .pptx notes: %s", exc)
        return ""
    if not notes:
        return ""
    return f"{_NOTES_HEADING} {notes}"


def _escape(value: str) -> str:
    """Make a cell safe inside a Markdown table (escape pipes, newlines)."""
    return str(value).replace("|", "\\|").replace("\n", " ").strip()
