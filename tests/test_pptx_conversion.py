"""Tests for the PPTX → Markdown converter.

``src/ingestion/pptx_to_md.py`` renders a deck as Markdown through the
shared conversion dispatch.  These tests build real ``.pptx`` packages with
``python-pptx`` (no fixtures on disk) and assert the output shape the
chunker and retriever depend on: per-slide sections, preserved bullet
nesting, tables, and speaker notes.
"""

from __future__ import annotations

import io

from src.ingestion.content_extract import extract_content
from src.ingestion.pptx_to_md import pptx_to_markdown


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def _deck(*slides):
    """Build a .pptx from a list of (layout_index, builder) pairs."""
    from pptx import Presentation

    presentation = Presentation()
    for layout_index, build in slides:
        slide = presentation.slides.add_slide(
            presentation.slide_layouts[layout_index]
        )
        build(slide)
    buffer = io.BytesIO()
    presentation.save(buffer)
    return buffer.getvalue()


def _bullets_slide(slide):
    slide.shapes.title.text = "Quarterly Review"
    frame = slide.placeholders[1].text_frame
    frame.text = "Revenue up 12%"
    for level, text in [(1, "EMEA led"), (2, "Germany +30%"), (0, "Costs flat")]:
        paragraph = frame.add_paragraph()
        paragraph.text = text
        paragraph.level = level


def _notes_slide(slide):
    slide.shapes.title.text = "Forecast"
    slide.placeholders[1].text_frame.text = "Q3 looks strong"
    slide.notes_slide.notes_text_frame.text = "Mention the churn number."


def _table_slide(slide):
    from pptx.util import Emu

    table = slide.shapes.add_table(
        2, 2, Emu(0), Emu(0), Emu(3_000_000), Emu(1_000_000)
    ).table
    table.cell(0, 0).text = "Region"
    table.cell(0, 1).text = "Total"
    table.cell(1, 0).text = "EMEA"
    table.cell(1, 1).text = "1200"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_slide_becomes_a_numbered_section():
    markdown = pptx_to_markdown(_deck((1, _bullets_slide)))
    assert "## Slide 1" in markdown
    assert "### Quarterly Review" in markdown


def test_bullet_nesting_is_preserved():
    markdown = pptx_to_markdown(_deck((1, _bullets_slide)))
    lines = markdown.splitlines()
    assert "- Revenue up 12%" in lines
    assert "  - EMEA led" in lines
    assert "    - Germany +30%" in lines
    # Back at top level — indentation must not leak from the previous line.
    assert "- Costs flat" in lines


def test_speaker_notes_are_included():
    markdown = pptx_to_markdown(_deck((1, _notes_slide)))
    assert "**Speaker notes:**" in markdown
    assert "Mention the churn number." in markdown


def test_table_renders_as_a_pipe_table():
    markdown = pptx_to_markdown(_deck((5, _table_slide)))
    assert "| Region | Total |" in markdown
    assert "| --- | --- |" in markdown
    assert "| EMEA | 1200 |" in markdown


def test_multiple_slides_are_separated_by_a_rule():
    markdown = pptx_to_markdown(
        _deck((1, _bullets_slide), (1, _notes_slide))
    )
    assert "## Slide 1" in markdown
    assert "## Slide 2" in markdown
    # A horizontal rule gives the chunker a clean slide boundary.
    assert "---" in markdown


def test_blank_slide_produces_no_section():
    markdown = pptx_to_markdown(_deck((6, lambda slide: None)))
    # A content-free slide should not add an empty "## Slide 1" heading.
    assert markdown == "" or "## Slide" not in markdown


def test_runs_through_the_shared_dispatch():
    """The converter must be reachable by suffix, as email attachments are."""
    markdown = extract_content(
        _deck((1, _bullets_slide)), file_name="Quarterly Review.pptx"
    )
    assert "## Slide 1" in markdown
    assert "Revenue up 12%" in markdown


def test_pipes_in_table_cells_are_escaped():
    from pptx import Presentation
    from pptx.util import Emu

    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[5])
    table = slide.shapes.add_table(
        1, 1, Emu(0), Emu(0), Emu(3_000_000), Emu(1_000_000)
    ).table
    table.cell(0, 0).text = "a|b"
    buffer = io.BytesIO()
    presentation.save(buffer)

    markdown = pptx_to_markdown(buffer.getvalue())
    assert r"a\|b" in markdown


def test_unreadable_input_returns_empty_string():
    assert pptx_to_markdown(b"not a pptx at all") == ""
