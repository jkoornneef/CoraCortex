"""Tests for Google Workspace format converters."""

from __future__ import annotations

import pytest

from src.ingestion.gdrive_converters import (
    gdoc_html_to_markdown,
    gsheet_csv_to_markdown,
    gslide_text_to_markdown,
)


class TestGdocHtmlToMarkdown:
    """Test Google Docs HTML → Markdown conversion."""

    def test_empty_html(self) -> None:
        assert gdoc_html_to_markdown("") == ""
        assert gdoc_html_to_markdown("  ") == ""

    def test_headings(self) -> None:
        html = "<h1>Title</h1><h2>Subtitle</h2>"
        md = gdoc_html_to_markdown(html)
        assert "# Title" in md
        assert "## Subtitle" in md

    def test_paragraphs(self) -> None:
        html = "<p>Hello world</p><p>Second paragraph</p>"
        md = gdoc_html_to_markdown(html)
        assert "Hello world" in md
        assert "Second paragraph" in md

    def test_bold(self) -> None:
        html = "<p>This is <b>bold</b> text</p>"
        md = gdoc_html_to_markdown(html)
        assert "**bold**" in md

    def test_italic(self) -> None:
        html = "<p>This is <i>italic</i> text</p>"
        md = gdoc_html_to_markdown(html)
        assert "*italic*" in md

    def test_links(self) -> None:
        html = '<p>Visit <a href="https://example.com">Example</a></p>'
        md = gdoc_html_to_markdown(html)
        assert "[Example](https://example.com)" in md

    def test_unordered_list(self) -> None:
        html = "<ul><li>Item 1</li><li>Item 2</li></ul>"
        md = gdoc_html_to_markdown(html)
        assert "- Item 1" in md
        assert "- Item 2" in md

    def test_ordered_list(self) -> None:
        html = "<ol><li>First</li><li>Second</li></ol>"
        md = gdoc_html_to_markdown(html)
        assert "1. First" in md
        assert "2. Second" in md

    def test_table(self) -> None:
        html = """
        <table>
            <tr><th>Name</th><th>Age</th></tr>
            <tr><td>Alice</td><td>30</td></tr>
            <tr><td>Bob</td><td>25</td></tr>
        </table>
        """
        md = gdoc_html_to_markdown(html)
        assert "| Name | Age |" in md
        assert "| --- | --- |" in md
        assert "| Alice | 30 |" in md
        assert "| Bob | 25 |" in md

    def test_blockquote(self) -> None:
        html = "<blockquote>A wise quote</blockquote>"
        md = gdoc_html_to_markdown(html)
        assert "> A wise quote" in md

    def test_code_block(self) -> None:
        html = "<pre>print('hello')</pre>"
        md = gdoc_html_to_markdown(html)
        assert "```" in md
        assert "print('hello')" in md

    def test_line_break(self) -> None:
        html = "<p>Line 1<br>Line 2</p>"
        md = gdoc_html_to_markdown(html)
        assert "Line 1" in md
        assert "Line 2" in md

    def test_complex_document(self) -> None:
        html = """
        <h1>Project Plan</h1>
        <p>This is the <b>main</b> plan.</p>
        <h2>Timeline</h2>
        <ul>
            <li>Phase 1: <i>Research</i></li>
            <li>Phase 2: Implementation</li>
        </ul>
        <p>See <a href="https://example.com">details</a>.</p>
        """
        md = gdoc_html_to_markdown(html)
        assert "# Project Plan" in md
        assert "**main**" in md
        assert "## Timeline" in md
        assert "- Phase 1:" in md
        assert "*Research*" in md
        assert "[details](https://example.com)" in md


class TestGsheetCsvToMarkdown:
    """Test Google Sheets CSV → Markdown table conversion."""

    def test_empty_csv(self) -> None:
        assert gsheet_csv_to_markdown("") == ""
        assert gsheet_csv_to_markdown("  ") == ""

    def test_simple_table(self) -> None:
        csv_data = "Name,Age,City\nAlice,30,NYC\nBob,25,LA"
        md = gsheet_csv_to_markdown(csv_data)
        assert "| Name | Age | City |" in md
        assert "| --- | --- | --- |" in md
        assert "| Alice | 30 | NYC |" in md
        assert "| Bob | 25 | LA |" in md

    def test_single_column(self) -> None:
        csv_data = "Item\nApple\nBanana"
        md = gsheet_csv_to_markdown(csv_data)
        assert "| Item |" in md
        assert "| Apple |" in md
        assert "| Banana |" in md

    def test_special_characters(self) -> None:
        csv_data = 'Name,Notes\n"John, Jr.","Has a \"comma\""\nJane,Normal'
        md = gsheet_csv_to_markdown(csv_data)
        assert "John" in md
        assert "Jane" in md


class TestGslideTextToMarkdown:
    """Test Google Slides plain text → Markdown conversion."""

    def test_empty_text(self) -> None:
        assert gslide_text_to_markdown("") == ""
        assert gslide_text_to_markdown("  ") == ""

    def test_single_slide(self) -> None:
        text = "Introduction\nWelcome to the presentation\nThis is slide 1"
        md = gslide_text_to_markdown(text)
        assert "## Slide 1: Introduction" in md
        assert "Welcome to the presentation" in md

    def test_multiple_slides(self) -> None:
        text = "Title 1\nContent 1\n\nTitle 2\nContent 2"
        md = gslide_text_to_markdown(text)
        assert "## Slide 1: Title 1" in md
        assert "## Slide 2: Title 2" in md
        assert "Content 1" in md
        assert "Content 2" in md

    def test_blank_lines_separate_slides(self) -> None:
        text = "Slide A\nDetails A\n\n\n\nSlide B\nDetails B"
        md = gslide_text_to_markdown(text)
        assert "Slide A" in md
        assert "Slide B" in md
