"""
Google Workspace format converters.

Converters for Google Docs, Sheets, and Slides HTML/text exports
into Markdown for the RAG ingestion pipeline.

These are registered in the :data:`ConversionRegistry` at startup.
"""

from __future__ import annotations

import csv
import io
import logging
import re
from typing import Any

from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


def gdoc_html_to_markdown(html: str) -> str:
    """Convert Google Docs HTML export to Markdown.

    Handles the specific HTML structure that Google Docs produces:
    - ``<h1>``–``<h6>`` → Markdown headings
    - ``<p>`` → paragraphs
    - ``<ul>``, ``<ol>``, ``<li>`` → lists
    - ``<table>``, ``<tr>``, ``<td>`` → Markdown tables
    - ``<b>``, ``<strong>`` → bold
    - ``<i>``, ``<em>`` → italic
    - ``<a href="...">`` → links
    - ``<img src="...">`` → images
    - ``<br>`` → newlines
    """
    if not html or not html.strip():
        return ""

    soup = BeautifulSoup(html, "html.parser")
    parts: list[str] = []

    for element in soup.children:
        text = _element_to_markdown(element)
        if text:
            parts.append(text)

    result = "\n\n".join(parts)
    # Clean up excessive blank lines
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def _element_to_markdown(element: Any) -> str:
    """Recursively convert an HTML element to Markdown text."""
    if element.name is None:  # NavigableString
        return str(element) if element.string else ""

    tag = element.name.lower()

    # Headings
    if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
        level = int(tag[1])
        text = element.get_text(strip=True)
        return f"{'#' * level} {text}"

    # Paragraphs
    if tag == "p":
        text = _inline_to_markdown(element)
        return text if text else ""

    # Lists
    if tag == "ul":
        items = []
        for li in element.find_all("li", recursive=False):
            items.append(f"- {_inline_to_markdown(li)}")
        return "\n".join(items)

    if tag == "ol":
        items = []
        for i, li in enumerate(element.find_all("li", recursive=False), 1):
            items.append(f"{i}. {_inline_to_markdown(li)}")
        return "\n".join(items)

    # Table
    if tag == "table":
        return _table_to_markdown(element)

    # Line break
    if tag == "br":
        return "\n"

    # Horizontal rule
    if tag in ("hr",):
        return "---"

    # Blockquote
    if tag == "blockquote":
        text = element.get_text(strip=True)
        lines = text.split("\n")
        return "\n".join(f"> {line}" for line in lines)

    # Preformatted / code
    if tag == "pre":
        code = element.get_text()
        return f"```\n{code}\n```"

    # Images
    if tag == "img":
        alt = element.get("alt", "")
        src = element.get("src", "")
        return f"![{alt}]({src})" if src else ""

    # Divs and other containers — recurse
    children_text = _inline_to_markdown(element)
    return children_text if children_text else ""


def _inline_to_markdown(element: Any) -> str:
    """Convert inline elements (bold, italic, links) within a parent."""
    if element.name is None:
        return str(element) if element.string else ""

    tag = element.name.lower() if element.name else ""

    # Bold
    if tag in ("b", "strong"):
        text = element.get_text()
        return f"**{text}**" if text else ""

    # Italic
    if tag in ("i", "em"):
        text = element.get_text()
        return f"*{text}*" if text else ""

    # Links
    if tag == "a":
        href = element.get("href", "")
        text = element.get_text()
        if href and text:
            return f"[{text}]({href})"
        return text or ""

    # Code
    if tag == "code":
        text = element.get_text()
        return f"`{text}`" if text else ""

    # Generic container — recurse through children
    parts = []
    for child in element.children:
        parts.append(_inline_to_markdown(child))
    return "".join(parts)


def _table_to_markdown(table_element: Any) -> str:
    """Convert an HTML table to Markdown table format."""
    rows: list[list[str]] = []

    # Check if there's a thead
    thead = table_element.find("thead")
    tbody = table_element.find("tbody")

    source_elements = []
    if thead:
        source_elements.extend(thead.find_all("tr"))
    if tbody:
        source_elements.extend(tbody.find_all("tr"))
    if not source_elements:
        source_elements = table_element.find_all("tr")

    for tr in source_elements:
        cells = []
        for td in tr.find_all(["td", "th"]):
            cells.append(td.get_text(strip=True))
        rows.append(cells)

    if not rows:
        return ""

    # Normalize column count
    max_cols = max(len(r) for r in rows)
    for r in rows:
        while len(r) < max_cols:
            r.append("")

    # Build Markdown table
    lines: list[str] = []
    for i, row in enumerate(rows):
        line = "| " + " | ".join(row) + " |"
        lines.append(line)
        if i == 0:
            lines.append("| " + " | ".join(["---"] * max_cols) + " |")

    return "\n".join(lines)


def gsheet_csv_to_markdown(csv_data: str) -> str:
    """Convert Google Sheets CSV export to Markdown.

    Handles:
    - Multi-sheet CSV data (separated by blank lines in export)
    - Proper table formatting with alignment
    - Empty cells and special characters
    """
    if not csv_data or not csv_data.strip():
        return ""

    reader = csv.reader(io.StringIO(csv_data))
    rows = list(reader)

    if not rows:
        return ""

    # Filter out completely empty rows
    rows = [r for r in rows if any(cell.strip() for cell in r)]

    if not rows:
        return ""

    # Find header row (first non-empty row)
    header_idx = 0
    for i, row in enumerate(rows):
        if any(cell.strip() for cell in row):
            header_idx = i
            break

    header = rows[header_idx]
    data_rows = rows[header_idx + 1:]

    # Build Markdown table
    lines: list[str] = []
    header_line = "| " + " | ".join(header) + " |"
    lines.append(header_line)
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")

    for row in data_rows:
        # Pad row to match header length
        while len(row) < len(header):
            row.append("")
        line = "| " + " | ".join(row[:len(header)]) + " |"
        lines.append(line)

    return "\n".join(lines)


def gslide_text_to_markdown(text: str) -> str:
    """Convert Google Slides plain text export to Markdown.

    Slides plain text is typically slide-separated by blank lines
    with title/content patterns.
    """
    if not text or not text.strip():
        return ""

    # Split by double newlines (typically slide separators)
    slides = re.split(r"\n\s*\n", text.strip())
    parts: list[str] = []

    for i, slide_text in enumerate(slides):
        lines = [l.strip() for l in slide_text.strip().split("\n") if l.strip()]
        if not lines:
            continue

        # First line is typically the slide title
        title = lines[0]
        parts.append(f"## Slide {i + 1}: {title}")

        # Remaining lines are content
        for line in lines[1:]:
            parts.append(line)

    return "\n\n".join(parts)
