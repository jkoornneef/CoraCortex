"""
Generic HTML → Markdown converter.

Preserves headings, tables, bold, italic, links, images, and lists.
Designed to be called by any file-type handler that encounters HTML
(e.g. the OneNote plugin extracting embedded HTML from Markdown, or a
standalone HTML file ingester).

Dependencies: beautifulsoup4, pandas, tabulate (all already in requirements.txt).
"""

from __future__ import annotations

import re

from bs4 import BeautifulSoup, NavigableString, Tag
import pandas as pd


def html_to_markdown(html: str) -> str:
    """Convert an HTML fragment to Markdown.

    This is the single entry point for all HTML→Markdown conversion in the
    ingestion pipeline.  It handles:

    * Headings ``<h1>``–``<h6>``
    * Bold ``<strong>``/``<b>``, italic ``<em>``/``<i>``
    * Links ``<a href>``, images ``<img src>``
    * Tables ``<table>`` (via pandas for robust parsing)
    * Ordered and unordered lists
    * Paragraphs, line breaks, horizontal rules
    * Inline code ``<code>``
    * Strips all remaining tags and collapses whitespace

    Parameters
    ----------
    html : str
        A fragment of HTML (may be a full document or a snippet embedded
        inside a Markdown file, as OneNote exports often produce).

    Returns
    -------
    str
        Clean Markdown text.
    """
    if not html or not html.strip():
        return ""

    soup = BeautifulSoup(html, "html.parser")

    _convert_tables_to_markdown(soup)
    text = _render(soup)

    # Collapse runs of blank lines to at most two newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse runs of spaces (but not newlines)
    text = re.sub(r"[^\S\n]+", " ", text)
    # Strip trailing whitespace per line
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    # Strip leading/trailing whitespace overall
    text = text.strip()

    return text


# ---------------------------------------------------------------------------
# Internal helpers — tree→markdown rendering
# ---------------------------------------------------------------------------

def _render(node) -> str:
    """Recursively render a BS4 node (or tree) to a Markdown string."""
    parts: list[str] = []
    for child in node.children:
        if isinstance(child, NavigableString):
            parts.append(str(child))
        elif isinstance(child, Tag):
            parts.append(_render_tag(child))
    return "".join(parts)


def _render_tag(tag: Tag) -> str:
    name = tag.name.lower()

    if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
        level = int(name[1])
        inner = _render(tag).strip()
        return f"\n\n{'#' * level} {inner}\n\n"

    if name in ("strong", "b"):
        return f"**{_render(tag)}**"

    if name in ("em", "i"):
        return f"*{_render(tag)}*"

    if name == "code":
        return f"`{_render(tag).strip()}`"

    if name == "a":
        href = tag.get("href", "")
        inner = _render(tag).strip()
        return f"[{inner}]({href})" if href else inner

    if name == "img":
        src = tag.get("src", "")
        alt = tag.get("alt", "")
        return f"![{alt}]({src})" if src else ""

    if name == "br":
        return "\n"

    if name == "hr":
        return "\n\n---\n\n"

    if name == "p":
        inner = _render(tag)
        return f"\n\n{inner}\n\n"

    if name == "ul":
        items = []
        for li in tag.find_all("li", recursive=False):
            items.append(f"- {_render(li).strip()}")
        return "\n\n" + "\n".join(items) + "\n\n"

    if name == "ol":
        items = []
        for idx, li in enumerate(tag.find_all("li", recursive=False), start=1):
            items.append(f"{idx}. {_render(li).strip()}")
        return "\n\n" + "\n".join(items) + "\n\n"

    if name == "table":
        # Already converted by _convert_tables_to_markdown; just render children
        return _render(tag)

    # Default: recurse into children (handles div, span, etc.)
    return _render(tag)


# ---------------------------------------------------------------------------
# Table conversion (done before tree rendering)
# ---------------------------------------------------------------------------

def _convert_tables_to_markdown(soup: BeautifulSoup) -> None:
    """Replace every ``<table>`` with a Markdown table string."""
    for table in soup.find_all("table"):
        try:
            dfs = pd.read_html(str(table))
            if not dfs:
                table.replace_with(NavigableString("\n"))
                continue
            md_parts = []
            for df in dfs:
                md_parts.append(df.to_markdown(index=False))
            table.replace_with(NavigableString("\n\n" + "\n\n".join(md_parts) + "\n\n"))
        except Exception:
            # pandas/lxml unavailable or table malformed — pure BS4 fallback
            table.replace_with(NavigableString(_table_to_plain_markdown(table)))


def _table_to_plain_markdown(table: Tag) -> str:
    """Best-effort table→markdown without pandas."""
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells = []
        for cell in tr.find_all(["th", "td"]):
            cells.append(cell.get_text(strip=True))
        rows.append(cells)
    if not rows:
        return ""
    # Ensure uniform column count
    ncols = max(len(r) for r in rows)
    rows = [r + [""] * (ncols - len(r)) for r in rows]
    lines = []
    for i, row in enumerate(rows):
        lines.append("| " + " | ".join(row) + " |")
        if i == 0:
            lines.append("|" + "|".join(["---"] * ncols) + "|")
    return "\n".join(lines)
