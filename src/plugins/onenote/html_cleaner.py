# src/plugins/onenote/html_cleaner.py

"""
OneNote-specific HTML cleanup.

OneNote exports Markdown files that often contain embedded HTML blocks
(tables, styled spans, images).  This module finds those HTML chunks and
delegates conversion to the generic ``html_to_markdown`` converter, then
applies OneNote-specific post-processing (style stripping, whitespace
normalization).
"""

import re
from bs4 import BeautifulSoup, Tag, NavigableString
from src.ingestion.conversion import convert, ContentType


class OneNoteHTMLCleaner:
    """Clean and normalize OneNote-exported Markdown."""

    # Tags that indicate block-level HTML embedded in Markdown
    _BLOCK_TAGS = frozenset({
        "table", "thead", "tbody", "tr", "td", "th",
        "div", "p", "ul", "ol", "li", "dl", "dt", "dd",
    })
    # Self-closing / inline HTML tags
    _INLINE_TAGS = frozenset({"img", "br", "hr"})

    def clean(self, markdown: str) -> str:
        """Master cleaning pipeline.

        1. Strip style attributes from any HTML tags in the markdown.
        2. Find HTML blocks in the Markdown and convert them.
        3. Convert inline HTML (img, br, hr).
        4. Normalize whitespace.
        """
        # 0. Strip OneNote style noise before any processing
        markdown = re.sub(r'\s+style="[^"]*"', "", markdown)
        markdown = re.sub(r"\s+style='[^']*'", "", markdown)
        # 1. Convert block-level HTML
        markdown = self._replace_html_blocks(markdown)
        # 2. Convert inline HTML (img, br, hr)
        markdown = self._replace_inline_tags(markdown)
        # 3. Strip any remaining bare HTML tags (e.g. leftover <span> wrappers)
        markdown = re.sub(r"</?(?:span|font|mark|u|s|strike|sub|sup|small|big|center|abbr|cite|code|pre|tt|var)[^>]*>", "", markdown)
        # 4. Normalize whitespace
        markdown = self._normalize_whitespace(markdown)
        return markdown

    # ------------------------------------------------------------------

    def _replace_html_blocks(self, text: str) -> str:
        """Find HTML blocks in markdown and convert them via html_to_markdown."""
        # Use a BeautifulSoup parse of the full text to find HTML subtrees.
        # Wrap in a <body> so BS4 can parse mixed markdown+HTML.
        soup = BeautifulSoup(text, "html.parser")

        # Find top-level HTML tags that look like embedded content
        for tag in soup.find_all(True):
            if tag.name in self._BLOCK_TAGS:
                # Only process if this tag is NOT already inside another
                # block tag we'll process (avoid double-conversion)
                if not any(parent.name in self._BLOCK_TAGS for parent in tag.parents):
                    raw_html = str(tag)
                    converted = convert(ContentType.HTML, ContentType.MARKDOWN, raw_html).strip()
                    tag.replace_with(f"\n\n{converted}\n\n")

        return str(soup)

    def _replace_inline_tags(self, text: str) -> str:
        """Convert inline HTML tags (img, br, hr) via html_to_markdown."""
        soup = BeautifulSoup(text, "html.parser")
        for tag in soup.find_all(self._INLINE_TAGS):
            raw_html = str(tag)
            converted = convert(ContentType.HTML, ContentType.MARKDOWN, raw_html).strip()
            tag.replace_with(converted)
        return str(soup)

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r" +", " ", text)
        lines = [line.rstrip() for line in text.split("\n")]
        return "\n".join(lines).strip()