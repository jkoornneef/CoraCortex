"""
Centralized conversion multiplexer.

Every content-type conversion (HTML→Markdown, PDF→Text, …) is registered
as a handler and looked up by ``(input_type, output_type)`` at call time.

Usage::

    from src.ingestion.conversion import convert, ContentType

    markdown = convert(ContentType.HTML, ContentType.MARKDOWN, raw_html)

Registering a handler (done once at startup)::

    from src.ingestion.conversion import registry, ContentType
    from src.ingestion.html_to_md import html_to_markdown

    registry.register(
        input_type=ContentType.HTML,
        output_type=ContentType.MARKDOWN,
        handler=html_to_markdown,
        name="html_to_md",
    )
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

from src.ingestion.binary_io import FileInput

logger = logging.getLogger(__name__)

# A converter may receive decoded text (HTML, Markdown) or a binary source
# (a file path, raw bytes, or an open binary stream) for formats like PDF,
# images, and audio.
ConversionInput = str | FileInput


# ---------------------------------------------------------------------------
# Content-type enums
# ---------------------------------------------------------------------------

class ContentType(str, Enum):
    """Canonical identifiers for every content type the system handles."""

    HTML = "html"
    MARKDOWN = "markdown"
    PDF = "pdf"
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    EXIF = "exif"          # structured metadata extracted from images
    MP3_TAGS = "mp3_tags"  # structured metadata extracted from audio
    EMAIL = "email"        # RFC 5322 email messages
    DOCUMENT = "document"      # Word .docx
    SPREADSHEET = "spreadsheet"  # Excel .xlsx
    PRESENTATION = "presentation"  # PowerPoint .pptx
    # Extensible — add new types as file-type handlers are added.


# ---------------------------------------------------------------------------
# Handler protocol
# ---------------------------------------------------------------------------

class ConversionFn(Protocol):
    """Any callable that converts raw data of one type to another.

    Text-based handlers (HTML→MD) accept ``str``. Binary-sourced handlers
    (PDF, image EXIF, MP3 tags) accept ``ConversionInput`` — a path, raw
    bytes, or an open binary stream — and normalize it internally via
    :func:`src.ingestion.binary_io.to_stream`.
    """

    def __call__(self, data: ConversionInput) -> str: ...


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

@dataclass
class _HandlerEntry:
    input_type: ContentType
    output_type: ContentType
    handler: ConversionFn
    name: str
    enabled: bool = True


class ConversionRegistry:
    """A lookup table mapping ``(input_type, output_type)`` → handler.

    Multiple handlers can be registered for the same conversion pair.
    The **first enabled** handler wins (priority = insertion order).
    """

    def __init__(self) -> None:
        self._handlers: list[_HandlerEntry] = []

    # -- registration ------------------------------------------------------

    def register(
        self,
        input_type: ContentType,
        output_type: ContentType,
        handler: ConversionFn,
        name: str = "",
        enabled: bool = True,
    ) -> None:
        """Register a conversion handler.

        Parameters
        ----------
        input_type:
            The source content type (e.g. ``ContentType.HTML``).
        output_type:
            The target content type (e.g. ``ContentType.MARKDOWN``).
        handler:
            A callable ``(data: str) -> str``.
        name:
            Human-readable label for logging/debugging.
        enabled:
            If ``False`` the handler is skipped during dispatch.
        """
        entry = _HandlerEntry(
            input_type=input_type,
            output_type=output_type,
            handler=handler,
            name=name or f"{input_type.value}→{output_type.value}",
            enabled=enabled,
        )
        self._handlers.append(entry)
        logger.info(
            "Registered converter: %s [%s]",
            entry.name,
            "enabled" if enabled else "disabled",
        )

    # -- lookup ------------------------------------------------------------

    def get(
        self,
        input_type: ContentType,
        output_type: ContentType,
    ) -> ConversionFn | None:
        """Return the first enabled handler for the given conversion pair."""
        for entry in self._handlers:
            if (
                entry.input_type == input_type
                and entry.output_type == output_type
                and entry.enabled
            ):
                return entry.handler
        return None

    def has(self, input_type: ContentType, output_type: ContentType) -> bool:
        """Check whether an enabled handler exists for this conversion."""
        return self.get(input_type, output_type) is not None

    def list_handlers(
        self,
        input_type: ContentType | None = None,
        output_type: ContentType | None = None,
    ) -> list[_HandlerEntry]:
        """Return all registered entries, optionally filtered."""
        results = self._handlers
        if input_type is not None:
            results = [e for e in results if e.input_type == input_type]
        if output_type is not None:
            results = [e for e in results if e.output_type == output_type]
        return list(results)


# ---------------------------------------------------------------------------
# Global registry (singleton)
# ---------------------------------------------------------------------------

registry = ConversionRegistry()


def register_defaults() -> None:
    """Register all built-in conversion handlers.

    Call once at application startup (from ``main.py``).  Safe to call
    multiple times — duplicate registrations are silently skipped.
    """
    from src.ingestion.html_to_md import html_to_markdown
    from src.ingestion.pdf_to_md import pdf_to_markdown
    from src.ingestion.exif_to_md import exif_to_markdown
    from src.ingestion.mp3_to_md import mp3_tags_to_markdown

    if not registry.has(ContentType.HTML, ContentType.MARKDOWN):
        registry.register(
            input_type=ContentType.HTML,
            output_type=ContentType.MARKDOWN,
            handler=html_to_markdown,
            name="html_to_md",
        )
    if not registry.has(ContentType.PDF, ContentType.MARKDOWN):
        registry.register(
            input_type=ContentType.PDF,
            output_type=ContentType.MARKDOWN,
            handler=pdf_to_markdown,
            name="pdf_to_md",
        )
    if not registry.has(ContentType.IMAGE, ContentType.MARKDOWN):
        registry.register(
            input_type=ContentType.IMAGE,
            output_type=ContentType.MARKDOWN,
            handler=exif_to_markdown,
            name="exif_to_md",
        )
    if not registry.has(ContentType.AUDIO, ContentType.MARKDOWN):
        from src.ingestion.audio_tags import audio_tags_to_markdown
        registry.register(
            input_type=ContentType.AUDIO,
            output_type=ContentType.MARKDOWN,
            handler=audio_tags_to_markdown,
            name="audio_tags_to_md",
        )
    if not registry.has(ContentType.EMAIL, ContentType.MARKDOWN):
        from src.ingestion.email_to_md import email_to_markdown
        registry.register(
            input_type=ContentType.EMAIL,
            output_type=ContentType.MARKDOWN,
            handler=email_to_markdown,
            name="email_to_md",
        )
    if not registry.has(ContentType.DOCUMENT, ContentType.MARKDOWN):
        from src.ingestion.docx_to_md import docx_to_markdown
        registry.register(
            input_type=ContentType.DOCUMENT,
            output_type=ContentType.MARKDOWN,
            handler=docx_to_markdown,
            name="docx_to_md",
        )
    if not registry.has(ContentType.SPREADSHEET, ContentType.MARKDOWN):
        from src.ingestion.xlsx_to_md import xlsx_to_markdown
        registry.register(
            input_type=ContentType.SPREADSHEET,
            output_type=ContentType.MARKDOWN,
            handler=xlsx_to_markdown,
            name="xlsx_to_md",
        )
    if not registry.has(ContentType.PRESENTATION, ContentType.MARKDOWN):
        from src.ingestion.pptx_to_md import pptx_to_markdown
        registry.register(
            input_type=ContentType.PRESENTATION,
            output_type=ContentType.MARKDOWN,
            handler=pptx_to_markdown,
            name="pptx_to_md",
        )

    # Google Workspace converters (GDoc HTML, GSheet CSV, GSlide text)
    from src.ingestion.gdrive_converters import (
        gdoc_html_to_markdown,
        gsheet_csv_to_markdown,
        gslide_text_to_markdown,
    )
    if not registry.has(ContentType.HTML, ContentType.MARKDOWN):
        registry.register(
            input_type=ContentType.HTML,
            output_type=ContentType.MARKDOWN,
            handler=gdoc_html_to_markdown,
            name="gdoc_html_to_md",
        )


# ---------------------------------------------------------------------------
# Public dispatch function
# ---------------------------------------------------------------------------

def convert(
    input_type: ContentType,
    output_type: ContentType,
    data: ConversionInput,
) -> str:
    """Convert *data* from *input_type* to *output_type*.

    Looks up the first enabled handler registered for this pair and
    invokes it.  Raises :class:`ConversionError` if no handler is found.

    Parameters
    ----------
    input_type:
        Source content type.
    output_type:
        Target content type.
    data:
        The raw content to convert — decoded text for text-based
        conversions (HTML→MD), or a file path / bytes / binary stream for
        binary-sourced conversions (PDF, image, audio).

    Returns
    -------
    str
        The converted content.
    """
    if input_type == output_type and isinstance(data, str):
        return data  # identity conversion — no work needed

    handler = registry.get(input_type, output_type)
    if handler is None:
        available = [
            f"{e.input_type.value}→{e.output_type.value}"
            for e in registry.list_handlers()
            if e.enabled
        ]
        raise ConversionError(
            f"No registered conversion handler for "
            f"{input_type.value}→{output_type.value}. "
            f"Available: {available or '(none)'}"
        )

    logger.debug("Converting %s→%s via %s", input_type.value, output_type.value, handler)
    return handler(data)


class ConversionError(Exception):
    """Raised when no handler is registered for a requested conversion."""
