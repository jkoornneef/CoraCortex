"""
Shared per-file content dispatch for every ingestion path.

A local loose folder, a Google Drive folder and a OneDrive folder all
present the same problem — *a directory of mixed files* (pdf, doc, txt,
jpg, mp3 and whatever) — so they share one classifier and one extractor
instead of each re-implementing suffix/MIME handling::

    text = extract_content(payload, file_name="notes.txt",
                           mime_type="text/plain")

Dispatch (mirrors the historical local ``_extract_text`` behaviour):

======================  ==========================================
payload                 result
======================  ==========================================
txt/md/csv/json/…        decoded as text
html/htm                ``html_to_md``
pdf                     ``pdf_to_md`` (embedded text + OCR fallback
                        when the text layer is thin or absent)
jpg/png/…               ``exif_to_md`` (camera/date/GPS metadata)
mp3/m4a/… (+ mp4)       ``audio_tags_to_md``
eml/msg (rfc822)        ``email_to_md``
docx                   ``docx_to_md`` (paragraphs, headings, tables)
xlsx                   ``xlsx_to_md`` (one Markdown table per sheet)
pptx                   ``pptx_to_md`` (slide sections, bullets, notes)
======================  ==========================================

Formats with no registered converter — legacy Office (``doc``/``xls``/
``ppt``), OneNote, video, unknown binaries — return ``None`` so callers
can *skip* the file instead of indexing a garbage decode.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from src.ingestion.binary_io import FileInput
from src.ingestion.conversion import (
    ContentType,
    ConversionError,
    convert,
    registry,
    register_defaults,
)

logger = logging.getLogger(__name__)

# Positive evidence of plain text — MIME types and file suffixes.
_TEXT_LIKE_MIMES = {
    "application/json",
    "application/xml",
    "application/javascript",
    "application/yaml",
    "application/x-yaml",
}
_TEXT_SUFFIXES = {
    ".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".tsv",
    ".json", ".xml", ".yaml", ".yml", ".ini", ".cfg", ".toml",
    ".py", ".js", ".ts", ".sh", ".sql", ".srt", ".vtt",
}
_HTML_SUFFIXES = {".html", ".htm"}
_IMAGE_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp",
    ".tif", ".tiff", ".heic",
}
# .mp4 stays here: the local path has always treated it as audio tags.
_AUDIO_SUFFIXES = {
    ".mp3", ".m4a", ".aac", ".flac", ".wav", ".ogg", ".opus", ".wma",
    ".mp4",
}
_VIDEO_SUFFIXES = {".mkv", ".avi", ".mov", ".webm", ".m4v"}
_UNSUPPORTED_SUFFIXES = {
    # Legacy binary Office formats have no converter here.
    ".doc", ".xls", ".ppt",
    ".one", ".onetoc2", ".msg",
    ".zip", ".7z", ".rar", ".gz", ".iso",
}
_UNSUPPORTED_MIMES = {
    "application/msword",
    "application/vnd.ms-excel",
    "application/vnd.ms-powerpoint",
    "application/zip",
    "application/x-7z-compressed",
    "application/gzip",
}

# Office OOXML types with a registered converter.
_DOCUMENT_SUFFIXES = {".docx"}
_SPREADSHEET_SUFFIXES = {".xlsx"}
_PRESENTATION_SUFFIXES = {".pptx"}


def classify_payload(
    mime_type: str, file_name: str, payload: bytes | None = None
) -> ContentType | None:
    """Map a payload to a conversion input type.

    Returns ``None`` when the payload is plain text (decode it directly),
    or the :class:`ContentType` feeding ``… → MARKDOWN`` when a binary
    converter applies.  Raises :class:`ValueError` when the format has no
    registered converter — callers must then *skip* the file.

    *payload* is an optional head of the bytes (``None`` for local paths
    where the suffix is authoritative); it is only consulted for
    unrecognised types, where Graph reports ``application/octet-stream``.
    """
    mt = (mime_type or "").split(";")[0].strip().lower()
    suffix = Path(file_name or "").suffix.lower()

    # ── plain text (positive evidence) ────────────────────────────────
    if mt == "image/svg+xml":
        return None  # SVG is XML text, not a bitmap
    if mt == "text/html" or suffix in _HTML_SUFFIXES:
        return ContentType.HTML  # before the generic text/ branch below
    if mt.startswith("text/") or mt in _TEXT_LIKE_MIMES:
        return None
    if suffix in _TEXT_SUFFIXES:
        return None

    # ── types with a registered converter ─────────────────────────────
    if mt == "application/pdf" or suffix == ".pdf":
        return ContentType.PDF
    if mt.startswith("image/") or suffix in _IMAGE_SUFFIXES:
        return ContentType.IMAGE
    if mt.startswith("audio/") or suffix in _AUDIO_SUFFIXES:
        return ContentType.AUDIO
    if mt == "message/rfc822" or suffix == ".eml":
        return ContentType.EMAIL
    if (
        mt == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        or suffix in _DOCUMENT_SUFFIXES
    ):
        return ContentType.DOCUMENT
    if (
        mt == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        or suffix in _SPREADSHEET_SUFFIXES
    ):
        return ContentType.SPREADSHEET
    if (
        mt == "application/vnd.openxmlformats-officedocument.presentationml.presentation"
        or suffix in _PRESENTATION_SUFFIXES
    ):
        return ContentType.PRESENTATION

    # ── known binary formats nobody can turn into text ────────────────
    if mt.startswith("video/") or suffix in _VIDEO_SUFFIXES:
        raise ValueError(f"video files are not supported ({suffix or mt})")
    if mt in _UNSUPPORTED_MIMES or suffix in _UNSUPPORTED_SUFFIXES:
        raise ValueError(
            f"no text converter registered for {suffix or mt} "
            "(legacy Office/OneNote/archive extraction is not available)"
        )

    # ── unrecognised — decide from the bytes: real text has no NULs ───
    if payload is None or b"\x00" not in payload[:4096]:
        return None
    raise ValueError(
        f"binary payload of unrecognised type ({mt or 'unknown'}{suffix})"
    )


def is_image(mime_type: str, file_name: str) -> bool:
    """True when the payload is a bitmap image worth enriching.

    SVG is excluded — it is XML text and is ingested as text.
    """
    mt = (mime_type or "").split(";")[0].strip().lower()
    suffix = Path(file_name or "").suffix.lower()
    if mt == "image/svg+xml":
        return False
    return mt.startswith("image/") or suffix in _IMAGE_SUFFIXES


def extract_content(
    data: FileInput, *, file_name: str, mime_type: str = ""
) -> str | None:
    """Extract readable text for *data* using the shared dispatch.

    *data* may be a path, raw bytes or an open binary stream — the same
    four shapes every converter accepts — so local and cloud ingestion
    call the identical code path.

    Returns ``None`` when nothing readable can be produced (unsupported
    format, failed or empty conversion); callers report ``PluginSkip``
    (cloud) or an empty string (local generic path).
    """
    try:
        content_type = classify_payload(
            mime_type, file_name, _peek_head(data)
        )
    except ValueError as exc:
        logger.debug("No text for %s — %s", file_name, exc)
        return None

    if content_type is None:
        return _decode(data)

    if not registry.has(content_type, ContentType.MARKDOWN):
        # Idempotent — main.py registers at startup, but the CLI, tests
        # and plugins can run without that having happened.
        register_defaults()

    try:
        markdown = convert(content_type, ContentType.MARKDOWN, data)
    except ConversionError as exc:
        logger.debug("No text for %s — %s", file_name, exc)
        return None
    except Exception as exc:
        logger.warning("Conversion failed for %s: %s", file_name, exc)
        return None

    if not (markdown or "").strip():
        logger.debug("No text for %s — converter produced nothing", file_name)
        return None
    return markdown


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _peek_head(data: FileInput, limit: int = 4096) -> bytes | None:
    """First *limit* bytes of *data*, position-restoring for streams."""
    try:
        if isinstance(data, (bytes, bytearray)):
            return bytes(data[:limit])
        if isinstance(data, (str, os.PathLike)):
            with open(data, "rb") as handle:
                return handle.read(limit)
        if hasattr(data, "read"):
            pos = data.tell() if hasattr(data, "tell") else None
            head = data.read(limit)
            if pos is not None and hasattr(data, "seek"):
                data.seek(pos)
            if isinstance(head, str):
                return head.encode("utf-8", errors="replace")
            return bytes(head)
    except Exception:
        return None
    return None


def _decode(data: FileInput) -> str:
    """Read *data* as UTF-8 text, tolerating bad bytes."""
    if isinstance(data, (bytes, bytearray)):
        return bytes(data).decode("utf-8", errors="replace")
    if isinstance(data, (str, os.PathLike)):
        with open(data, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    raw = data.read()
    if isinstance(raw, str):
        return raw
    return raw.decode("utf-8", errors="replace")
