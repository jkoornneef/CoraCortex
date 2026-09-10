"""
Email metadata extraction for ingestion and indexing.

Provides a higher-level API on top of ``email_utils.parse_email`` that
returns structured, normalized metadata dictionaries suitable for:

- Storing in the ``plugin_metadata`` table (SQLite)
- Embedding as ChromaDB vector metadata (scalar-only values)
- Feeding into the LLM tool/skill system for email search and operations

Thread awareness
----------------
The ``EmailMetadata`` dataclass carries thread-level information:

- ``thread_id`` — the root Message-ID in the conversation chain.
- ``thread_depth`` — how many reply hops from the root (0 = root email).
- ``thread_participants`` — all unique senders across the thread.

When processing a single .eml file the thread depth and participant list
are derived from headers alone.  When the full thread is available (e.g.
from IMAP search), :func:`build_thread_metadata` aggregates across all
messages.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.ingestion.binary_io import FileInput
from src.ingestion.email_utils import (
    ParsedEmail,
    format_recipients,
    get_thread_id_from_message_id,
    parse_email,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class EmailMetadata:
    """Structured metadata for a single email message.

    All fields are scalar or list-of-strings so they can be stored directly
    in SQLite ``plugin_metadata`` and ChromaDB metadata (with list→str
    conversion for Chroma).
    """

    # Core identifiers
    message_id: str = ""
    thread_id: str = ""
    in_reply_to: str = ""

    # Addresses
    sender: str = ""
    recipients_to: list[str] = field(default_factory=list)
    recipients_cc: list[str] = field(default_factory=list)
    recipients_bcc: list[str] = field(default_factory=list)

    # Content
    subject: str = ""
    date: str = ""
    body_preview: str = ""  # first ~200 chars of body for quick display
    body_length: int = 0

    # Attachments
    has_attachments: bool = False
    attachment_count: int = 0

    # Thread context
    thread_depth: int = 0  # 0 = root email, 1 = reply, 2 = reply-to-reply …
    thread_participants: list[str] = field(default_factory=list)

    # File / source
    file_path: str = ""
    source_type: str = "email"
    content_type: str = ""

    # Convenience helpers ------------------------------------------------

    @property
    def is_reply(self) -> bool:
        return bool(self.in_reply_to)

    @property
    def recipients_all(self) -> list[str]:
        """All recipients (To + Cc + Bcc) deduplicated, preserving order."""
        seen: set[str] = set()
        result: list[str] = []
        for addr in self.recipients_to + self.recipients_cc + self.recipients_bcc:
            if addr not in seen:
                seen.add(addr)
                result.append(addr)
        return result

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a flat dict suitable for plugin_metadata storage."""
        return {
            "message_id": self.message_id,
            "thread_id": self.thread_id,
            "in_reply_to": self.in_reply_to,
            "sender": self.sender,
            "recipients_to": format_recipients(self.recipients_to),
            "recipients_cc": format_recipients(self.recipients_cc),
            "recipients_bcc": format_recipients(self.recipients_bcc),
            "subject": self.subject,
            "date": self.date,
            "body_preview": self.body_preview,
            "body_length": self.body_length,
            "has_attachments": self.has_attachments,
            "attachment_count": self.attachment_count,
            "thread_depth": self.thread_depth,
            "thread_participants": format_recipients(self.thread_participants),
            "file_path": self.file_path,
            "source_type": self.source_type,
            "content_type": self.content_type,
        }

    def to_vector_metadata(self) -> dict[str, Any]:
        """Serialise to scalar-only dict for ChromaDB metadata.

        Lists are joined with ``"; "`` since Chroma metadata values must
        be ``str | int | float | bool | None``.
        """
        return {
            k: (format_recipients(v) if isinstance(v, list) else v)
            for k, v in self.to_dict().items()
            if v is not None
        }


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------

_BODY_PREVIEW_LENGTH = 200


def extract_email_metadata(
    file_input: FileInput,
    *,
    file_path: str = "",
    source_type: str = "email",
) -> EmailMetadata:
    """Extract structured metadata from a single email.

    Parameters
    ----------
    file_input:
        A file path (.eml), raw email bytes, or an open binary stream.
    file_path:
        Optional string path to store (used when ``file_input`` is bytes).
    source_type:
        Source label for the metadata record.

    Returns
    -------
    EmailMetadata
        Fully populated metadata record.

    Raises
    ------
    ValueError
        If the input cannot be parsed as a valid email.
    """
    parsed = parse_email(file_input)

    body_text = parsed.body_plain or parsed.body_html or ""
    body_preview = body_text[:_BODY_PREVIEW_LENGTH].replace("\n", " ").strip()

    return EmailMetadata(
        message_id=parsed.message_id,
        thread_id=parsed.thread_id,
        in_reply_to=parsed.in_reply_to,
        sender=parsed.sender,
        recipients_to=parsed.recipients_to,
        recipients_cc=parsed.recipients_cc,
        recipients_bcc=parsed.recipients_bcc,
        subject=parsed.subject,
        date=parsed.date,
        body_preview=body_preview,
        body_length=len(body_text),
        has_attachments=parsed.has_attachments,
        attachment_count=parsed.attachment_count,
        thread_depth=_estimate_thread_depth(parsed),
        thread_participants=[parsed.sender] if parsed.sender else [],
        file_path=file_path or "",
        source_type=source_type,
        content_type=parsed.content_type,
    )


def extract_metadata_from_file(file_path: Path | str) -> EmailMetadata:
    """Convenience wrapper: extract metadata from an .eml file on disk.

    Parameters
    ----------
    file_path:
        Path to the .eml file.
    """
    path = Path(file_path)
    return extract_email_metadata(
        path,
        file_path=str(path),
    )


def extract_metadata_from_bytes(
    raw: bytes,
    *,
    file_path: str = "",
) -> EmailMetadata:
    """Convenience wrapper: extract metadata from raw email bytes."""
    return extract_email_metadata(raw, file_path=file_path)


# ---------------------------------------------------------------------------
# Thread-level aggregation
# ---------------------------------------------------------------------------

def build_thread_metadata(
    messages: list[EmailMetadata],
) -> dict[str, Any]:
    """Aggregate thread-level metadata across a list of messages.

    Parameters
    ----------
    messages:
        Messages belonging to the same thread (same ``thread_id``).

    Returns
    -------
    dict
        Aggregated info: ``thread_id``, ``participant_list``,
        ``message_count``, ``date_range``, ``subject``,
        ``has_attachments``.
    """
    if not messages:
        return {}

    thread_id = messages[0].thread_id
    participants: set[str] = set()
    dates: list[str] = []
    subjects: list[str] = []
    has_attachments = False

    for msg in messages:
        if msg.sender:
            participants.add(msg.sender)
        participants.update(msg.recipients_all)
        if msg.date:
            dates.append(msg.date)
        if msg.subject:
            subjects.append(msg.subject)
        if msg.has_attachments:
            has_attachments = True

    date_range = ""
    if dates:
        date_range = f"{dates[-1]} – {dates[0]}" if len(dates) > 1 else dates[0]

    # Use the most common subject (strip "Re: " prefixes for canonical form)
    subject = subjects[0] if subjects else ""
    for s in subjects:
        clean = s.lower().replace("re:", "").replace("fwd:", "").strip()
        if clean == subject.lower().replace("re:", "").replace("fwd:", "").strip():
            subject = s  # prefer the original cased version
            break

    return {
        "thread_id": thread_id,
        "message_count": len(messages),
        "participant_list": sorted(participants),
        "date_range": date_range,
        "subject": subject,
        "has_attachments": has_attachments,
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _estimate_thread_depth(parsed: ParsedEmail) -> int:
    """Estimate reply depth from In-Reply-To and References headers.

    A message with no In-Reply-To is the root (depth 0).  Each hop in the
    References chain adds one level.
    """
    if not parsed.in_reply_to:
        return 0
    # Each entry in References after the first represents a reply hop
    return max(1, len(parsed.references))
