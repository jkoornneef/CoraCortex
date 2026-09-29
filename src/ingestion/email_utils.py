"""
Shared email parsing utilities for both ingestion and communication paths.

This module provides reusable functions for:
- MIME parsing (emails as binary data or file paths)
- Header extraction (From, To, Subject, Date, Message-ID, etc.)
- Body extraction (text/plain, text/html, multipart)
- Thread mapping (Message-ID, In-Reply-To, References)

Used by:
- Email content converter (email_to_md.py)
- Email plugin for ingestion (plugins/email/plugin.py)
- Email communication adapter (channels/email.py)
"""

from __future__ import annotations

import email
import email.message
import email.policy
import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email import policy
from email.parser import BytesParser
from email.utils import parsedate_to_datetime
from typing import Any

from src.ingestion.binary_io import FileInput, to_stream

#: Part disposition values that mark a MIME part as an *attachment*.
_ATTACHMENT_DISPOSITION = "attachment"
#: Disposition value for parts rendered inside the message body.
_INLINE_DISPOSITION = "inline"


@dataclass
class ParsedEmail:
    """Structured representation of a parsed email message."""
    
    # Headers
    subject: str = ""
    sender: str = ""
    recipients_to: list[str] = field(default_factory=list)
    recipients_cc: list[str] = field(default_factory=list)
    recipients_bcc: list[str] = field(default_factory=list)
    date: str = ""
    message_id: str = ""
    in_reply_to: str = ""
    references: list[str] = field(default_factory=list)
    
    # Body
    body_plain: str = ""
    body_html: str = ""
    
    # Metadata
    has_attachments: bool = False
    attachment_count: int = 0
    content_type: str = ""
    thread_id: str = ""
    
    def __post_init__(self):
        """Derive thread_id from message hierarchy."""
        if not self.thread_id:
            self.thread_id = self._derive_thread_id()
    
    def _derive_thread_id(self) -> str:
        """Derive thread ID from Message-ID/In-Reply-To/References.
        
        Thread ID is the root Message-ID in the conversation chain.
        If no In-Reply-To, this email is the thread root.
        """
        if not self.in_reply_to:
            return self.message_id
        # For now, use In-Reply-To as thread_id
        # Future: walk References to find root
        return self.in_reply_to


def parse_email(file_input: FileInput) -> ParsedEmail:
    """Parse an email from bytes, file path, or binary stream.
    
    Parameters
    ----------
    file_input:
        A file path (.eml), raw email bytes, or an open binary stream.
    
    Returns
    -------
    ParsedEmail
        Structured representation of the email message.
    
    Raises
    ------
    ValueError
        If the input cannot be parsed as a valid email message.
    """
    stream = to_stream(file_input)
    stream.seek(0)
    
    try:
        msg = BytesParser(policy=policy.default).parse(stream)
    except Exception as e:
        raise ValueError(f"Failed to parse email: {e}")
    
    return _parse_message(msg)


def _parse_message(msg: email.message.Message) -> ParsedEmail:
    """Parse an email.message.Message into a ParsedEmail."""
    parsed = ParsedEmail()
    
    # Extract headers
    parsed.subject = _get_header(msg, "Subject")
    parsed.sender = _get_header(msg, "From")
    parsed.recipients_to = _parse_recipients(_get_header(msg, "To"))
    parsed.recipients_cc = _parse_recipients(_get_header(msg, "Cc"))
    parsed.recipients_bcc = _parse_recipients(_get_header(msg, "Bcc"))
    parsed.date = _get_header(msg, "Date")
    parsed.message_id = _get_header(msg, "Message-ID")
    parsed.in_reply_to = _get_header(msg, "In-Reply-To")
    parsed.references = _parse_references(_get_header(msg, "References"))
    parsed.content_type = _get_header(msg, "Content-Type")
    
    # Extract body
    parsed.body_plain, parsed.body_html = _extract_body(msg)
    
    # Check for attachments
    parsed.has_attachments, parsed.attachment_count = _check_attachments(msg)
    
    # Re-derive thread_id now that all fields are populated
    # (ParsedEmail.__post_init__ runs before fields are set in _parse_message)
    parsed.thread_id = parsed._derive_thread_id()
    
    return parsed


def _get_header(msg: email.message.Message, name: str) -> str:
    """Extract a single header value as string."""
    value = msg.get(name, "")
    if value is None:
        return ""
    return str(value).strip()


def _parse_recipients(recipients_str: str) -> list[str]:
    """Parse a comma-separated recipient string into a list."""
    if not recipients_str:
        return []
    return [addr.strip() for addr in recipients_str.split(",") if addr.strip()]


def _parse_references(refs_str: str) -> list[str]:
    """Parse References header into a list of Message-IDs."""
    if not refs_str:
        return []
    # References are space-separated Message-IDs
    return [ref.strip() for ref in refs_str.split() if ref.strip()]


def _extract_body(msg: email.message.Message) -> tuple[str, str]:
    """Extract plain text and HTML body from a multipart message.
    
    Returns
    -------
    tuple[str, str]
        (plain_text_body, html_body)
    """
    plain_text = ""
    html_text = ""
    
    if msg.is_multipart():
        for part in msg.walk():
            content_type = part.get_content_type()
            content_disposition = str(part.get("Content-Disposition", ""))
            
            # Skip attachments
            if "attachment" in content_disposition:
                continue
            
            if content_type == "text/plain" and not plain_text:
                plain_text = _get_text_content(part)
            elif content_type == "text/html" and not html_text:
                html_text = _get_text_content(part)
    else:
        content_type = msg.get_content_type()
        text = _get_text_content(msg)
        
        if content_type == "text/plain":
            plain_text = text
        elif content_type == "text/html":
            html_text = text
    
    return plain_text, html_text


def _get_text_content(part: email.message.Message) -> str:
    """Extract text content from a message part."""
    try:
        content = part.get_content()
        if isinstance(content, str):
            return content
        # If content is bytes, try to decode
        if isinstance(content, bytes):
            charset = part.get_content_charset() or "utf-8"
            return content.decode(charset, errors="replace")
    except Exception:
        pass
    
    # Fallback to payload
    payload = part.get_payload(decode=True)
    if payload is None:
        return ""
    
    if isinstance(payload, bytes):
        charset = part.get_content_charset() or "utf-8"
        return payload.decode(charset, errors="replace")
    
    return str(payload)


def _check_attachments(msg: email.message.Message) -> tuple[bool, int]:
    """Check if message has attachments and count them."""
    attachment_count = 0
    
    if msg.is_multipart():
        for part in msg.walk():
            content_disposition = str(part.get("Content-Disposition", ""))
            if "attachment" in content_disposition:
                attachment_count += 1
    
    return attachment_count > 0, attachment_count


# ---------------------------------------------------------------------------
# Attachment extraction
# ---------------------------------------------------------------------------

@dataclass
class ParsedAttachment:
    """A single decoded MIME attachment (or inline part) from an email.

    ``payload`` holds the raw bytes; ``sha256`` is the content hash used
    for content-addressed storage and duplicate detection.  ``is_inline``
    is ``True`` for parts rendered in the body (signature images, inline
    logos) — these are still extracted but flagged so the image policy can
    decide whether they are worth enriching.
    """
    filename: str = ""
    mime_type: str = ""
    size_bytes: int = 0
    sha256: str = ""
    content_id: str = ""
    is_inline: bool = False
    payload: bytes = b""


def extract_attachments(
    file_input: FileInput,
    max_bytes: int = 0,
    include_inline: bool = True,
) -> list[ParsedAttachment]:
    """Extract attachment parts from an email message.

    Parameters
    ----------
    file_input:
        A file path (.eml), raw email bytes, or an open binary stream.
    max_bytes:
        When > 0, parts whose *decoded* payload exceeds this size are
        skipped (oversized binaries such as video or installers).
    include_inline:
        When ``True`` (default) inline parts — those referenced by
        ``Content-ID`` or sent with ``Content-Disposition: inline`` — are
        returned with ``is_inline=True``.  When ``False`` only true
        ``attachment`` parts are returned.

    Returns
    -------
    list[ParsedAttachment]
        Attachments in message order, each with decoded payload bytes and
        a sha256 content hash.  Returns ``[]`` on any parse failure.
    """
    try:
        stream = to_stream(file_input)
        stream.seek(0)
        msg = BytesParser(policy=policy.default).parse(stream)
    except Exception:
        return []

    return _extract_attachments_from_message(msg, max_bytes, include_inline)


def _extract_attachments_from_message(
    msg: email.message.Message,
    max_bytes: int,
    include_inline: bool,
) -> list[ParsedAttachment]:
    """Walk a parsed message and return its attachment parts."""
    attachments: list[ParsedAttachment] = []
    if not msg.is_multipart():
        return attachments

    for part in msg.walk():
        # The container parts carry no payload of their own.
        if part.get_content_maintype() == "multipart":
            continue
        if part.is_multipart():
            continue

        content_disposition = str(part.get("Content-Disposition", "")).lower()
        has_content_id = bool(part.get("Content-ID"))
        is_attachment = _ATTACHMENT_DISPOSITION in content_disposition
        is_inline = (
            _INLINE_DISPOSITION in content_disposition
            or (has_content_id and not is_attachment)
        )

        if is_attachment:
            wanted = True
        elif is_inline and include_inline:
            wanted = True
        else:
            wanted = False

        if not wanted:
            continue

        payload = _decode_part_bytes(part)
        if payload is None:
            continue
        if max_bytes and len(payload) > max_bytes:
            continue

        attachments.append(
            ParsedAttachment(
                filename=_attachment_filename(part),
                mime_type=part.get_content_type(),
                size_bytes=len(payload),
                sha256=hashlib.sha256(payload).hexdigest(),
                content_id=str(part.get("Content-ID") or "").strip("<>"),
                is_inline=is_inline and not is_attachment,
                payload=payload,
            )
        )
    return attachments


def _decode_part_bytes(part: email.message.Message) -> bytes | None:
    """Decode a MIME part's raw bytes, or ``None`` when it has no payload."""
    try:
        payload = part.get_payload(decode=True)
    except Exception:
        return None
    if payload is None:
        return None
    if isinstance(payload, str):
        return payload.encode("utf-8", errors="replace")
    if isinstance(payload, bytes):
        return payload
    return None


def _attachment_filename(part: email.message.Message) -> str:
    """Best-effort attachment filename from the MIME part.

    Falls back to the Content-Type subtype, then to a generic name, so a
    part without a usable ``filename`` is still addressable on disk.
    """
    name = part.get_filename()
    if name:
        # get_filename() can return a quoted string; strip quotes/whitespace.
        return str(name).strip().strip('"')
    subtype = part.get_content_subtype() or "bin"
    return f"attachment.{subtype}"


def format_recipients(recipients: list[str]) -> str:
    """Format a list of recipients as a comma-separated string."""
    return ", ".join(recipients)


def get_thread_id_from_message_id(message_id: str) -> str:
    """Extract a clean thread ID from a Message-ID header.
    
    Removes angle brackets and returns the bare ID.
    """
    if not message_id:
        return ""
    return message_id.strip("<>").strip()


def is_reply(msg: ParsedEmail) -> bool:
    """Check if an email is a reply (has In-Reply-To header)."""
    return bool(msg.in_reply_to)


def get_reply_to_message_id(msg: ParsedEmail) -> str:
    """Get the Message-ID of the message this email is replying to."""
    return msg.in_reply_to


def parse_email_date(date_str: str | None) -> datetime | None:
    """Parse an RFC 2822 ``Date`` header into a naive ``datetime``.

    Timezone offsets are normalised to UTC and then stripped — callers
    only need day-level precision (age gates allow ±1 day tolerance),
    so clock/timezone skew does not matter.

    Returns ``None`` when the header is missing or unparseable.
    """
    if not date_str or not str(date_str).strip():
        return None
    text = str(date_str).strip()
    parsed: datetime | None = None
    try:
        parsed = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        parsed = None
    if parsed is None:
        # Some servers send dates without a weekday and/or timezone
        for fmt in (
            "%a, %d %b %Y %H:%M:%S",
            "%d %b %Y %H:%M:%S",
            "%Y-%m-%d %H:%M:%S",
        ):
            try:
                parsed = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
    if parsed is None:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def is_email_too_old(
    date_str: str | datetime | None,
    max_age_days: int,
    now: datetime | None = None,
) -> bool:
    """True when an email's ``Date`` header is older than ``max_age_days``.

    - ``max_age_days <= 0`` disables the check (never too old).
    - Missing/unparseable dates fail open — the message is ingested
      rather than silently dropped.
    - One extra day of slack absorbs header timezone/clock differences
      (dates are compared in UTC after normalisation).
    - A ``datetime`` may be passed instead of a header string (e.g. a
      file's mtime as the age fallback when sweeping the email cache).
    """
    if max_age_days <= 0:
        return False
    if isinstance(date_str, datetime):
        when = date_str
        if when.tzinfo is not None:
            when = when.astimezone(timezone.utc).replace(tzinfo=None)
    else:
        when = parse_email_date(date_str)
    if when is None:
        return False
    reference = now or datetime.now()
    if reference.tzinfo is not None:
        reference = reference.astimezone(timezone.utc).replace(tzinfo=None)
    return when < reference - timedelta(days=max_age_days + 1)


def peek_email_date(file_input: FileInput) -> str:
    """Read only the ``Date`` header of an ``.eml`` input.

    Header-only parse — avoids walking the MIME body just to decide
    whether a message is too old to ingest.
    """
    try:
        stream = to_stream(file_input)
        stream.seek(0)
        msg = BytesParser(policy=policy.default).parse(stream, headersonly=True)
    except Exception:
        return ""
    return str(msg.get("Date") or "").strip()
