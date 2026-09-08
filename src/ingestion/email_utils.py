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
from dataclasses import dataclass, field
from datetime import datetime
from email import policy
from email.parser import BytesParser
from typing import Any

from src.ingestion.binary_io import FileInput, to_stream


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
