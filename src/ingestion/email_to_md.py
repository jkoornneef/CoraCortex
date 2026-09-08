"""
Email → Markdown converter.

Converts .eml files (RFC 5322 with MIME) to structured Markdown.
Extracts headers, body, and metadata into a readable format.

Uses shared utilities from email_utils.py for MIME parsing.

Requires: Python stdlib email module (no new dependencies)
"""

from __future__ import annotations

from src.ingestion.binary_io import FileInput, to_stream
from src.ingestion.email_utils import (
    ParsedEmail,
    format_recipients,
    parse_email,
)


def email_to_markdown(file_input: FileInput) -> str:
    """Convert an email message to structured Markdown.
    
    Parameters
    ----------
    file_input:
        A file path (.eml), raw email bytes, or an open binary stream.
    
    Returns
    -------
    str
        Structured Markdown with subject, headers, and body.
        Returns empty string if parsing fails.
    """
    try:
        msg = parse_email(file_input)
    except (ValueError, Exception):
        return ""
    
    return _format_email_as_markdown(msg)


def _format_email_as_markdown(msg: ParsedEmail) -> str:
    """Format a parsed email as structured Markdown."""
    sections = []
    
    # Subject as main heading
    subject = msg.subject or "(no subject)"
    sections.append(f"# {subject}")
    
    # Headers section
    sections.append("## Headers")
    
    if msg.sender:
        sections.append(f"**From:** {msg.sender}")
    
    if msg.recipients_to:
        sections.append(f"**To:** {format_recipients(msg.recipients_to)}")
    
    if msg.recipients_cc:
        sections.append(f"**Cc:** {format_recipients(msg.recipients_cc)}")
    
    if msg.date:
        sections.append(f"**Date:** {msg.date}")
    
    if msg.message_id:
        sections.append(f"**Message-ID:** {msg.message_id}")
    
    if msg.in_reply_to:
        sections.append(f"**In-Reply-To:** {msg.in_reply_to}")
    
    if msg.has_attachments:
        sections.append(f"**Attachments:** {msg.attachment_count}")
    
    sections.append("")  # blank line
    
    # Body section
    sections.append("## Body")
    
    body = _get_body_content(msg)
    if body:
        sections.append(body)
    else:
        sections.append("(no content)")
    
    return "\n".join(sections)


def _get_body_content(msg: ParsedEmail) -> str:
    """Get the best available body content.
    
    Prefer plain text, but fall back to HTML if available.
    """
    if msg.body_plain:
        return msg.body_plain
    
    if msg.body_html:
        # Convert HTML to Markdown using existing converter
        try:
            from src.ingestion.html_to_md import html_to_markdown
            return html_to_markdown(msg.body_html)
        except Exception:
            # If HTML conversion fails, return raw HTML
            return msg.body_html
    
    return ""


def email_headers_to_markdown(msg: ParsedEmail) -> str:
    """Format just the email headers as Markdown (without body).
    
    Useful for email metadata extraction or summary views.
    """
    lines = []
    
    if msg.subject:
        lines.append(f"**Subject:** {msg.subject}")
    
    if msg.sender:
        lines.append(f"**From:** {msg.sender}")
    
    if msg.recipients_to:
        lines.append(f"**To:** {format_recipients(msg.recipients_to)}")
    
    if msg.recipients_cc:
        lines.append(f"**Cc:** {format_recipients(msg.recipients_cc)}")
    
    if msg.date:
        lines.append(f"**Date:** {msg.date}")
    
    if msg.message_id:
        lines.append(f"**Message-ID:** {msg.message_id}")
    
    return "\n".join(lines)
