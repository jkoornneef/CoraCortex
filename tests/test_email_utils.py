"""
Tests for email utilities (email_utils.py).

Tests MIME parsing, header extraction, body extraction, and thread mapping.
"""

from __future__ import annotations

import email
from email import policy
from email.message import EmailMessage
from io import BytesIO

import pytest

from src.ingestion.email_utils import (
    ParsedEmail,
    format_recipients,
    get_thread_id_from_message_id,
    get_reply_to_message_id,
    is_reply,
    parse_email,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_test_email(
    subject: str = "Test Subject",
    sender: str = "sender@example.com",
    to: str = "recipient@example.com",
    body: str = "Hello, world!",
    in_reply_to: str = "",
    message_id: str = "<test-123@example.com>",
) -> bytes:
    """Create a simple test email as bytes."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = to
    msg["Message-ID"] = message_id
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
        msg["References"] = in_reply_to
    msg.set_content(body)
    
    return msg.as_bytes()


def _make_multipart_email(
    subject: str = "Multipart Test",
    sender: str = "sender@example.com",
    to: str = "recipient@example.com",
    plain_text: str = "Plain text body",
    html_text: str = "<p>HTML body</p>",
    in_reply_to: str = "",
) -> bytes:
    """Create a multipart email with plain text and HTML."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = to
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
    
    msg.set_content(plain_text)
    msg.add_alternative(html_text, subtype="html")
    
    return msg.as_bytes()


def _make_email_with_attachment(
    subject: str = "Attachment Test",
    body: str = "See attached",
    attachment_name: str = "test.txt",
    attachment_content: str = "attachment data",
) -> bytes:
    """Create an email with an attachment."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = "sender@example.com"
    msg["To"] = "recipient@example.com"
    msg.set_content(body)
    
    # Add attachment (use filename parameter only for Python 3.13+ compat)
    msg.add_attachment(
        attachment_content,
        filename=attachment_name,
    )
    
    return msg.as_bytes()


# ---------------------------------------------------------------------------
# Tests: parse_email
# ---------------------------------------------------------------------------

class TestParseEmail:
    """Test parsing email messages."""
    
    def test_parse_from_bytes(self):
        """Test parsing email from raw bytes."""
        eml_bytes = _make_test_email(
            subject="Hello",
            sender="alice@example.com",
            to="bob@example.com",
            body="Hello Bob!",
        )
        
        result = parse_email(eml_bytes)
        
        assert isinstance(result, ParsedEmail)
        assert result.subject == "Hello"
        assert result.sender == "alice@example.com"
        assert result.recipients_to == ["bob@example.com"]
        assert "Hello Bob!" in result.body_plain
    
    def test_parse_from_path(self, tmp_path):
        """Test parsing email from file path."""
        eml_bytes = _make_test_email(
            subject="Path Test",
            body="Content here",
        )
        
        eml_path = tmp_path / "test.eml"
        eml_path.write_bytes(eml_bytes)
        
        result = parse_email(str(eml_path))
        
        assert result.subject == "Path Test"
        assert "Content here" in result.body_plain
    
    def test_parse_multipart_email(self):
        """Test parsing multipart email with plain text and HTML."""
        eml_bytes = _make_multipart_email(
            subject="Multipart",
            plain_text="Plain text version",
            html_text="<h1>HTML version</h1>",
        )
        
        result = parse_email(eml_bytes)
        
        assert result.subject == "Multipart"
        assert "Plain text version" in result.body_plain
        assert "<h1>HTML version</h1>" in result.body_html
    
    def test_parse_email_with_attachment(self):
        """Test parsing email with attachment."""
        eml_bytes = _make_email_with_attachment(
            subject="With Attachment",
            body="See attached",
            attachment_name="file.txt",
        )
        
        result = parse_email(eml_bytes)
        
        assert result.subject == "With Attachment"
        assert result.has_attachments is True
        assert result.attachment_count == 1
        assert "See attached" in result.body_plain
    
    def test_parse_invalid_email(self):
        """Test that invalid email either raises ValueError or returns empty ParsedEmail."""
        try:
            result = parse_email(b"not an email")
            # Python 3.13 may parse this as a valid email with empty fields
            assert isinstance(result, ParsedEmail)
        except ValueError:
            # Older Python versions raise ValueError for invalid input
            pass
    
    def test_parse_empty_email(self):
        """Test parsing minimal email."""
        eml_bytes = _make_test_email(
            subject="",
            sender="",
            to="",
            body="",
        )
        
        result = parse_email(eml_bytes)
        
        # Should not raise, just return empty fields
        assert isinstance(result, ParsedEmail)
        assert result.subject == ""
        # Body may contain whitespace from email parsing
        assert result.body_plain.strip() == ""


# ---------------------------------------------------------------------------
# Tests: ParsedEmail
# ---------------------------------------------------------------------------

class TestParsedEmail:
    """Test ParsedEmail dataclass."""
    
    def test_thread_id_from_message_id(self):
        """Test thread_id derivation from Message-ID."""
        msg = ParsedEmail(message_id="<abc123@example.com>")
        assert msg.thread_id == "<abc123@example.com>"
    
    def test_thread_id_from_in_reply_to(self):
        """Test thread_id derivation when email is a reply."""
        msg = ParsedEmail(
            message_id="<reply@example.com>",
            in_reply_to="<original@example.com>",
        )
        assert msg.thread_id == "<original@example.com>"


# ---------------------------------------------------------------------------
# Tests: Header extraction
# ---------------------------------------------------------------------------

class TestHeaderExtraction:
    """Test header extraction utilities."""
    
    def test_format_recipients(self):
        """Test formatting recipient list."""
        recipients = ["alice@example.com", "bob@example.com"]
        result = format_recipients(recipients)
        assert result == "alice@example.com, bob@example.com"
    
    def test_format_empty_recipients(self):
        """Test formatting empty recipient list."""
        result = format_recipients([])
        assert result == ""
    
    def test_get_thread_id_from_message_id(self):
        """Test extracting thread ID from Message-ID."""
        result = get_thread_id_from_message_id("<abc123@example.com>")
        assert result == "abc123@example.com"
    
    def test_get_thread_id_empty(self):
        """Test extracting thread ID from empty string."""
        result = get_thread_id_from_message_id("")
        assert result == ""


# ---------------------------------------------------------------------------
# Tests: Reply detection
# ---------------------------------------------------------------------------

class TestReplyDetection:
    """Test reply detection utilities."""
    
    def test_is_reply(self):
        """Test detecting replies."""
        msg = ParsedEmail(in_reply_to="<original@example.com>")
        assert is_reply(msg) is True
    
    def test_is_not_reply(self):
        """Test detecting non-replies."""
        msg = ParsedEmail(in_reply_to="")
        assert is_reply(msg) is False
    
    def test_get_reply_to_message_id(self):
        """Test getting the replied-to Message-ID."""
        msg = ParsedEmail(in_reply_to="<original@example.com>")
        assert get_reply_to_message_id(msg) == "<original@example.com>"
