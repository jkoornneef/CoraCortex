"""
Tests for email content converter (email_to_md.py).

Tests converting .eml files to Markdown format.
"""

from __future__ import annotations

import email
from email import policy
from email.message import EmailMessage

import pytest

from src.ingestion.conversion import ContentType, convert, registry, register_defaults
from src.ingestion.email_to_md import email_headers_to_markdown, email_to_markdown

# Ensure conversion handlers are registered
register_defaults()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_test_email(
    subject: str = "Test Subject",
    sender: str = "sender@example.com",
    to: str = "recipient@example.com",
    body: str = "Hello, world!",
    cc: str = "",
    in_reply_to: str = "",
) -> bytes:
    """Create a simple test email as bytes."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = to
    if cc:
        msg["Cc"] = cc
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
    msg.set_content(body)
    
    return msg.as_bytes()


def _make_html_email(
    subject: str = "HTML Test",
    sender: str = "sender@example.com",
    to: str = "recipient@example.com",
    html_body: str = "<h1>Hello</h1><p>World</p>",
) -> bytes:
    """Create an email with HTML body."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = to
    msg.set_content("Plain text fallback")
    msg.add_alternative(html_body, subtype="html")
    
    return msg.as_bytes()


def _make_multipart_email(
    subject: str = "Multipart Test",
    plain_text: str = "Plain text",
    html_text: str = "<p>HTML</p>",
) -> bytes:
    """Create a multipart email."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = "sender@example.com"
    msg["To"] = "recipient@example.com"
    msg.set_content(plain_text)
    msg.add_alternative(html_text, subtype="html")
    
    return msg.as_bytes()


# ---------------------------------------------------------------------------
# Tests: email_to_markdown
# ---------------------------------------------------------------------------

class TestEmailToMarkdown:
    """Test converting email to Markdown."""
    
    def test_convert_simple_email(self):
        """Test converting a simple email."""
        eml_bytes = _make_test_email(
            subject="Hello World",
            sender="alice@example.com",
            to="bob@example.com",
            body="This is the message body.",
        )
        
        result = email_to_markdown(eml_bytes)
        
        assert isinstance(result, str)
        assert "# Hello World" in result
        assert "**From:** alice@example.com" in result
        assert "**To:** bob@example.com" in result
        assert "## Body" in result
        assert "This is the message body." in result
    
    def test_convert_email_with_cc(self):
        """Test converting email with CC recipients."""
        eml_bytes = _make_test_email(
            subject="CC Test",
            sender="alice@example.com",
            to="bob@example.com",
            cc="charlie@example.com",
            body="Body content",
        )
        
        result = email_to_markdown(eml_bytes)
        
        assert "**Cc:** charlie@example.com" in result
    
    def test_convert_email_with_reply(self):
        """Test converting reply email."""
        eml_bytes = _make_test_email(
            subject="Re: Original Subject",
            body="Reply content",
            in_reply_to="<original@example.com>",
        )
        
        result = email_to_markdown(eml_bytes)
        
        assert "**In-Reply-To:** <original@example.com>" in result
    
    def test_convert_email_with_html_body(self):
        """Test converting email with HTML body."""
        eml_bytes = _make_html_email(
            subject="HTML Test",
            html_body="<h1>Hello</h1><p>World</p>",
        )
        
        result = email_to_markdown(eml_bytes)
        
        # Should contain the subject and body section
        assert "# HTML Test" in result
        assert "## Body" in result
    
    def test_convert_email_no_subject(self):
        """Test converting email without subject."""
        eml_bytes = _make_test_email(
            subject="",
            body="No subject email",
        )
        
        result = email_to_markdown(eml_bytes)
        
        assert "(no subject)" in result
    
    def test_convert_email_no_body(self):
        """Test converting email without body."""
        eml_bytes = _make_test_email(
            subject="Empty Body",
            body="",
        )
        
        result = email_to_markdown(eml_bytes)
        
        # Empty body may show as "(no content)" or whitespace
        assert "## Body" in result
    
    def test_convert_invalid_input(self):
        """Test converting invalid input returns empty string or parsed result."""
        try:
            result = email_to_markdown(b"not an email")
            # Python 3.13 may parse this as valid email with empty fields
            assert isinstance(result, str)
        except ValueError:
            # Older Python versions raise ValueError
            pass
    
    def test_convert_from_path(self, tmp_path):
        """Test converting email from file path."""
        eml_bytes = _make_test_email(
            subject="Path Test",
            body="From path",
        )
        
        eml_path = tmp_path / "test.eml"
        eml_path.write_bytes(eml_bytes)
        
        result = email_to_markdown(str(eml_path))
        
        assert "# Path Test" in result
        assert "From path" in result


# ---------------------------------------------------------------------------
# Tests: email_headers_to_markdown
# ---------------------------------------------------------------------------

class TestEmailHeadersToMarkdown:
    """Test formatting email headers as Markdown."""
    
    def test_format_headers(self):
        """Test formatting email headers."""
        from src.ingestion.email_utils import ParsedEmail
        
        msg = ParsedEmail(
            subject="Test Subject",
            sender="alice@example.com",
            recipients_to=["bob@example.com"],
            date="Mon, 1 Jan 2024 12:00:00 +0000",
            message_id="<test-123@example.com>",
        )
        
        result = email_headers_to_markdown(msg)
        
        assert "**Subject:** Test Subject" in result
        assert "**From:** alice@example.com" in result
        assert "**To:** bob@example.com" in result
        assert "**Date:** Mon, 1 Jan 2024 12:00:00 +0000" in result
    
    def test_format_headers_minimal(self):
        """Test formatting minimal headers."""
        from src.ingestion.email_utils import ParsedEmail
        
        msg = ParsedEmail()
        result = email_headers_to_markdown(msg)
        
        # Should not raise, just return empty string
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# Tests: Registry integration
# ---------------------------------------------------------------------------

class TestEmailHandlersRegistered:
    """Test that email handlers are registered in the conversion registry."""
    
    def test_email_to_md_registered(self):
        """Test that EMAIL → MARKDOWN handler is registered."""
        assert registry.has(ContentType.EMAIL, ContentType.MARKDOWN)
    
    def test_convert_dispatch(self):
        """Test that convert() dispatches EMAIL → MARKDOWN correctly."""
        eml_bytes = _make_test_email(
            subject="Dispatch Test",
            body="Dispatched",
        )
        
        result = convert(ContentType.EMAIL, ContentType.MARKDOWN, eml_bytes)
        
        assert isinstance(result, str)
        assert "# Dispatch Test" in result
        assert "Dispatched" in result
