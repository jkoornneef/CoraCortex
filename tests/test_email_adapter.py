"""
Tests for EmailAdapter (communication channel).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.channels.email import EmailAdapter
from src.config import EmailConfig
from src.ingestion.email_utils import ParsedEmail


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_parsed_email(
    subject: str = "Test Subject",
    sender: str = "alice@test.com",
    body: str = "Hello",
    message_id: str = "<msg-001@test.com>",
    in_reply_to: str = "",
) -> ParsedEmail:
    """Create a ParsedEmail for testing."""
    return ParsedEmail(
        subject=subject,
        sender=sender,
        recipients_to=["recipient@test.com"],
        body_plain=body,
        message_id=message_id,
        in_reply_to=in_reply_to,
    )


def _make_adapter(config=None):
    """Create adapter with mocked conversation service."""
    mock_service = MagicMock()
    mock_service.handle_message.return_value = {
        "conversation_id": "conv-123",
        "message_id": 42,
        "answer": "Test response",
        "duplicate": False,
        "user_message_id": 41,
    }
    return EmailAdapter(
        conversation_service=mock_service,
        profile_id="owner",
        config=config,
    ), mock_service


# ---------------------------------------------------------------------------
# Tests: EmailAdapter.handle()
# ---------------------------------------------------------------------------

class TestEmailAdapterHandle:
    """Test EmailAdapter handle method."""

    def test_handle_valid_payload(self):
        """Test handling valid email payload."""
        adapter, mock_service = _make_adapter()

        payload = {
            "conversation_id": "thread-123",
            "message": "Hello from email",
            "sender": "alice@test.com",
            "subject": "Test",
            "message_id": "<msg-001@test.com>",
        }

        result = adapter.handle(payload)

        assert result["conversation_id"] == "conv-123"
        assert result["answer"] == "Test response"
        mock_service.handle_message.assert_called_once()

    def test_handle_missing_fields(self):
        """Test handling payload with missing required fields."""
        adapter, _ = _make_adapter()

        with pytest.raises(ValueError, match="Missing email fields"):
            adapter.handle({"conversation_id": "", "message": ""})

    def test_handle_with_external_message_id(self):
        """Test handling with external_message_id for deduplication."""
        adapter, mock_service = _make_adapter()

        payload = {
            "conversation_id": "thread-123",
            "message": "Hello",
            "message_id": "<msg-002@test.com>",
        }

        adapter.handle(payload)

        # Check that external_message_id was passed
        call_kwargs = mock_service.handle_message.call_args[1]
        assert call_kwargs["external_message_id"] == "<msg-002@test.com>"


# ---------------------------------------------------------------------------
# Tests: EmailAdapter.handle_inbound()
# ---------------------------------------------------------------------------

class TestEmailAdapterInbound:
    """Test EmailAdapter handle_inbound method."""

    def test_handle_inbound_new_thread(self):
        """Test handling new email thread."""
        adapter, mock_service = _make_adapter()

        parsed = _make_parsed_email(
            message_id="<new-thread@test.com>",
            in_reply_to="",
        )

        result = adapter.handle_inbound(parsed)

        assert result["conversation_id"] == "conv-123"
        call_kwargs = mock_service.handle_message.call_args[1]
        assert call_kwargs["channel_conversation_id"] == "<new-thread@test.com>"

    def test_handle_inbound_reply(self):
        """Test handling reply email."""
        adapter, mock_service = _make_adapter()

        parsed = _make_parsed_email(
            message_id="<reply@test.com>",
            in_reply_to="<original@test.com>",
        )

        result = adapter.handle_inbound(parsed)

        assert result["conversation_id"] == "conv-123"
        call_kwargs = mock_service.handle_message.call_args[1]
        # Should use thread_id (derived from in_reply_to)
        assert call_kwargs["channel_conversation_id"] == "<original@test.com>"

    def test_handle_inbound_empty_body(self):
        """Test handling email with empty body."""
        adapter, mock_service = _make_adapter()

        parsed = ParsedEmail(
            message_id="<empty@test.com>",
            body_plain="",
            body_html="",
        )

        adapter.handle_inbound(parsed)

        call_kwargs = mock_service.handle_message.call_args[1]
        assert "(empty email)" in call_kwargs["content"]


# ---------------------------------------------------------------------------
# Tests: EmailAdapter._resolve_conversation_id()
# ---------------------------------------------------------------------------

class TestResolveConversationId:
    """Test conversation ID resolution."""

    def test_new_thread(self):
        """Test new thread uses Message-ID."""
        adapter, _ = _make_adapter()
        parsed = _make_parsed_email(
            message_id="<new@test.com>",
            in_reply_to="",
        )
        result = adapter._resolve_conversation_id(parsed)
        assert result == "<new@test.com>"

    def test_reply_thread(self):
        """Test reply uses thread_id from In-Reply-To."""
        adapter, _ = _make_adapter()
        parsed = _make_parsed_email(
            message_id="<reply@test.com>",
            in_reply_to="<original@test.com>",
        )
        result = adapter._resolve_conversation_id(parsed)
        assert result == "<original@test.com>"

    def test_no_message_id(self):
        """Test fallback when no Message-ID."""
        adapter, _ = _make_adapter()
        parsed = ParsedEmail(message_id="", in_reply_to="")
        result = adapter._resolve_conversation_id(parsed)
        assert result.startswith("email-")


# ---------------------------------------------------------------------------
# Tests: EmailAdapter._send_reply()
# ---------------------------------------------------------------------------

class TestSendReply:
    """Test outbound reply sending."""

    @patch("src.channels.email.send_email")
    def test_send_reply_success(self, mock_send):
        """Test successful reply send."""
        mock_send.return_value = True
        config = EmailConfig(smtp_host="smtp.test.com")
        adapter, _ = _make_adapter(config=config)

        result = adapter._send_reply(
            to="alice@test.com",
            subject="Original Subject",
            body="Reply body",
            in_reply_to="<original@test.com>",
        )

        assert result is True
        mock_send.assert_called_once()

    def test_send_reply_no_config(self):
        """Test reply fails without config."""
        adapter, _ = _make_adapter(config=None)

        result = adapter._send_reply(
            to="alice@test.com",
            subject="Test",
            body="Body",
        )

        assert result is False

    def test_send_reply_no_recipient(self):
        """Test reply fails without recipient."""
        config = EmailConfig(smtp_host="smtp.test.com")
        adapter, _ = _make_adapter(config=config)

        result = adapter._send_reply(
            to="",
            subject="Test",
            body="Body",
        )

        assert result is False

    @patch("src.channels.email.send_email")
    def test_send_reply_adds_re_prefix(self, mock_send):
        """Test reply adds Re: prefix if missing."""
        config = EmailConfig(smtp_host="smtp.test.com")
        adapter, _ = _make_adapter(config=config)

        adapter._send_reply(
            to="alice@test.com",
            subject="Original Subject",
            body="Body",
        )

        call_kwargs = mock_send.call_args[1]
        assert call_kwargs["subject"] == "Re: Original Subject"

    @patch("src.channels.email.send_email")
    def test_send_reply_no_duplicate_re(self, mock_send):
        """Test reply does not double Re: prefix."""
        config = EmailConfig(smtp_host="smtp.test.com")
        adapter, _ = _make_adapter(config=config)

        adapter._send_reply(
            to="alice@test.com",
            subject="Re: Original Subject",
            body="Body",
        )

        call_kwargs = mock_send.call_args[1]
        assert call_kwargs["subject"] == "Re: Original Subject"
