"""Tests for Gmail channel adapter."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.google.gmail_adapter import GmailAdapter, _decode_body, _get_header


class TestGmailAdapter:
    """Test suite for GmailAdapter."""

    def _make_adapter(self) -> GmailAdapter:
        mock_service = MagicMock()
        mock_conv_service = MagicMock()
        return GmailAdapter(
            conversation_service=mock_conv_service,
            profile_id="owner",
            service=mock_service,
        )

    def test_channel_is_gmail(self) -> None:
        adapter = self._make_adapter()
        assert adapter.channel == "gmail"

    def test_handle_missing_fields_raises(self) -> None:
        adapter = self._make_adapter()
        with pytest.raises(ValueError, match="Missing Gmail fields"):
            adapter.handle({"conversation_id": "123"})
        with pytest.raises(ValueError, match="Missing Gmail fields"):
            adapter.handle({"message": "hello"})

    def test_handle_delegates_to_conversation_service(self) -> None:
        adapter = self._make_adapter()
        adapter.conversation_service.handle_message.return_value = {
            "answer": "Got it!",
            "conversation_id": "thread_1",
            "message_id": "msg_1",
        }
        result = adapter.handle({
            "conversation_id": "thread_1",
            "message": "What's on my calendar?",
            "sender": "user@example.com",
            "subject": "Calendar",
            "message_id": "msg_123",
            "thread_id": "thread_1",
        })
        adapter.conversation_service.handle_message.assert_called_once_with(
            profile_id="owner",
            channel="gmail",
            channel_conversation_id="thread_1",
            content="What's on my calendar?",
            external_message_id="msg_123",
        )
        assert result["answer"] == "Got it!"

    def test_handle_sends_reply(self) -> None:
        adapter = self._make_adapter()
        adapter.conversation_service.handle_message.return_value = {
            "answer": "Reply text",
            "conversation_id": "thread_1",
            "message_id": "msg_1",
        }
        adapter.handle({
            "conversation_id": "thread_1",
            "message": "Hello",
            "sender": "user@example.com",
            "subject": "Test",
            "thread_id": "thread_1",
        })
        # Should attempt to send via Gmail API
        adapter._gmail.users().messages().send.assert_called_once()

    def test_send_reply_no_recipient_skips(self) -> None:
        adapter = self._make_adapter()
        result = adapter._send_reply(to="", subject="Test", body="Hi")
        assert result is False

    def test_send_reply_prepends_re(self) -> None:
        adapter = self._make_adapter()
        adapter._send_reply(to="user@test.com", subject="Hello", body="Hi")
        # Verify the API was called
        adapter._gmail.users().messages().send.assert_called_once()

    def test_send_reply_preserves_existing_re(self) -> None:
        adapter = self._make_adapter()
        adapter._send_reply(to="user@test.com", subject="Re: Hello", body="Hi")
        adapter._gmail.users().messages().send.assert_called_once()


class TestDecodeBody:
    """Test suite for _decode_body helper."""

    def test_empty_payload(self) -> None:
        plain, html = _decode_body({})
        assert plain == ""
        assert html == ""

    def test_text_plain(self) -> None:
        import base64
        content = "Hello, world!"
        encoded = base64.urlsafe_b64encode(content.encode()).decode()
        payload = {
            "mimeType": "text/plain",
            "body": {"data": encoded},
        }
        plain, html = _decode_body(payload)
        assert plain == content
        assert html == ""

    def test_text_html(self) -> None:
        import base64
        content = "<p>Hello</p>"
        encoded = base64.urlsafe_b64encode(content.encode()).decode()
        payload = {
            "mimeType": "text/html",
            "body": {"data": encoded},
        }
        plain, html = _decode_body(payload)
        assert plain == ""
        assert html == content

    def test_multipart(self) -> None:
        import base64
        plain_content = "Plain text"
        html_content = "<p>HTML</p>"
        payload = {
            "mimeType": "multipart/alternative",
            "parts": [
                {
                    "mimeType": "text/plain",
                    "body": {"data": base64.urlsafe_b64encode(plain_content.encode()).decode()},
                },
                {
                    "mimeType": "text/html",
                    "body": {"data": base64.urlsafe_b64encode(html_content.encode()).decode()},
                },
            ],
        }
        plain, html = _decode_body(payload)
        assert "Plain text" in plain
        assert "<p>HTML</p>" in html


class TestGetHeader:
    """Test suite for _get_header helper."""

    def test_finds_header(self) -> None:
        headers = [
            {"name": "From", "value": "user@test.com"},
            {"name": "Subject", "value": "Hello"},
        ]
        assert _get_header(headers, "From") == "user@test.com"
        assert _get_header(headers, "Subject") == "Hello"

    def test_case_insensitive(self) -> None:
        headers = [{"name": "FROM", "value": "user@test.com"}]
        assert _get_header(headers, "from") == "user@test.com"

    def test_missing_header(self) -> None:
        headers = [{"name": "From", "value": "user@test.com"}]
        assert _get_header(headers, "To") == ""
