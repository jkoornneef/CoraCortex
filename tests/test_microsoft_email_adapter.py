"""Tests for Outlook email channel adapter."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.microsoft.outlook_adapter import OutlookAdapter, _graph_email_to_plain


class TestOutlookAdapter:
    """Test suite for OutlookAdapter."""

    def _make_adapter(self) -> OutlookAdapter:
        mock_client = MagicMock()
        mock_conv_service = MagicMock()
        return OutlookAdapter(
            conversation_service=mock_conv_service,
            profile_id="owner",
            client=mock_client,
        )

    def test_channel_is_outlook(self) -> None:
        adapter = self._make_adapter()
        assert adapter.channel == "outlook"

    def test_handle_missing_fields_raises(self) -> None:
        adapter = self._make_adapter()
        with pytest.raises(ValueError, match="Missing Outlook fields"):
            adapter.handle({"conversation_id": "123"})
        with pytest.raises(ValueError, match="Missing Outlook fields"):
            adapter.handle({"message": "hello"})

    def test_handle_delegates_to_conversation_service(self) -> None:
        adapter = self._make_adapter()
        adapter.conversation_service.handle_message.return_value = {
            "answer": "Got it!",
            "conversation_id": "conv_1",
            "message_id": "msg_1",
        }
        result = adapter.handle({
            "conversation_id": "conv_1",
            "message": "What's on my calendar?",
            "sender": "user@outlook.com",
            "subject": "Calendar",
            "message_id": "msg_123",
        })
        adapter.conversation_service.handle_message.assert_called_once_with(
            profile_id="owner",
            channel="outlook",
            channel_conversation_id="conv_1",
            content="What's on my calendar?",
            external_message_id="msg_123",
        )
        assert result["answer"] == "Got it!"

    def test_send_reply_no_recipient_skips(self) -> None:
        adapter = self._make_adapter()
        result = adapter._send_reply(to="", subject="Test", body="Hi")
        assert result is False

    def test_handle_inbound_extracts_sender(self) -> None:
        adapter = self._make_adapter()
        adapter.conversation_service.handle_message.return_value = {
            "answer": "Reply",
            "conversation_id": "conv_1",
            "message_id": "msg_1",
        }
        graph_msg = {
            "id": "msg_abc",
            "subject": "Hello",
            "bodyPreview": "Test body",
            "from": {"emailAddress": {"address": "sender@test.com", "name": "Sender"}},
            "conversationId": "conv_1",
        }
        result = adapter.handle_inbound(graph_msg)
        adapter.conversation_service.handle_message.assert_called_once()
        call_kwargs = adapter.conversation_service.handle_message.call_args[1]
        assert call_kwargs["content"] == "Test body"


class TestGraphEmailToPlain:
    """Test _graph_email_to_plain helper."""

    def test_body_preview(self) -> None:
        msg = {"bodyPreview": "Preview text"}
        assert _graph_email_to_plain(msg) == "Preview text"

    def test_text_body(self) -> None:
        msg = {
            "body": {"contentType": "text", "content": "Plain body"},
        }
        assert _graph_email_to_plain(msg) == "Plain body"

    def test_html_body(self) -> None:
        msg = {
            "body": {"contentType": "html", "content": "<p>Hello <b>world</b></p>"},
        }
        result = _graph_email_to_plain(msg)
        assert "Hello" in result
        assert "world" in result

    def test_empty_message(self) -> None:
        msg = {}
        assert _graph_email_to_plain(msg) == ""
