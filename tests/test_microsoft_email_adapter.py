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

    def test_send_reply_uses_message_id_not_conversation(self) -> None:
        """/me/messages/{id}/reply needs a MESSAGE id — a conversationId
        gets 400 ErrorInvalidOperation and the reply is lost."""
        adapter = self._make_adapter()
        adapter._graph.post.return_value = {}

        result = adapter._send_reply(
            to="a@b.c",
            subject="Cora test",
            body="Answer",
            conversation_id="AAQk-CONVERSATION",
            message_id="AQMk-MESSAGE",
        )

        assert result is True
        adapter._graph.post.assert_called_once_with(
            "/me/messages/AQMk-MESSAGE/reply", json={"comment": "Answer"}
        )

    def test_send_reply_falls_back_to_send_mail(self) -> None:
        """Reply endpoint unavailable → new message via /me/sendMail."""
        adapter = self._make_adapter()
        adapter._graph.post.side_effect = [None, {}]

        result = adapter._send_reply(
            to="a@b.c",
            subject="Cora test",
            body="Answer",
            message_id="AQMk-MESSAGE",
        )

        assert result is True
        assert adapter._graph.post.call_count == 2
        fallback = adapter._graph.post.call_args_list[1]
        assert fallback.args[0] == "/me/sendMail"
        sent = fallback.kwargs["json"]["message"]
        assert sent["subject"].startswith("Re:")
        assert sent["toRecipients"][0]["emailAddress"]["address"] == "a@b.c"

    def test_send_reply_without_message_id_uses_send_mail(self) -> None:
        adapter = self._make_adapter()
        adapter._graph.post.return_value = {}

        result = adapter._send_reply(
            to="a@b.c", subject="Hi", body="Answer",
            conversation_id="AAQk-CONVERSATION",
        )

        assert result is True
        adapter._graph.post.assert_called_once()
        assert adapter._graph.post.call_args.args[0] == "/me/sendMail"

    def test_handle_inbound_replies_to_the_message(self) -> None:
        """End to end: inbound message id (not conversationId) is used."""
        adapter = self._make_adapter()
        adapter.conversation_service.handle_message.return_value = {
            "answer": "Got it!",
            "conversation_id": "conv_1",
            "message_id": "msg_1",
        }
        adapter._graph.post.return_value = {}

        adapter.handle_inbound({
            "id": "AQMk-MESSAGE",
            "subject": "Cora test",
            "bodyPreview": "Hi there",
            "from": {"emailAddress": {"address": "sender@test.com"}},
            "conversationId": "AAQk-CONVERSATION",
        })

        adapter._graph.post.assert_called_once_with(
            "/me/messages/AQMk-MESSAGE/reply", json={"comment": "Got it!"}
        )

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
