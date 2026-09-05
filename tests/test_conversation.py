from pathlib import Path

import pytest

from src.channels.web import WebChatAdapter
from src.conversation import ConversationService, ConversationStore


def test_web_messages_persist_history_and_deduplicate(tmp_path: Path):
    calls = []

    def responder(content, history):
        calls.append((content, history))
        return f"answer to {content}"

    with ConversationStore(tmp_path / "conversation.db") as store:
        service = ConversationService(store, responder)
        web = WebChatAdapter(service, profile_id="owner")

        first = web.handle({
            "conversation_id": "browser-1",
            "message_id": "msg-1",
            "message": "What did we do in Aruba?",
        })
        second = web.handle({
            "conversation_id": "browser-1",
            "message_id": "msg-2",
            "message": "When was that?",
        })
        duplicate = web.handle({
            "conversation_id": "browser-1",
            "message_id": "msg-2",
            "message": "When was that?",
        })

        assert first["duplicate"] is False
        assert second["duplicate"] is False
        assert duplicate["duplicate"] is True
        assert duplicate["answer"] == second["answer"]
        assert calls[1][1] == [
            {"role": "user", "content": "What did we do in Aruba?"},
            {"role": "assistant", "content": "answer to What did we do in Aruba?"},
            {"role": "user", "content": "When was that?"},
        ]
        assert len(store.list_messages(first["conversation_id"])) == 4


def test_web_adapter_rejects_empty_payload(tmp_path: Path):
    with ConversationStore(tmp_path / "conversation.db") as store:
        web = WebChatAdapter(ConversationService(store, lambda content, history: "ok"), "owner")
        with pytest.raises(ValueError, match="conversation_id"):
            web.handle({"message": "hello"})
