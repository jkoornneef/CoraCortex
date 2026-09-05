from __future__ import annotations

from collections.abc import Callable

from .store import ConversationStore, Message


Responder = Callable[[str, list[dict[str, str]]], str]


class ConversationService:
    """Route channel messages through one durable personal conversation."""

    def __init__(self, store: ConversationStore, responder: Responder):
        self.store = store
        self.responder = responder

    def handle_message(
        self,
        *,
        profile_id: str,
        channel: str,
        channel_conversation_id: str,
        content: str,
        external_message_id: str | None = None,
    ) -> dict:
        content = content.strip()
        if not content:
            raise ValueError("Message content cannot be empty")

        existing = self.store.find_message(channel, external_message_id)
        if existing is not None:
            return self._result(existing.conversation_id, existing, duplicate=True)

        conversation_id = self.store.get_or_create_conversation(
            profile_id, channel, channel_conversation_id
        )
        user_message = self.store.add_message(
            conversation_id,
            "user",
            content,
            channel,
            external_message_id,
        )
        history = [
            {"role": message.role, "content": message.content}
            for message in self.store.list_messages(conversation_id)
        ]
        answer = self.responder(content, history)
        assistant_message = self.store.add_message(
            conversation_id,
            "assistant",
            answer,
            "assistant",
        )
        return {
            "conversation_id": conversation_id,
            "message_id": assistant_message.message_id,
            "answer": assistant_message.content,
            "duplicate": False,
            "user_message_id": user_message.message_id,
        }

    def _result(self, conversation_id: str, message: Message, duplicate: bool) -> dict:
        messages = self.store.list_messages(conversation_id)
        answer = next(
            (
                item.content
                for item in messages
                if item.message_id > message.message_id and item.role == "assistant"
            ),
            "",
        )
        return {
            "conversation_id": conversation_id,
            "message_id": message.message_id,
            "answer": answer,
            "duplicate": duplicate,
            "user_message_id": message.message_id,
        }
