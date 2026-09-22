from __future__ import annotations

from collections.abc import Callable

from .store import ConversationStore, Message


Responder = Callable[[str, list[dict[str, str]]], str]


class ConversationService:
    """Route channel messages through one durable personal conversation."""

    def __init__(self, store: ConversationStore, responder: Responder):
        self.store = store
        self.responder = responder
        # Optional LLM resource lock — notifies when user is active
        self._resource_lock = None

    def set_resource_lock(self, lock) -> None:
        """Inject the LLM resource lock for user-activity notification."""
        self._resource_lock = lock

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

        # Notify resource lock that user is active — background tasks pause.
        # NOTE: We do NOT call claim_user_priority() here because the
        # responder (LLM call) already uses resource_lock.acquire() via
        # ModelRouter.generate(). Calling claim_user_priority() first would
        # set _user_active, causing acquire() to block until the idle
        # timeout fires — a self-inflicted 120s deadlock.  Instead,
        # claim_user_priority() is called by the web UI *after* the user
        # actively types, not by every handle_message() invocation.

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
