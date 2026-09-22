from __future__ import annotations

from typing import Any

from src.channels.base import ChannelAdapter
from src.conversation.service import ConversationService


class WebChatAdapter(ChannelAdapter):
    """Normalize web requests into the shared conversation service contract."""

    channel = "web"

    def __init__(self, conversation_service, profile_id: str, resource_lock=None):
        super().__init__(conversation_service, profile_id)
        self._resource_lock = resource_lock

    def handle(self, payload: dict[str, Any]) -> dict[str, Any]:
        required = ("conversation_id", "message")
        missing = [key for key in required if not str(payload.get(key, "")).strip()]
        if missing:
            raise ValueError(f"Missing web chat fields: {', '.join(missing)}")

        # Notify resource lock that the user is actively chatting —
        # background tasks should pause.  This is called BEFORE the
        # conversation service processes the message so the lock is set
        # before any LLM calls begin.
        if self._resource_lock is not None:
            self._resource_lock.claim_user_priority(task_id="chat:web")

        return self.conversation_service.handle_message(
            profile_id=self.profile_id,
            channel=self.channel,
            channel_conversation_id=str(payload["conversation_id"]),
            content=str(payload["message"]),
            external_message_id=payload.get("message_id"),
        )
