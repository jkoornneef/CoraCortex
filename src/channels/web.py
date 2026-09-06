from __future__ import annotations

from typing import Any

from src.channels.base import ChannelAdapter
from src.conversation.service import ConversationService


class WebChatAdapter(ChannelAdapter):
    """Normalize web requests into the shared conversation service contract."""

    channel = "web"

    def handle(self, payload: dict[str, Any]) -> dict[str, Any]:
        required = ("conversation_id", "message")
        missing = [key for key in required if not str(payload.get(key, "")).strip()]
        if missing:
            raise ValueError(f"Missing web chat fields: {', '.join(missing)}")

        return self.conversation_service.handle_message(
            profile_id=self.profile_id,
            channel=self.channel,
            channel_conversation_id=str(payload["conversation_id"]),
            content=str(payload["message"]),
            external_message_id=payload.get("message_id"),
        )
