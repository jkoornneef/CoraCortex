from __future__ import annotations

from src.conversation.service import ConversationService


class WebChatAdapter:
    """Normalize web requests into the shared conversation service contract."""

    channel = "web"

    def __init__(self, conversation_service: ConversationService, profile_id: str):
        self.conversation_service = conversation_service
        self.profile_id = profile_id

    def handle(self, payload: dict) -> dict:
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
