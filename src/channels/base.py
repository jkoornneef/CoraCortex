"""
Base class for channel adapters.

Every communication channel (web, email, Slack, Discord, …) implements
this interface so the rest of the application interacts with them uniformly.

A channel adapter has one job: **normalise its transport-specific payload
into the shared :class:`ConversationService` contract.**

Subclasses must set the ``channel`` class attribute and implement ``handle``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.conversation.service import ConversationService


class ChannelAdapter(ABC):
    """Abstract base for all channel adapters."""

    channel: str  # e.g. "web", "email", "slack"

    def __init__(self, conversation_service: ConversationService, profile_id: str) -> None:
        self.conversation_service = conversation_service
        self.profile_id = profile_id

    @abstractmethod
    def handle(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Process an inbound message and return a response dict.

        The adapter must extract channel-specific fields from *payload* and
        forward them to :meth:`ConversationService.handle_message`.

        Returns
        -------
        dict
            At minimum ``{"answer": ..., "conversation_id": ..., "message_id": ...}``.
        """
        ...
