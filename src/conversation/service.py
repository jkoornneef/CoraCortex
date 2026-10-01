from __future__ import annotations

import inspect
import logging
from collections.abc import Callable

from .state import Conversation, ConversationRegistry
from .store import ConversationStore, Message

logger = logging.getLogger(__name__)

# A responder may take the modern 3-argument form (query, history, state) or
# the legacy 2-argument form.  Both are supported: the state-carrying form
# is what lets SkillSession and TimeState reach the LLM, but third-party and
# test responders written against the old signature must keep working, so the
# arity is detected once at construction rather than assumed.
Responder = Callable[..., str]


def _responder_arity(fn: Callable[..., str]) -> int:
    """Number of positional parameters *fn* accepts (2 or 3)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):  # builtins / C callables
        return 3
    positional = 0
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            return 3  # *args can take the state
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional += 1
    return 3 if positional >= 3 else 2


class ConversationService:
    """Route channel messages through one durable personal conversation."""

    def __init__(self, store: ConversationStore, responder: Responder,
                 state_registry: ConversationRegistry | None = None):
        self.store = store
        self.responder = responder
        # Optional LLM resource lock — notifies when user is active
        self._resource_lock = None
        # Per-conversation SkillSession / TimeState.  Created here rather
        # than in the responder so two turns of the same conversation share
        # one SkillSession (which is what makes the TTL mean anything).
        self.state = state_registry or ConversationRegistry()
        self._responder_takes_state = _responder_arity(responder) >= 3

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
        if self._responder_takes_state:
            state = self.state.get_or_create(
                conversation_id,
                profile_id=profile_id,
                channel=channel,
                channel_conversation_id=channel_conversation_id,
            )
            answer = self.responder(content, history, state)
        else:
            # Legacy 2-arg responder: no per-conversation state crosses the
            # boundary, so the response gets a now-only time header and no
            # skill session — exactly the behaviour before Phase 1.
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
