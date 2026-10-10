from __future__ import annotations

from contextlib import contextmanager
from typing import Any

from src.channels.base import ChannelAdapter
from src.conversation.service import ConversationService
from src.llm.model_routing import begin_turn, end_turn


class WebChatAdapter(ChannelAdapter):
    """Normalize web requests into the shared conversation service contract."""

    channel = "web"

    def __init__(self, conversation_service, profile_id: str, resource_lock=None):
        super().__init__(conversation_service, profile_id)
        self._resource_lock = resource_lock

    @contextmanager
    def _user_priority(self):
        """Mark this thread as serving a user turn for the LLM lock.

        The claim happens BEFORE the message is processed so the flag is
        set before any LLM call begins, and it also marks *this* thread,
        which is what exempts the turn from the lock's own user-active
        gate. Without that, this request's first LLM call would block on
        the flag just raised here and stall for the full idle timeout.

        ``clear_user_priority`` in the ``finally`` un-marks the thread once
        the turn is done, so the same pooled request thread goes back to
        being ordinary background work if it later serves one. That matters
        because the web server is a ``ThreadingHTTPServer``.

        A no-op when no lock is wired (tests, scripts).
        """
        if self._resource_lock is None:
            yield
            return
        self._resource_lock.claim_user_priority(task_id="chat:web")
        try:
            yield
        finally:
            self._resource_lock.clear_user_priority()

    def handle(self, payload: dict[str, Any]) -> dict[str, Any]:
        required = ("conversation_id", "message")
        missing = [key for key in required if not str(payload.get(key, "")).strip()]
        if missing:
            raise ValueError(f"Missing web chat fields: {', '.join(missing)}")

        # Background tasks pause for the duration of the turn.
        with self._user_priority():
            # Routing turn context (plan Phase 3): records which models
            # this turn loaded, for the ``same_turn`` accept-list scope and
            # the Phase 6 release hook.  Per-request-thread safe: the web
            # server is thread-per-request and the contextvar is per-context.
            begin_turn()
            try:
                return self.conversation_service.handle_message(
                    profile_id=self.profile_id,
                    channel=self.channel,
                    channel_conversation_id=str(payload["conversation_id"]),
                    content=str(payload["message"]),
                    external_message_id=payload.get("message_id"),
                )
            finally:
                end_turn()
