"""
Email communication adapter.

Normalizes inbound email messages into the shared ConversationService contract.
Handles reply threading, deduplication, and outbound response via smtplib.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any

from src.channels.base import ChannelAdapter
from src.channels.email_transport import send_email
from src.config import EmailConfig
from src.ingestion.email_utils import ParsedEmail
from src.conversation.service import ConversationService

logger = logging.getLogger(__name__)


class EmailAdapter(ChannelAdapter):
    """Normalize email requests into the shared conversation service contract.

    Inbound flow (via IDLE service):
        1. IDLE detects new message
        2. IDLE service calls handle_inbound(parsed_email)
        3. Adapter maps thread -> conversation_id, delegates to ConversationService
        4. Adapter sends reply via smtplib

    Outbound flow (manual):
        1. Code calls handle() with email payload
        2. Adapter delegates to ConversationService
        3. Adapter sends reply via smtplib
    """

    channel = "email"

    def __init__(
        self,
        conversation_service: ConversationService,
        profile_id: str,
        config: EmailConfig | None = None,
        resource_lock=None,
    ) -> None:
        super().__init__(conversation_service, profile_id)
        self.config = config
        self._resource_lock = resource_lock

    @contextmanager
    def _user_priority(self):
        """Mark this thread as serving a user turn for the LLM lock.

        An email reply is a user turn exactly as much as a web one: the
        lock's user-active flag is global, so an email turn that never
        claimed priority would be treated as background — it would neither
        defer to a web user nor be protected from background work, and a
        scheduled ingest could hold the LLM while the reply waited.

        ``claim_user_priority`` also exempts the calling thread from the
        lock's own user-active gate, so the turn does not block on the flag
        it just raised.  ``clear_user_priority`` in the ``finally``
        un-marks the thread afterwards; the IDLE service reuses its worker
        for polling, and a poller must not stay privileged.

        A no-op when no lock is wired (tests, scripts).
        """
        if self._resource_lock is None:
            yield
            return
        self._resource_lock.claim_user_priority(task_id="chat:email")
        try:
            yield
        finally:
            self._resource_lock.clear_user_priority()

    def handle(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Process an inbound email message.

        Expected payload keys:
            - conversation_id: Thread ID or email address for new threads
            - message: Email body text
            - sender: Sender email address
            - subject: Email subject
            - message_id: Message-ID header (for deduplication)
            - in_reply_to: In-Reply-To header (for threading)
        """
        required = ("conversation_id", "message")
        missing = [key for key in required if not str(payload.get(key, "")).strip()]
        if missing:
            raise ValueError(f"Missing email fields: {', '.join(missing)}")

        # Use message_id for deduplication if available
        external_message_id = payload.get("message_id") or payload.get(
            "external_message_id"
        )

        with self._user_priority():
            # Routing turn context (plan Phase 3) — same contract as the
            # web adapter: per-turn model accounting for accept-lists.
            from src.llm.model_routing import begin_turn, end_turn
            begin_turn()
            try:
                result = self.conversation_service.handle_message(
                    profile_id=self.profile_id,
                    channel=self.channel,
                    channel_conversation_id=str(payload["conversation_id"]),
                    content=str(payload["message"]),
                    external_message_id=external_message_id,
                )
            finally:
                end_turn()

        # Send reply via smtplib if config is available
        if self.config and not result.get("duplicate", False):
            self._send_reply(
                to=payload.get("sender", ""),
                subject=payload.get("subject", ""),
                body=result.get("answer", ""),
                in_reply_to=external_message_id,
            )

        return result

    def handle_inbound(self, parsed: ParsedEmail) -> dict[str, Any]:
        """Handle an inbound email from the IDLE service.

        This is the primary entry point for real-time email processing.
        Maps email threading to conversation threading.
        """
        # Determine conversation_id from thread
        conversation_id = self._resolve_conversation_id(parsed)

        # Build payload for handle()
        payload = {
            "conversation_id": conversation_id,
            "message": parsed.body_plain or parsed.body_html or "(empty email)",
            "sender": parsed.sender,
            "subject": parsed.subject,
            "message_id": parsed.message_id,
            "in_reply_to": parsed.in_reply_to,
        }

        return self.handle(payload)

    def _resolve_conversation_id(self, parsed: ParsedEmail) -> str:
        """Resolve email thread to conversation_id.

        For replies (has In-Reply-To), use the thread_id.
        For new threads, use the Message-ID.
        """
        if parsed.in_reply_to:
            # Reply -- use the root message's ID as conversation_id
            return parsed.thread_id or parsed.in_reply_to
        else:
            # New thread -- use this message's ID
            return parsed.message_id or f"email-{id(parsed)}"

    def _send_reply(
        self,
        to: str,
        subject: str,
        body: str,
        in_reply_to: str | None = None,
    ) -> bool:
        """Send a reply email via smtplib."""
        if not self.config:
            return False

        if not to:
            logger.warning("No recipient for reply")
            return False

        # Format reply subject
        reply_subject = subject
        if not subject.lower().startswith("re:"):
            reply_subject = f"Re: {subject}"

        return send_email(
            config=self.config,
            to=to,
            subject=reply_subject,
            body=body,
            in_reply_to=in_reply_to,
        )
