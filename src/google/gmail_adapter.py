"""
Gmail channel adapter.

Normalizes inbound Gmail messages into the shared ConversationService
contract, mirroring the existing :class:`EmailAdapter` pattern but using
the Gmail API instead of IMAP/SMTP.

Inbound flow:
    1. Gmail push notification or polling detects new message
    2. Adapter fetches full message via Gmail API
    3. Maps Gmail thread → conversation_id
    4. Delegates to ConversationService
    5. Sends reply via Gmail API (send)

This adapter sits alongside the existing IMAP-based EmailAdapter —
users choose which to configure.
"""

from __future__ import annotations

import base64
import logging
from email.message import Message
from typing import Any

from googleapiclient.discovery import Resource

from src.channels.base import ChannelAdapter
from src.conversation.service import ConversationService

logger = logging.getLogger(__name__)


def _decode_body(payload: dict) -> tuple[str, str]:
    """Extract plain-text and HTML bodies from a Gmail message payload.

    Returns (plain_text, html).
    """
    plain = ""
    html = ""

    if payload.get("mimeType") == "text/plain" and payload.get("body", {}).get("data"):
        plain = base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8", errors="replace")
    elif payload.get("mimeType") == "text/html" and payload.get("body", {}).get("data"):
        html = base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8", errors="replace")

    for part in payload.get("parts", []):
        p, h = _decode_body(part)
        if p:
            plain += p
        if h:
            html += h

    return plain, html


def _get_header(headers: list[dict], name: str) -> str:
    """Extract a header value by name from Gmail message headers."""
    name_lower = name.lower()
    for h in headers:
        if h.get("name", "").lower() == name_lower:
            return h.get("value", "")
    return ""


class GmailAdapter(ChannelAdapter):
    """Channel adapter backed by the Gmail API.

    Parameters
    ----------
    conversation_service:
        Shared conversation service for message handling.
    profile_id:
        User profile identifier.
    service:
        An authenticated Gmail API ``Resource`` (from
        :class:`GoogleServiceClient`).
    """

    channel = "gmail"

    def __init__(
        self,
        conversation_service: ConversationService,
        profile_id: str,
        service: Resource,
    ) -> None:
        super().__init__(conversation_service, profile_id)
        self._gmail = service

    # -- ChannelAdapter interface -------------------------------------------

    def handle(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Process an inbound Gmail message.

        Expected payload keys:
            - conversation_id: Gmail thread ID
            - message: Email body text
            - sender: Sender email address
            - subject: Email subject
            - message_id: Gmail message ID (for deduplication)
        """
        required = ("conversation_id", "message")
        missing = [k for k in required if not str(payload.get(k, "")).strip()]
        if missing:
            raise ValueError(f"Missing Gmail fields: {', '.join(missing)}")

        external_message_id = payload.get("message_id") or payload.get(
            "external_message_id"
        )

        result = self.conversation_service.handle_message(
            profile_id=self.profile_id,
            channel=self.channel,
            channel_conversation_id=str(payload["conversation_id"]),
            content=str(payload["message"]),
            external_message_id=external_message_id,
        )

        # Send reply via Gmail API if we have a thread
        if not result.get("duplicate", False):
            self._send_reply(
                to=payload.get("sender", ""),
                subject=payload.get("subject", ""),
                body=result.get("answer", ""),
                thread_id=payload.get("thread_id"),
            )

        return result

    # -- Gmail-specific helpers ---------------------------------------------

    def handle_inbound(self, gmail_message: dict) -> dict[str, Any]:
        """Handle an inbound Gmail message (from push notification or polling).

        Parameters
        ----------
        gmail_message:
            Full Gmail message resource (from ``messages.get``).
        """
        headers = gmail_message.get("payload", {}).get("headers", [])
        thread_id = gmail_message.get("threadId", "")
        message_id = gmail_message.get("id", "")

        sender = _get_header(headers, "From")
        subject = _get_header(headers, "Subject")
        in_reply_to = _get_header(headers, "In-Reply-To")

        # Extract body
        plain, html = _decode_body(gmail_message.get("payload", {}))
        body = plain or html or "(empty email)"

        # Resolve conversation ID: use thread_id for threading
        conversation_id = thread_id or message_id

        payload = {
            "conversation_id": conversation_id,
            "message": body,
            "sender": sender,
            "subject": subject,
            "message_id": message_id,
            "in_reply_to": in_reply_to,
            "thread_id": thread_id,
        }

        return self.handle(payload)

    def _send_reply(
        self,
        to: str,
        subject: str,
        body: str,
        thread_id: str | None = None,
    ) -> bool:
        """Send a reply email via the Gmail API."""
        if not to:
            logger.warning("No recipient for Gmail reply")
            return False

        reply_subject = subject
        if not subject.lower().startswith("re:"):
            reply_subject = f"Re: {subject}"

        try:
            message = Message()
            message["To"] = to
            message["Subject"] = reply_subject
            message.set_type("text/plain")
            message.set_payload(body)

            raw = base64.urlsafe_b64encode(message.as_bytes()).decode("utf-8")

            send_body: dict[str, Any] = {"raw": raw}
            if thread_id:
                send_body["threadId"] = thread_id

            self._gmail.users().messages().send(
                userId="me", body=send_body
            ).execute()
            logger.info("Gmail reply sent to %s (thread %s)", to, thread_id)
            return True

        except Exception as exc:
            logger.error("Failed to send Gmail reply: %s", exc)
            return False

    # -- convenience methods for polling / push -----------------------------

    def fetch_recent(self, max_results: int = 25, label_ids: list[str] | None = None) -> list[dict]:
        """Fetch recent unread messages from Gmail.

        Parameters
        ----------
        max_results:
            Maximum messages to fetch.  Capped at 25 per request to
            respect rate limits (25 messages/sec).
        label_ids:
            Filter by Gmail label IDs.  Defaults to ``["INBOX"]``.

        Returns
        -------
        List of full Gmail message resources.
        """
        max_results = min(max_results, 25)
        label_ids = label_ids or ["INBOX"]

        try:
            list_resp = (
                self._gmail.users()
                .messages()
                .list(userId="me", labelIds=label_ids, maxResults=max_results)
                .execute()
            )
        except Exception as exc:
            logger.error("Gmail list failed: %s", exc)
            return []

        messages = []
        for msg_ref in list_resp.get("messages", []):
            try:
                msg = (
                    self._gmail.users()
                    .messages()
                    .get(userId="me", id=msg_ref["id"], format="full")
                    .execute()
                )
                messages.append(msg)
            except Exception as exc:
                logger.warning("Failed to fetch Gmail message %s: %s", msg_ref["id"], exc)

        return messages

    def process_recent(self, max_results: int = 25, label_ids: list[str] | None = None) -> list[dict]:
        """Fetch and process recent messages, returning results."""
        results = []
        for msg in self.fetch_recent(max_results, label_ids):
            try:
                result = self.handle_inbound(msg)
                results.append(result)
            except Exception as exc:
                logger.warning("Failed to process Gmail message: %s", exc)
        return results
