"""
Outlook email channel adapter via Microsoft Graph API.

Normalizes inbound Outlook/Gmail messages into the shared
ConversationService contract, mirroring the existing
:class:`EmailAdapter` and :class:`GmailAdapter` patterns but using
the Microsoft Graph API.

This adapter sits alongside the existing IMAP-based EmailAdapter and
Gmail API adapter — users choose which to configure.
"""

from __future__ import annotations

import base64
import html
import logging
from typing import Any

from src.channels.base import ChannelAdapter
from src.conversation.service import ConversationService
from src.microsoft.client import MicrosoftGraphClient

logger = logging.getLogger(__name__)


def _graph_email_to_plain(message: dict) -> str:
    """Extract plain text from a Graph API email message."""
    # Try bodyPreview first (already plain text)
    preview = message.get("bodyPreview", "")
    if preview:
        return preview

    # Fall back to body content
    body = message.get("body", {})
    content = body.get("content", "")
    content_type = body.get("contentType", "text")

    if content_type == "text":
        return content

    # HTML → strip tags for plain text
    if content_type == "html":
        import re
        text = re.sub(r"<[^>]+>", " ", content)
        text = html.unescape(text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    return content


class OutlookAdapter(ChannelAdapter):
    """Channel adapter backed by the Microsoft Graph API.

    Parameters
    ----------
    conversation_service:
        Shared conversation service for message handling.
    profile_id:
        User profile identifier.
    client:
        An authenticated :class:`MicrosoftGraphClient`.
    """

    channel = "outlook"

    def __init__(
        self,
        conversation_service: ConversationService,
        profile_id: str,
        client: MicrosoftGraphClient,
    ) -> None:
        super().__init__(conversation_service, profile_id)
        self._graph = client

    # -- ChannelAdapter interface -------------------------------------------

    def handle(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Process an inbound Outlook message.

        Expected payload keys:
            - conversation_id: Thread/conversation ID
            - message: Email body text
            - sender: Sender email address
            - subject: Email subject
            - message_id: Graph message ID (for deduplication)
        """
        required = ("conversation_id", "message")
        missing = [k for k in required if not str(payload.get(k, "")).strip()]
        if missing:
            raise ValueError(f"Missing Outlook fields: {', '.join(missing)}")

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

        # Send reply via Graph API
        if not result.get("duplicate", False):
            self._send_reply(
                to=payload.get("sender", ""),
                subject=payload.get("subject", ""),
                body=result.get("answer", ""),
                conversation_id=payload.get("conversation_id"),
                message_id=str(payload.get("message_id") or ""),
            )

        return result

    # -- Outlook-specific helpers -------------------------------------------

    def handle_inbound(self, graph_message: dict) -> dict[str, Any]:
        """Handle an inbound email from Graph API notification or polling.

        Parameters
        ----------
        graph_message:
            Full Graph API message resource.
        """
        sender = ""
        sender_obj = graph_message.get("from", {}).get("emailAddress", {})
        if sender_obj:
            sender = sender_obj.get("address", "")

        subject = graph_message.get("subject", "")
        body_text = _graph_email_to_plain(graph_message)
        message_id = graph_message.get("id", "")
        conversation_id = graph_message.get("conversationId", message_id)

        payload = {
            "conversation_id": conversation_id,
            "message": body_text or "(empty email)",
            "sender": sender,
            "subject": subject,
            "message_id": message_id,
            "thread_id": conversation_id,
        }

        return self.handle(payload)

    def _send_reply(
        self,
        to: str,
        subject: str,
        body: str,
        conversation_id: str | None = None,
        message_id: str = "",
    ) -> bool:
        """Send a reply email via the Graph API."""
        if not to:
            logger.warning("No recipient for Outlook reply")
            return False

        reply_subject = subject
        if not subject.lower().startswith("re:"):
            reply_subject = f"Re: {subject}"

        try:
            # /me/messages/{id}/reply needs a MESSAGE id.  Passing a
            # conversationId gets 400 ErrorInvalidOperation —
            # "ConversationId isn't supported in the context of this
            # operation" (seen live 2026-09-28) — which dropped every reply.
            if message_id:
                result = self._graph.post(
                    f"/me/messages/{message_id}/reply",
                    json={"comment": body},
                )
                if result is not None:
                    logger.info(
                        "Outlook reply sent to %s (message %s)", to, message_id
                    )
                    return True

            # Fallback: create and send new message
            new_message = {
                "subject": reply_subject,
                "body": {"contentType": "Text", "content": body},
                "toRecipients": [
                    {"emailAddress": {"address": to}}
                ],
            }
            result = self._graph.post("/me/sendMail", json={"message": new_message})
            if result is not None:
                logger.info("Outlook message sent to %s", to)
                return True

            return False

        except Exception as exc:
            logger.error("Failed to send Outlook reply: %s", exc)
            return False

    # -- convenience methods ------------------------------------------------

    def fetch_recent(self, max_results: int = 25, folder: str = "inbox") -> list[dict]:
        """Fetch recent messages from Outlook.

        Parameters
        ----------
        max_results:
            Maximum messages to fetch.  Capped at 25 per request.
        folder:
            Mail folder to read from.

        Returns
        -------
        List of Graph API message resources.
        """
        max_results = min(max_results, 25)

        result = self._graph.get(
            f"/me/mailFolders/{folder}/messages",
            params={
                "$top": max_results,
                "$orderby": "receivedDateTime desc",
                "$select": "id,subject,from,bodyPreview,body,conversationId,receivedDateTime",
            },
        )
        if result is None:
            return []
        return result.get("value", [])

    def process_recent(self, max_results: int = 25, folder: str = "inbox") -> list[dict]:
        """Fetch and process recent messages, returning results."""
        results = []
        for msg in self.fetch_recent(max_results, folder):
            try:
                result = self.handle_inbound(msg)
                results.append(result)
            except Exception as exc:
                logger.warning("Failed to process Outlook message: %s", exc)
        return results
