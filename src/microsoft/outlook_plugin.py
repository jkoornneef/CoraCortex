"""
Outlook email ingestion plugin for the RAG corpus.

Fetches emails via the Microsoft Graph API and yields them as
:class:`PluginDocument` instances for the ingestion pipeline.

This plugin is the Graph API counterpart of the existing IMAP-based
:class:`EmailPlugin` and the Gmail API :class:`GmailIngestionPlugin`.
"""

from __future__ import annotations

import html
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator

from src.microsoft.client import MicrosoftGraphClient
from src.plugins.base import DocumentPlugin, PluginDocument
from src.plugins.tool_policy import PluginToolPolicy

logger = logging.getLogger(__name__)


def _graph_email_to_plain(message: dict) -> str:
    """Extract plain text from a Graph API email message."""
    preview = message.get("bodyPreview", "")
    if preview:
        return preview

    body = message.get("body", {})
    content = body.get("content", "")
    content_type = body.get("contentType", "text")

    if content_type == "text":
        return content

    if content_type == "html":
        text = re.sub(r"<[^>]+>", " ", content)
        text = html.unescape(text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    return content


class OutlookIngestionPlugin(DocumentPlugin):
    """Plugin for ingesting Outlook email via the Microsoft Graph API.

    Parameters
    ----------
    config:
        Plugin configuration dict:

        - ``graph_client``: Authenticated MicrosoftGraphClient (injected)
        - ``folder``: Mail folder to ingest from (default: "inbox")
        - ``max_results``: Max messages per fetch cycle (default: 25)
        - ``filter_query``: OData filter string
        - ``source_type``: Source type label (default: "outlook_mail")
    tool_policy:
        Optional tool/capability restrictions.
    """

    name = "outlook_mail"
    version = "1.0.0"
    description = "Outlook email ingestion plugin (Microsoft Graph API)"

    def __init__(self, config: dict, tool_policy: PluginToolPolicy | None = None):
        super().__init__(config, tool_policy=tool_policy)

        self._graph: MicrosoftGraphClient | None = config.get("graph_client")
        self.folder: str = config.get("folder", "inbox")
        self.max_results: int = min(config.get("max_results", 25), 25)
        self.filter_query: str = config.get("filter_query", "")
        self.source_type: str = config.get("source_type", "outlook_mail")

    def validate_config(self) -> bool:
        if self._graph is None:
            logger.warning(
                "OutlookIngestionPlugin: no graph_client provided. "
                "Plugin will be inactive until a client is injected."
            )
            return False
        return True

    def discover_documents(self) -> Generator[Path, None, None]:
        """Discover Outlook messages as virtual paths."""
        if self._graph is None:
            return

        params: dict = {
            "$top": self.max_results,
            "$orderby": "receivedDateTime desc",
            "$select": "id",
        }
        if self.filter_query:
            params["$filter"] = self.filter_query

        try:
            result = self._graph.get(
                f"/me/mailFolders/{self.folder}/messages",
                params=params,
            )
            if result is None:
                return

            for msg in result.get("value", []):
                msg_id = msg.get("id")
                if msg_id:
                    yield Path(f"outlook://{msg_id}")

        except Exception as exc:
            logger.error("Outlook message discovery failed: %s", exc)

    def load_document(self, file_path: Path) -> PluginDocument:
        """Load an Outlook message by ID and return a PluginDocument."""
        message_id = file_path.name  # "outlook://<id>" → "<id>"

        if self._graph is None:
            raise RuntimeError("Graph client not configured")

        msg = self._graph.get(
            f"/me/messages/{message_id}",
            params={"$select": "id,subject,from,toRecipients,body,conversationId,receivedDateTime,importance,hasAttachments"},
        )
        if msg is None:
            raise RuntimeError(f"Failed to fetch message {message_id}")

        sender_obj = msg.get("from", {}).get("emailAddress", {})
        sender = sender_obj.get("address", "")
        sender_name = sender_obj.get("name", "")

        to_recipients = msg.get("toRecipients", [])
        to_str = ", ".join(
            r.get("emailAddress", {}).get("address", "") for r in to_recipients
        )

        subject = msg.get("subject", "")
        date_str = msg.get("receivedDateTime", "")
        body_text = _graph_email_to_plain(msg)
        conversation_id = msg.get("conversationId", "")

        content = f"From: {sender_name} <{sender}>\nTo: {to_str}\nSubject: {subject}\nDate: {date_str}\n\n{body_text}"

        return PluginDocument(
            file_path=file_path,
            content=content,
            source_type=self.source_type,
            plugin_metadata={
                "message_id": message_id,
                "conversation_id": conversation_id,
                "sender": sender,
                "sender_name": sender_name,
                "to": to_str,
                "subject": subject,
                "date": date_str,
                "importance": msg.get("importance", "normal"),
                "has_attachments": msg.get("hasAttachments", False),
            },
            file_name=f"{subject or 'no-subject'}.eml",
            file_size_bytes=len(content.encode()),
            detected_language="en",
        )

    def get_sync_state(self) -> dict:
        """Return current sync state for monitoring."""
        return {
            "plugin": self.name,
            "folder": self.folder,
            "max_results": self.max_results,
        }
