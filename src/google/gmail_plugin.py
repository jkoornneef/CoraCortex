"""
Gmail ingestion plugin for the RAG corpus.

Fetches emails via the Gmail API and yields them as :class:`PluginDocument`
instances for the ingestion pipeline.  Supports label-based filtering and
incremental sync via ``historyId`` tracking.

This plugin is the Google API counterpart of the existing IMAP-based
:class:`EmailPlugin` — users choose which to configure.
"""

from __future__ import annotations

import base64
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator

from googleapiclient.discovery import Resource

from src.plugins.base import DocumentPlugin, PluginDocument
from src.plugins.tool_policy import PluginToolPolicy

logger = logging.getLogger(__name__)


def _decode_body(payload: dict) -> tuple[str, str]:
    """Extract plain-text and HTML from a Gmail message payload."""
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
    name_lower = name.lower()
    for h in headers:
        if h.get("name", "").lower() == name_lower:
            return h.get("value", "")
    return ""


class GmailIngestionPlugin(DocumentPlugin):
    """Plugin for ingesting Gmail messages via the Gmail API.

    Parameters
    ----------
    config:
        Plugin configuration dict:

        - ``gmail_service``: Authenticated Gmail API Resource (injected)
        - ``labels``: List of Gmail label IDs to include (default: ["INBOX"])
        - ``max_results``: Max messages per fetch cycle (default: 25)
        - ``query``: Gmail search query string (e.g. "after:2026/01/01")
        - ``history_id_path``: Path to store historyId for incremental sync
        - ``source_type``: Source type label (default: "gmail")
    tool_policy:
        Optional tool/capability restrictions.
    """

    name = "gmail"
    version = "1.0.0"
    description = "Gmail ingestion plugin (Google API)"

    def __init__(self, config: dict, tool_policy: PluginToolPolicy | None = None):
        super().__init__(config, tool_policy=tool_policy)

        self._gmail: Resource | None = config.get("gmail_service")
        self.labels: list[str] = config.get("labels", ["INBOX"])
        self.max_results: int = min(config.get("max_results", 25), 25)
        self.query: str = config.get("query", "")
        self.source_type: str = config.get("source_type", "gmail")

        history_path = config.get("history_id_path", "data/google_gmail_history.json")
        self._history_path = Path(history_path)
        self._history_id: str | None = self._load_history_id()

    # -- config validation --------------------------------------------------

    def validate_config(self) -> bool:
        if self._gmail is None:
            logger.warning(
                "GmailIngestionPlugin: no gmail_service provided. "
                "Plugin will be inactive until a service is injected."
            )
            return False
        return True

    # -- history tracking ---------------------------------------------------

    def _load_history_id(self) -> str | None:
        if self._history_path.exists():
            try:
                data = json.loads(self._history_path.read_text())
                return data.get("history_id")
            except Exception:
                return None
        return None

    def _save_history_id(self, history_id: str) -> None:
        self._history_path.parent.mkdir(parents=True, exist_ok=True)
        self._history_path.write_text(json.dumps({"history_id": history_id}))

    # -- DocumentPlugin interface -------------------------------------------

    def discover_documents(self) -> Generator[Path, None, None]:
        """Discover Gmail messages as virtual paths.

        Since Gmail messages aren't files on disk, we use a virtual path
        scheme: ``gmail://<message_id>``.  The ingestion pipeline's
        GenericDocumentProcessor handles these via the ``load_document``
        override.
        """
        if self._gmail is None:
            return

        try:
            list_kwargs: dict = {
                "userId": "me",
                "labelIds": self.labels,
                "maxResults": self.max_results,
            }
            if self.query:
                list_kwargs["q"] = self.query

            list_resp = self._gmail.users().messages().list(**list_kwargs).execute()

            for msg_ref in list_resp.get("messages", []):
                yield Path(f"gmail://{msg_ref['id']}")

        except Exception as exc:
            logger.error("Gmail message discovery failed: %s", exc)

    def load_document(self, file_path: Path) -> PluginDocument:
        """Load a Gmail message by ID and return a PluginDocument."""
        message_id = file_path.name  # "gmail://<id>" → "<id>"

        if self._gmail is None:
            raise RuntimeError("Gmail service not configured")

        msg = (
            self._gmail.users()
            .messages()
            .get(userId="me", id=message_id, format="full")
            .execute()
        )

        headers = msg.get("payload", {}).get("headers", [])
        sender = _get_header(headers, "From")
        to = _get_header(headers, "To")
        subject = _get_header(headers, "Subject")
        date_str = _get_header(headers, "Date")
        thread_id = msg.get("threadId", "")

        plain, html = _decode_body(msg.get("payload", {}))
        body = plain or html or "(empty email)"

        # Build content for ingestion
        content = f"From: {sender}\nTo: {to}\nSubject: {subject}\nDate: {date_str}\n\n{body}"

        # Track historyId for incremental sync
        new_history_id = msg.get("historyId")
        if new_history_id:
            self._save_history_id(new_history_id)

        return PluginDocument(
            file_path=file_path,
            content=content,
            source_type=self.source_type,
            plugin_metadata={
                "message_id": message_id,
                "thread_id": thread_id,
                "sender": sender,
                "to": to,
                "subject": subject,
                "date": date_str,
                "label_ids": msg.get("labelIds", []),
                "history_id": new_history_id,
            },
            file_name=f"{subject or 'no-subject'}.eml",
            file_size_bytes=len(content.encode()),
            detected_language="en",
        )

    def get_sync_state(self) -> dict:
        """Return current sync state for monitoring."""
        return {
            "plugin": self.name,
            "history_id": self._history_id,
            "labels": self.labels,
            "max_results": self.max_results,
        }
