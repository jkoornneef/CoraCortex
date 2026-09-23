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
        # Sync-state store (SyncStateStore) — injected at startup for
        # delta-query catch-up.  ``None`` (tests, CLI) = list fallback.
        self._state = config.get("sync_state")
        self.folder: str = config.get("folder", "inbox")
        self.max_results: int = min(config.get("max_results", 25), 25)
        self.filter_query: str = config.get("filter_query", "")
        self.source_type: str = config.get("source_type", "outlook_mail")
        # Shared email cache root — materialized .eml files land here and
        # are ingested by EmailPlugin (one path for all mail providers).
        self._cache_root = Path(config.get("cache_path", "./data/email_cache"))

    def validate_config(self) -> bool:
        if self._graph is None:
            logger.warning(
                "OutlookIngestionPlugin: no graph_client provided. "
                "Plugin will be inactive until a client is injected."
            )
            return False
        return True

    def discover_documents(self) -> Generator[Path, None, None]:
        """Discover Outlook messages as virtual paths.

        Incremental sync tiers (mirrors the IMAP catch-up ladder):

        1. Stored Graph delta state → ``messages/delta`` — only what
           changed since the last cycle (and across restarts), including
           ``@removed`` deletes/moves (which simply aren't yielded).
        2. No state / delta unavailable → the regular throttled folder
           listing below (first run or fallback).
        """
        if self._graph is None:
            return

        try:
            message_ids = self._discover_delta()
            if message_ids is None:
                message_ids = self._discover_list()
            for message_id in message_ids:
                yield Path(f"outlook://{message_id}")

        except Exception as exc:
            logger.error("Outlook message discovery failed: %s", exc)

    def _discover_delta(self) -> list[str] | None:
        """Tier 1 — Graph delta query. ``None`` → fall back to listing."""
        if self._state is None:
            return None

        from src.microsoft.delta import GraphDeltaPuller

        puller = GraphDeltaPuller(
            self._graph,
            self._state,
            key="ms_mail",
            initial_path=f"/me/mailFolders/{self.folder}/messages/delta",
            initial_params={
                "$select": "id,isDeleted",
                "$orderby": "receivedDateTime desc",
            },
            page_size=self.max_results,
            max_pages=1,
        )
        batch = puller.fetch()
        if batch is None:
            return None
        return [
            str(item["id"])
            for item in batch.items
            if item.get("id") and not item.get("isDeleted")
        ]

    def _discover_list(self) -> list[str]:
        """Tier 2 — regular folder listing (first run / fallback)."""
        params: dict = {
            "$top": self.max_results,
            "$orderby": "receivedDateTime desc",
            "$select": "id",
        }
        if self.filter_query:
            params["$filter"] = self.filter_query

        result = self._graph.get(
            f"/me/mailFolders/{self.folder}/messages",
            params=params,
        )
        if result is None or not isinstance(result, dict):
            return []

        ids: list[str] = []
        for msg in result.get("value", []) or []:
            if isinstance(msg, dict) and msg.get("id"):
                ids.append(str(msg["id"]))
        return ids

    def load_document(self, file_path: Path) -> PluginDocument:
        """Materialize the message MIME into the shared email cache, then
        parse it via :class:`EmailPlugin` — one parser for all providers.

        The returned ``file_path`` is the cache ``.eml`` (not the virtual
        ``outlook://`` path) so document identity/dedupe is unified with
        IMAP and Gmail mail.
        """
        message_id = file_path.name  # "outlook://<id>" → "<id>"
        eml_path = self.materialize(message_id)

        from src.plugins.email.plugin import EmailPlugin
        return EmailPlugin({
            "cache_path": str(self._cache_root),
            "source_type": self.source_type,
        }).load_document(eml_path)

    def materialize(self, message_id: str) -> Path:
        """Fetch the raw MIME (``/$value``) and write it to the email cache."""
        if self._graph is None:
            raise RuntimeError("Graph client not configured")
        raw = self._graph.get_bytes(f"/me/messages/{message_id}/$value")
        if not raw:
            raise RuntimeError(f"Failed to fetch MIME for message {message_id}")
        from src.ingestion.mail_cache import materialize_eml
        return materialize_eml(
            self._cache_root, "outlook", self.folder, message_id, raw,
        )

    def fetch_message(self, message_id: str) -> dict | None:
        """Fetch a full message resource (used for chat routing)."""
        if self._graph is None:
            return None
        return self._graph.get(
            f"/me/messages/{message_id}",
            params={"$select": "id,subject,from,toRecipients,body,conversationId,receivedDateTime,importance,hasAttachments"},
        )

    def get_sync_state(self) -> dict:
        """Return current sync state for monitoring."""
        return {
            "plugin": self.name,
            "folder": self.folder,
            "max_results": self.max_results,
        }
