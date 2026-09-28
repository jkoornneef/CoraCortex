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
from datetime import datetime, timedelta, timezone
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

    #: Messages received this recently still count as live after a restart.
    ROUTE_WINDOW_MINUTES = 15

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

        # Discovery-time policy (injected by main.py from app.yaml):
        #  - maximum_age_days mirrors email.maximum_age_days so old mail is
        #    never downloaded into the cache just to be age-gated there.
        #  - _started_at separates live arrivals (chat-routable) from
        #    historic catch-up (ingest only) — same rule as IMAP, where only
        #    the IDLE callback routes to chat.
        self.maximum_age_days: int = int(config.get("maximum_age_days", 0) or 0)
        self._started_at = datetime.now(timezone.utc)
        # id → receivedDateTime seen during the last discovery pass
        self._received: dict[str, str] = {}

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
        2. While the *first* delta round is still walking the mailbox
           (``ms_mail:pending``, no ``ms_mail:link`` yet) Graph hands out
           pages in arbitrary order, so brand-new mail would only surface
           once the round completes — hours on a large inbox.  The newest
           window from the folder listing is folded in (first, newest
           first) so live arrivals show up immediately; the sweep hash-
           dedupes, which keeps re-yielding that window cheap.
        3. No state / delta unavailable → the regular throttled folder
           listing below (first run or fallback).

        Messages older than ``maximum_age_days`` are dropped here so they
        are never downloaded into the email cache in the first place.
        """
        if self._graph is None:
            return

        try:
            delta_ids = self._discover_delta()
            if delta_ids is None:
                message_ids = self._discover_list()
            elif self._state is not None and not self._state.get("ms_mail:link"):
                newest = self._discover_list()
                seen = set(newest)
                message_ids = newest + [i for i in delta_ids if i not in seen]
            else:
                message_ids = delta_ids

            for message_id in message_ids:
                if self._is_too_old(message_id):
                    logger.debug(
                        "Outlook: skipping %s — older than email.maximum_age_days=%d",
                        message_id,
                        self.maximum_age_days,
                    )
                    continue
                yield Path(f"outlook://{message_id}")

        except Exception as exc:
            logger.error("Outlook message discovery failed: %s", exc)

    def _is_too_old(self, message_id: str) -> bool:
        """True when the message predates ``email.maximum_age_days``.

        Unknown dates fail open — the processor's own age gate decides.
        """
        if self.maximum_age_days <= 0:
            return False
        when = self._parse_received(message_id)
        if when is None:
            return False
        from src.ingestion.email_utils import is_email_too_old

        return is_email_too_old(when, self.maximum_age_days)

    def is_live_arrival(self, message_id: str) -> bool:
        """True when the message counts as live mail (chat-routable).

        Historic catch-up must ingest but never route to the assistant
        (matching IMAP, which routes only from the IDLE callback).  Two
        windows are merged so a restart in between doesn't swallow mail:

        * received while this process has been running, or
        * received within the last ``ROUTE_WINDOW_MINUTES`` (it may have
          landed during the restart gap).
        """
        when = self._parse_received(message_id)
        if when is None:
            return False
        now = datetime.now(timezone.utc)
        threshold = min(
            self._started_at,
            now - timedelta(minutes=self.ROUTE_WINDOW_MINUTES),
        )
        return when >= threshold

    def _parse_received(self, message_id: str) -> datetime | None:
        iso = self._received.get(message_id)
        if not iso:
            return None
        try:
            parsed = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed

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
                # Graph rejects `$select=isDeleted` on messages with 400
                # RequestBroker--ParseUri (verified live 2026-09-28) —
                # deletions arrive as @removed entries, which
                # GraphDeltaPuller already separates into `removed`.
                # `receivedDateTime` is a real message property: it feeds
                # the age filter and the live-arrival (chat) decision.
                "$select": "id,receivedDateTime",
                "$orderby": "receivedDateTime desc",
            },
            page_size=self.max_results,
            max_pages=1,
        )
        batch = puller.fetch()
        if batch is None:
            return None
        ids: list[str] = []
        for item in batch.items:
            item_id = item.get("id")
            if not item_id or item.get("isDeleted"):
                continue
            ids.append(str(item_id))
            received = item.get("receivedDateTime")
            if received:
                self._received[str(item_id)] = str(received)
        return ids

    def _discover_list(self) -> list[str]:
        """Tier 2 — regular folder listing (first run / fallback)."""
        params: dict = {
            "$top": self.max_results,
            "$orderby": "receivedDateTime desc",
            "$select": "id,receivedDateTime",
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
            if not isinstance(msg, dict) or not msg.get("id"):
                continue
            message_id = str(msg["id"])
            ids.append(message_id)
            received = msg.get("receivedDateTime")
            if received:
                self._received[message_id] = str(received)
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
            params={"$select": "id,subject,from,toRecipients,ccRecipients,body,conversationId,receivedDateTime,importance,hasAttachments"},
        )

    def mark_read(self, message_id: str) -> bool:
        """Mark a message read (Graph ``isRead``) — Outlook's ``\\Seen``.

        Called for mail addressed to the assistant, mirroring
        ``EmailIdleService._is_addressed_to_assistant`` on the IMAP side:
        the assistant's own mail gets marked read, everything else stays
        unread for the human.
        """
        if self._graph is None or not message_id:
            return False
        try:
            result = self._graph.patch(
                f"/me/messages/{message_id}", json={"isRead": True}
            )
            return result is not None
        except Exception as exc:
            logger.warning(
                "Failed to mark Outlook message %s as read: %s",
                message_id,
                exc,
            )
            return False

    def get_sync_state(self) -> dict:
        """Return current sync state for monitoring."""
        return {
            "plugin": self.name,
            "folder": self.folder,
            "max_results": self.max_results,
        }
