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

from src.google.gmail_history import HistoryExpiredError, walk_history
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
        - ``cache_path``: Shared email cache root (default: ./data/email_cache)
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

        # Shared email cache root — materialized .eml files land here and
        # are ingested by EmailPlugin (one path for all mail providers).
        self._cache_root = Path(config.get("cache_path", "./data/email_cache"))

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

    def _load_state(self) -> dict:
        """Read the state file (history cursor + backlog page token)."""
        if self._history_path.exists():
            try:
                data = json.loads(self._history_path.read_text())
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}
        return {}

    def _set_state_value(self, key: str, value: str) -> None:
        """Merge one key into the state file (other keys preserved)."""
        data = self._load_state()
        data[key] = value
        self._history_path.parent.mkdir(parents=True, exist_ok=True)
        self._history_path.write_text(json.dumps(data))

    def _clear_state_value(self, key: str) -> None:
        data = self._load_state()
        if key in data:
            del data[key]
            self._history_path.write_text(json.dumps(data))

    def _load_history_id(self) -> str | None:
        value = self._load_state().get("history_id")
        return str(value) if value else None

    def _save_history_id(self, history_id: str) -> None:
        self._set_state_value("history_id", history_id)

    def _clear_history_id(self) -> None:
        """Forget the cursor so the next discovery does a full sync."""
        self._history_id = None
        self._save_history_id("")

    # -- DocumentPlugin interface -------------------------------------------

    def discover_documents(self) -> Generator[Path, None, None]:
        """Discover Gmail messages as virtual paths.

        Since Gmail messages aren't files on disk, we use a virtual path
        scheme: ``gmail://<message_id>``.  The ingestion pipeline's
        GenericDocumentProcessor handles these via the ``load_document``
        override.

        Incremental sync tiers (mirrors the IMAP catch-up ladder):

        1. Stored ``historyId`` → ``users.history.list`` — only what
           changed since the last cycle (and across restarts).
        2. No/expired historyId → seeded full sync: capture the mailbox
           cursor via ``getProfile`` *first*, then list as before, then
           persist the pre-listing cursor so anything arriving during the
           list is caught next cycle via tier 1.
        3. Backlog pages — messages.list ``pageToken`` continuation so
           older mail *below* the seed cursor drains one page per cycle
           (history only reports changes after the cursor, so without
           this the pre-seed backlog would never be ingested).
        """
        if self._gmail is None:
            return

        try:
            # Backlog first: keeps each cycle within max_results — on the
            # bootstrap cycle there is no token yet, so only the seeded
            # page runs; later cycles drain one backlog page each.
            backlog_ids = self._discover_backlog()
            fresh_ids = self._discover_incremental()
            if fresh_ids is None:
                fresh_ids = self._discover_full()

            seen: set[str] = set()
            for message_id in [*backlog_ids, *fresh_ids]:
                if message_id not in seen:
                    seen.add(message_id)
                    yield Path(f"gmail://{message_id}")

        except Exception as exc:
            logger.error("Gmail message discovery failed: %s", exc)

    def _discover_backlog(self) -> list[str]:
        """Tier 3 — drain older mail below the seed cursor (one page/cycle).

        The seeded historyId only reports changes *after* it, so messages
        older than the first sync would never be seen.  A persisted
        messages.list pageToken continues where tier 2 left off until the
        backlog is exhausted; on errors the token is kept and retried next
        cycle.
        """
        token = self._load_state().get("backlog_page_token")
        if not token:
            return []

        list_kwargs: dict = {
            "userId": "me",
            "labelIds": self.labels,
            "maxResults": self.max_results,
            "pageToken": str(token),
        }
        if self.query:
            list_kwargs["q"] = self.query

        resp = self._gmail.users().messages().list(**list_kwargs).execute()

        message_ids: list[str] = []
        next_token = None
        if isinstance(resp, dict):
            for msg_ref in resp.get("messages", []) or []:
                if isinstance(msg_ref, dict) and msg_ref.get("id"):
                    message_ids.append(str(msg_ref["id"]))
            next_token = resp.get("nextPageToken")

        if next_token:
            self._set_state_value("backlog_page_token", str(next_token))
        else:
            self._clear_state_value("backlog_page_token")
            logger.info("Gmail backlog drained — only new-mail sync from here on")
        return message_ids

    def _discover_incremental(self) -> list[str] | None:
        """Tier 1 — history walk. Returns ``None`` when a full sync is needed."""
        if not self._history_id:
            return None

        try:
            result = walk_history(
                self._gmail,
                start_history_id=self._history_id,
                labels=self.labels,
                max_messages=self.max_results,
            )
        except HistoryExpiredError:
            logger.info("Gmail historyId expired — falling back to full sync")
            self._clear_history_id()
            return None

        if result.new_history_id and (
            result.complete or result.new_history_id != self._history_id
        ):
            self._history_id = result.new_history_id
            self._save_history_id(result.new_history_id)
        return [message["id"] for message in result.messages]

    def _discover_full(self) -> list[str]:
        """Tier 2 — profile-seeded full list (first run / expired history)."""
        seed_history_id: str | None = None
        try:
            profile = self._gmail.users().getProfile(userId="me").execute()
            if isinstance(profile, dict):
                candidate = profile.get("historyId")
                if isinstance(candidate, (str, int)) and str(candidate):
                    seed_history_id = str(candidate)
        except Exception as exc:  # profile is best-effort; sync still works
            logger.debug("Gmail getProfile unavailable: %s", exc)

        list_kwargs: dict = {
            "userId": "me",
            "labelIds": self.labels,
            "maxResults": self.max_results,
        }
        if self.query:
            list_kwargs["q"] = self.query

        list_resp = self._gmail.users().messages().list(**list_kwargs).execute()

        message_ids: list[str] = []
        next_token = None
        if isinstance(list_resp, dict):
            for msg_ref in list_resp.get("messages", []) or []:
                if isinstance(msg_ref, dict) and msg_ref.get("id"):
                    message_ids.append(str(msg_ref["id"]))
            next_token = list_resp.get("nextPageToken")

        # Tier 2 only fetches the newest page — persist the continuation
        # token so older mail below the seed cursor drains next cycles.
        if next_token:
            self._set_state_value("backlog_page_token", str(next_token))
            logger.info(
                "Gmail first sync: %d newest message(s) found — older "
                "backlog queued (continues one page per cycle)",
                len(message_ids),
            )

        # Persist the cursor captured BEFORE the list: changes that land
        # while we list have historyIds above it and are caught next cycle.
        if seed_history_id:
            self._history_id = seed_history_id
            self._save_history_id(seed_history_id)

        return message_ids

    def load_document(self, file_path: Path) -> PluginDocument:
        """Materialize the raw message into the shared email cache, then
        parse it via :class:`EmailPlugin` — one parser for all providers.

        The returned ``file_path`` is the cache ``.eml`` (not the virtual
        ``gmail://`` path) so document identity/dedupe is unified with
        IMAP and Outlook mail.
        """
        message_id = file_path.name  # "gmail://<id>" → "<id>"
        eml_path = self.materialize(message_id)

        from src.plugins.email.plugin import EmailPlugin
        return EmailPlugin({
            "cache_path": str(self._cache_root),
            "source_type": self.source_type,
        }).load_document(eml_path)

    def materialize(self, message_id: str) -> Path:
        """Fetch the raw RFC822 (``format=raw``) and write it to the cache."""
        if self._gmail is None:
            raise RuntimeError("Gmail service not configured")

        msg = (
            self._gmail.users()
            .messages()
            .get(userId="me", id=message_id, format="raw")
            .execute()
        )
        raw_b64 = msg.get("raw") if isinstance(msg, dict) else None
        if not raw_b64:
            raise RuntimeError(f"Gmail raw fetch returned no data for {message_id}")
        raw = base64.urlsafe_b64decode(str(raw_b64).encode("ascii"))

        folder = (self.labels[0] if self.labels else "INBOX") or "INBOX"
        from src.ingestion.mail_cache import materialize_eml
        return materialize_eml(self._cache_root, "gmail", folder, message_id, raw)

    def get_sync_state(self) -> dict:
        """Return current sync state for monitoring."""
        state = self._load_state()
        return {
            "plugin": self.name,
            "history_id": self._history_id,
            "backlog_pending": bool(state.get("backlog_page_token")),
            "labels": self.labels,
            "max_results": self.max_results,
        }
