"""
IMAPClient IDLE service for real-time email notifications.

This module provides push-based email monitoring using IMAPClient's IDLE mode.
No polling or scheduler -- the server pushes notifications when new messages arrive.

On startup, performs a date-based catch-up of messages since the last known
message, then enters IDLE for real-time push notifications.

State tracking:
- Persists last-read UID and date to data/email_state.json
- On startup, fetches messages newer than last-read date (with throttle)
- Only marks messages as read if addressed to the assistant name

Routing:
- Sender in whitelist AND subject contains trigger_pattern -> chat (adapter)
- Everything else -> ingestion (cache for EmailPlugin)
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable

from src.channels.email_transport import IMAPClientManager
from src.config import EmailConfig
from src.ingestion.email_utils import ParsedEmail, is_email_too_old

logger = logging.getLogger(__name__)

# Default throttle: max messages per catch-up cycle
_DEFAULT_MAX_FETCH = 25


class EmailIdleService:
    """Push-based email monitoring using IMAPClient IDLE mode.

    Runs in a background thread, maintains persistent IMAP connection,
    and routes new messages to either ingestion or communication paths.

    State is persisted to a JSON file so that on restart, only messages
    newer than the last-read message are fetched (not all unseen).

    Usage::

        service = EmailIdleService(config, on_message=handle_func)
        service.start()
        # ... service runs in background ...
        service.stop()
    """

    def __init__(
        self,
        config: EmailConfig,
        on_message: Callable[[ParsedEmail, bytes], None] | None = None,
        on_chat: Callable[[ParsedEmail, bytes], None] | None = None,
        cache_path: str | Path | None = None,
        trigger_override: str | None = None,
        state_path: str | Path | None = None,
        chat_only: bool = False,
        max_age_days: int = 0,
    ):
        """Initialize IDLE service.

        Parameters
        ----------
        config:
            EmailConfig with IMAP settings.
        on_message:
            Callback for ingestion messages: (parsed_email, raw_eml_bytes) -> None.
            If None, default processing (save to cache) is used.
        on_chat:
            Callback for chat messages: (parsed_email, raw_eml_bytes) -> None.
            If None, default processing (save to cache) is used.
        cache_path:
            Path to save .eml files for ingestion. Defaults to config.cache_path.
        trigger_override:
            Subject trigger pattern override (e.g. assistant_name).
            Takes precedence over config.trigger_pattern.
        state_path:
            Path to persist last-read state JSON. Defaults to data/email_state.json.
        chat_only:
            If True, this service handles chat messages only (no ingestion).
            On first run, fetches only UNSEEN messages instead of all messages.
            Default False (ingest or combined mode — fetch all on first run).
        max_age_days:
            Email age gate (app.yaml: email.maximum_age_days). Messages whose
            Date header is older than this are dropped before caching/ingest.
            0 disables the gate.
        """
        self.config = config
        self._on_message = on_message
        self._on_chat = on_chat
        self._cache_path = Path(cache_path or config.cache_path)
        self._trigger_override = trigger_override
        self._chat_only = chat_only
        self._manager: IMAPClientManager | None = None
        self._running = False
        self._lock = threading.Lock()

        # State tracking — per-mailbox last-read info
        self._state_path = Path(state_path or self._resolve_default_state_path())
        self._state: dict = self._load_state()

        # Assistant name for mark-as-read filter (from config)
        self._assistant_name = config.assistant_name or ""

        # Throttle limit
        self._max_fetch = config.max_fetch_per_cycle or _DEFAULT_MAX_FETCH

        # Email age gate (app.yaml: email.maximum_age_days) — 0 = ingest all
        self._max_age_days = int(max_age_days or 0)

    @property
    def is_running(self) -> bool:
        return self._running

    # ── State persistence ────────────────────────────────────────────────────

    def _resolve_default_state_path(self) -> str:
        """Derive default state file path from cache path.

        Named accounts (smtp_imap.email.accounts.<name>) get a per-account
        state file so multiple IDLE services never clobber each other's
        last-read tracking.
        """
        cache = Path(self.config.cache_path)
        if self.config.name:
            return str(cache.parent / f"email_state_{self.config.name}.json")
        return str(cache.parent / "email_state.json")

    def _load_state(self) -> dict:
        """Load last-read state from JSON file."""
        try:
            if self._state_path.exists():
                data = json.loads(self._state_path.read_text(encoding="utf-8"))
                logger.debug("Loaded email state from %s", self._state_path)
                return data
        except Exception as e:
            logger.warning("Failed to load email state: %s", e)
        return {}

    def _save_state(self) -> None:
        """Persist last-read state to JSON file."""
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            self._state_path.write_text(
                json.dumps(self._state, indent=2, default=str),
                encoding="utf-8",
            )
            logger.debug("Saved email state to %s", self._state_path)
        except Exception as e:
            logger.warning("Failed to save email state: %s", e)

    def _get_mailbox_state(self) -> dict:
        """Get state for the current mailbox."""
        mailbox = self.config.mailbox or "INBOX"
        if mailbox not in self._state:
            self._state[mailbox] = {
                "last_uid": 0,
                "last_date": "",
                "last_message_id": "",
            }
        return self._state[mailbox]

    def _update_mailbox_state(self, uid: int, date_str: str, message_id: str) -> None:
        """Update state for the current mailbox after processing a message."""
        mailbox = self.config.mailbox or "INBOX"
        state = self._get_mailbox_state()
        if uid > state.get("last_uid", 0):
            state["last_uid"] = uid
        if date_str:
            state["last_date"] = date_str
        if message_id:
            state["last_message_id"] = message_id
        self._save_state()

    def _parse_email_date(self, date_str: str) -> datetime | None:
        """Parse an email Date header into a timezone-aware datetime."""
        if not date_str:
            return None
        try:
            return parsedate_to_datetime(date_str)
        except Exception:
            pass
        # Fallback: try common formats
        for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d %H:%M:%S", "%a, %d %b %Y %H:%M:%S %z"):
            try:
                return datetime.strptime(date_str, fmt)
            except ValueError:
                continue
        return None

    def _to_imap_date(self, dt: datetime) -> str:
        """Convert a datetime to IMAP date format: dd-Mon-yyyy."""
        # IMAP dates must be in dd-Mon-yyyy (e.g. "01-Sep-2026")
        return dt.strftime("%d-%b-%Y")

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the IDLE service.

        On startup, performs a date-based catch-up of messages since the
        last known message, then enters IDLE mode for real-time push.
        """
        with self._lock:
            if self._running:
                logger.warning("EmailIdleService already running")
                return

            self._manager = IMAPClientManager(self.config)
            self._running = True

            try:
                self._manager.connect()

                # Catch-up: fetch messages since last known state
                catchup_count = self._catchup_since_last_read()
                if catchup_count > 0:
                    logger.info("Startup catch-up: processed %d messages", catchup_count)
                else:
                    logger.info("Startup catch-up: no new messages")

                # Now enter IDLE for real-time push notifications
                self._manager.start_idle(self._on_new_message)
                logger.info("EmailIdleService started (IDLE mode)")
            except Exception as e:
                self._running = False
                logger.error("Failed to start EmailIdleService: %s", e)
                raise

    def stop(self) -> None:
        """Stop the IDLE service gracefully."""
        with self._lock:
            self._running = False
            if self._manager:
                self._manager.stop_idle()
                self._manager.disconnect()
                self._manager = None
            logger.info("EmailIdleService stopped")

    # ── Message handling ─────────────────────────────────────────────────────

    def _on_new_message(self, uid: int) -> None:
        """Callback when IDLE detects a new message.

        Routes to ingestion or chat based on whitelist + trigger pattern.
        Only marks as read if the message is addressed to the assistant.
        """
        logger.info("_on_new_message called for UID %d", uid)

        if not self._running:
            logger.warning("_on_new_message: service not running, ignoring UID %d", uid)
            return
        if not self._manager:
            logger.warning("_on_new_message: no manager, ignoring UID %d", uid)
            return

        try:
            logger.info("_on_new_message Step 1: fetching unseen messages...")
            messages = self._manager.fetch_unseen()
            logger.info("_on_new_message Step 1: got %d unseen messages", len(messages))

            found = False
            for msg in messages:
                if msg["uid"] == uid:
                    found = True
                    parsed = msg["parsed"]
                    raw = msg["raw"]

                    logger.info("_on_new_message Step 2: processing UID %d — Subject: %s, From: %s",
                                uid, parsed.subject, parsed.sender)

                    # Route based on whitelist + trigger pattern
                    is_chat = self._is_chat_message(parsed)
                    logger.info("_on_new_message Step 3: is_chat_message=%s", is_chat)

                    if is_chat:
                        logger.info("_on_new_message Step 3a: routing to CHAT")
                        self._route_chat(parsed, raw)
                    else:
                        logger.info("_on_new_message Step 3a: routing to INGESTION")
                        self._route_ingestion(parsed, raw)

                    # Only mark as read if addressed to the assistant
                    is_addressed = self._is_addressed_to_assistant(parsed)
                    logger.info("_on_new_message Step 4: is_addressed_to_assistant=%s (assistant_name=%r)",
                                is_addressed, self._assistant_name)

                    if is_addressed:
                        result = self._manager.mark_seen(uid)
                        logger.info("_on_new_message Step 4a: mark_seen returned %s for UID %d", result, uid)
                    else:
                        logger.info("_on_new_message Step 4a: NOT marking UID %d as seen (not addressed to %s)",
                                    uid, self._assistant_name or "(no name)")

                    # Update state with the latest message info
                    self._update_mailbox_state(uid, parsed.date, parsed.message_id)
                    logger.info("_on_new_message Step 5: state updated for UID %d", uid)
                    break

            if not found:
                logger.warning("_on_new_message: UID %d not found in %d unseen messages (may have already been processed)",
                               uid, len(messages))

        except Exception as e:
            logger.error("_on_new_message: FAILED for UID %d: %s", uid, e, exc_info=True)

    def _catchup_since_last_read(self) -> int:
        """Fetch and process messages since the last known message.

        Strategy (in priority order):
        1. If we have a last_date, use IMAP SINCE search (throttled)
        2. If we have a last_uid, fetch UIDs greater than that (throttled)
        3. If no state exists (first run), fetch unseen messages (throttled)

        Returns the number of messages processed.
        """
        if not self._manager or not self._manager.is_connected:
            return 0

        state = self._get_mailbox_state()
        last_date = state.get("last_date", "")
        last_uid = state.get("last_uid", 0)

        messages: list[dict] = []

        if last_date:
            # Strategy 1: date-based fetch
            dt = self._parse_email_date(last_date)
            if dt:
                # IMAP SINCE is inclusive, so we need SINCE the day after
                # to avoid re-fetching the last known message
                dt_next = dt.replace(hour=0, minute=0, second=0)
                # If the date is today, just use it (IMAP SINCE is inclusive)
                imap_date = self._to_imap_date(dt)
                logger.info(
                    "Catch-up: fetching messages since %s (last_uid=%d)",
                    imap_date, last_uid,
                )
                messages = self._manager.fetch_since_date(
                    since_date=imap_date, limit=self._max_fetch,
                )
                # Filter out the last known message (IMAP SINCE is inclusive)
                if last_uid:
                    messages = [m for m in messages if m["uid"] > last_uid]

        elif last_uid > 0:
            # Strategy 2: UID-range fetch
            logger.info("Catch-up: fetching messages with UID > %d", last_uid)
            messages = self._manager.fetch_by_uid_range(
                min_uid=last_uid, limit=self._max_fetch,
            )

        else:
            # Strategy 3: first run
            if self._chat_only:
                # Chat-only: only fetch UNSEEN messages (old read messages
                # are not relevant chat commands).
                logger.info("Catch-up: first run (chat-only), fetching unseen (limit=%d)", self._max_fetch)
                messages = self._manager.fetch_unseen()
                if len(messages) > self._max_fetch:
                    messages = messages[-self._max_fetch:]
            else:
                # Ingest or combined: fetch ALL messages (throttled)
                # to build a complete RAG corpus on first run.
                logger.info("Catch-up: first run (ingest), fetching all messages (limit=%d)", self._max_fetch)
                messages = self._manager.fetch_by_uid_range(
                    min_uid=None, limit=self._max_fetch,
                )

        if not messages:
            return 0

        logger.info("Catch-up: processing %d messages (max=%d)", len(messages), self._max_fetch)
        count = 0

        for msg in messages:
            try:
                parsed = msg["parsed"]
                raw = msg["raw"]
                uid = msg["uid"]

                logger.info("Catch-up: processing UID %d — Subject=%r, From=%s, Date=%s",
                            uid, parsed.subject, parsed.sender, parsed.date)

                # Route each message
                is_chat = self._is_chat_message(parsed)
                logger.info("Catch-up: UID %d is_chat_message=%s", uid, is_chat)
                if is_chat:
                    self._route_chat(parsed, raw)
                else:
                    self._route_ingestion(parsed, raw)

                # Only mark as read if addressed to the assistant
                is_addressed = self._is_addressed_to_assistant(parsed)
                logger.info("Catch-up: UID %d is_addressed_to_assistant=%s", uid, is_addressed)
                if is_addressed:
                    result = self._manager.mark_seen(uid)
                    logger.info("Catch-up: UID %d mark_seen result=%s", uid, result)
                else:
                    logger.info("Catch-up: UID %d NOT marked as seen (not addressed to %s)",
                                uid, self._assistant_name or "(no assistant name)")

                # Update state
                self._update_mailbox_state(uid, parsed.date, parsed.message_id)
                count += 1
            except Exception as e:
                logger.error("Error during catch-up for message %d: %s", msg.get("uid", "?"), e)

        return count

    # ── Routing ──────────────────────────────────────────────────────────────

    def _is_chat_message(self, parsed: ParsedEmail) -> bool:
        """Determine if a message is a chat command.

        Chat criteria (ALL must match):
        1. Sender is in whitelist (if whitelist is empty, skip sender check)
        2. Subject contains trigger pattern (case-insensitive)

        The trigger pattern is resolved in priority order:
        1. trigger_override (e.g. assistant_name)
        2. config.trigger_pattern
        """
        # Check whitelist (empty whitelist = no chat filtering, all go to ingestion)
        if self.config.whitelist:
            sender_lower = parsed.sender.lower()
            if not any(w.lower() in sender_lower for w in self.config.whitelist):
                return False

        # Check trigger pattern (override takes precedence)
        trigger = self._trigger_override or self.config.trigger_pattern
        if trigger:
            if trigger.lower() not in parsed.subject.lower():
                return False

        # If whitelist or trigger is configured, route to chat
        return bool(self.config.whitelist or trigger)

    def _is_addressed_to_assistant(self, parsed: ParsedEmail) -> bool:
        """Check if the email is addressed to the assistant.

        Returns True if:
        - assistant_name is not configured (legacy behavior: always mark read)
        - assistant_name appears in the Subject (e.g. "Cora: ...")
        - assistant_name appears in the To/Cc headers (e.g. cora@domain.com)
        """
        if not self._assistant_name:
            return True  # No assistant name configured — legacy behavior

        name_lower = self._assistant_name.lower()

        # Check subject
        if name_lower in parsed.subject.lower():
            return True

        # Check To recipients
        for recipient in parsed.recipients_to:
            if name_lower in recipient.lower():
                return True

        # Check Cc recipients
        for recipient in parsed.recipients_cc:
            if name_lower in recipient.lower():
                return True

        return False

    def _route_chat(self, parsed: ParsedEmail, raw: bytes) -> None:
        """Route a message to the chat handler."""
        logger.info("_route_chat: routing Subject=%r from %s to chat handler",
                    parsed.subject, parsed.sender)
        if self._on_chat:
            self._on_chat(parsed, raw)
        else:
            # Default: save to cache
            logger.info("_route_chat: no on_chat callback, saving to cache")
            self._ingest_message(parsed, raw, suffix="_chat")

    def _route_ingestion(self, parsed: ParsedEmail, raw: bytes) -> None:
        """Route a message to the ingestion handler.

        Skipped entirely when the account has ``ingestion_enabled: false``
        (channel-only accounts: non-chat mail is dropped, not cached).
        """
        if not self.config.ingestion_enabled:
            logger.info(
                "_route_ingestion: ingestion disabled for account %r — dropping Subject=%r",
                self.config.name or "(unnamed)", parsed.subject,
            )
            return
        if is_email_too_old(parsed.date, self._max_age_days):
            logger.info(
                "_route_ingestion: dropping Subject=%r — Date %r older than "
                "email.maximum_age_days=%d",
                parsed.subject, parsed.date, self._max_age_days,
            )
            return
        logger.info("_route_ingestion: routing Subject=%r from %s to ingestion handler",
                    parsed.subject, parsed.sender)
        if self._on_message:
            self._on_message(parsed, raw)
        else:
            logger.info("_route_ingestion: no on_message callback, saving to cache")
            self._ingest_message(parsed, raw)

    def _ingest_message(self, parsed: ParsedEmail, raw: bytes, suffix: str = "") -> None:
        """Save email to cache directory for ingestion by EmailPlugin."""
        # Ensure cache directory exists
        self._cache_path.mkdir(parents=True, exist_ok=True)

        # Generate filename from Message-ID or timestamp
        if parsed.message_id:
            # Clean Message-ID for filename
            filename = (
                parsed.message_id.strip("<>")
                .replace("@", "_at_")
                .replace("/", "_")
            )
        else:
            filename = f"email_{int(time.time())}"

        # Add suffix and ensure .eml extension
        if suffix:
            filename += suffix
        if not filename.endswith(".eml"):
            filename += ".eml"

        # Save to cache
        eml_path = self._cache_path / filename
        eml_path.write_bytes(raw)

        logger.info("Cached email: %s (from %s)", eml_path.name, parsed.sender)

    # ── Manual fetch ─────────────────────────────────────────────────────────

    def fetch_and_process(self) -> int:
        """Manual fetch: process new messages without IDLE.

        Uses the same state-aware logic as startup catch-up.
        Returns the number of messages processed.
        """
        if not self._manager:
            self._manager = IMAPClientManager(self.config)

        if not self._manager.is_connected:
            self._manager.connect()

        return self._catchup_since_last_read()
