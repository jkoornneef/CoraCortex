"""
IMAPClient IDLE service for real-time email notifications.

This module provides push-based email monitoring using IMAPClient's IDLE mode.
No polling or scheduler -- the server pushes notifications when new messages arrive.

On startup, fetches all unseen messages (catch-up) before entering IDLE.

Routing:
- Sender in whitelist AND subject contains trigger_pattern -> chat (adapter)
- Everything else -> ingestion (cache for EmailPlugin)
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Callable

from src.channels.email_transport import IMAPClientManager
from src.config import EmailConfig
from src.ingestion.email_utils import ParsedEmail

logger = logging.getLogger(__name__)


class EmailIdleService:
    """Push-based email monitoring using IMAPClient IDLE mode.

    Runs in a background thread, maintains persistent IMAP connection,
    and routes new messages to either ingestion or communication paths.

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
        """
        self.config = config
        self._on_message = on_message
        self._on_chat = on_chat
        self._cache_path = Path(cache_path or config.cache_path)
        self._trigger_override = trigger_override
        self._manager: IMAPClientManager | None = None
        self._running = False
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> None:
        """Start the IDLE service.
        
        On startup, performs a catch-up fetch of all unseen messages
        before entering IDLE mode for real-time push notifications.
        """
        with self._lock:
            if self._running:
                logger.warning("EmailIdleService already running")
                return

            self._manager = IMAPClientManager(self.config)
            self._running = True

            try:
                self._manager.connect()
                
                # Catch-up: fetch and process all unseen messages before IDLE
                catchup_count = self._catchup_unseen()
                if catchup_count > 0:
                    logger.info("Startup catch-up: processed %d unseen messages", catchup_count)
                else:
                    logger.info("Startup catch-up: no unseen messages")
                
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

    def _on_new_message(self, uid: int) -> None:
        """Callback when IDLE detects a new message.

        Routes to ingestion or chat based on whitelist + trigger pattern.
        """
        if not self._running or not self._manager:
            return

        try:
            messages = self._manager.fetch_unseen()
            for msg in messages:
                if msg["uid"] == uid:
                    parsed = msg["parsed"]
                    raw = msg["raw"]

                    # Route based on whitelist + trigger pattern
                    if self._is_chat_message(parsed):
                        self._route_chat(parsed, raw)
                    else:
                        self._route_ingestion(parsed, raw)

                    self._manager.mark_seen(uid)
                    break

        except Exception as e:
            logger.error("Error processing new message %d: %s", uid, e)

    def _catchup_unseen(self) -> int:
        """Fetch and process all unseen messages (startup catch-up).
        
        Returns the number of messages processed.
        """
        if not self._manager or not self._manager.is_connected:
            return 0

        messages = self._manager.fetch_unseen()
        count = 0

        for msg in messages:
            try:
                parsed = msg["parsed"]
                raw = msg["raw"]

                # Route each message
                if self._is_chat_message(parsed):
                    self._route_chat(parsed, raw)
                else:
                    self._route_ingestion(parsed, raw)

                self._manager.mark_seen(msg["uid"])
                count += 1
            except Exception as e:
                logger.error("Error during catch-up for message %d: %s", msg["uid"], e)

        return count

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

    def _route_chat(self, parsed: ParsedEmail, raw: bytes) -> None:
        """Route a message to the chat handler."""
        if self._on_chat:
            self._on_chat(parsed, raw)
        else:
            # Default: save to cache
            self._ingest_message(parsed, raw, suffix="_chat")

    def _route_ingestion(self, parsed: ParsedEmail, raw: bytes) -> None:
        """Route a message to the ingestion handler."""
        if self._on_message:
            self._on_message(parsed, raw)
        else:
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
            import time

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

    def fetch_and_process(self) -> int:
        """Manual fetch: process all unseen messages without IDLE.
        
        Returns the number of messages processed.
        """
        if not self._manager:
            self._manager = IMAPClientManager(self.config)

        if not self._manager.is_connected:
            self._manager.connect()

        messages = self._manager.fetch_unseen()
        count = 0

        for msg in messages:
            try:
                parsed = msg["parsed"]
                raw = msg["raw"]

                if self._is_chat_message(parsed):
                    self._route_chat(parsed, raw)
                else:
                    self._route_ingestion(parsed, raw)

                self._manager.mark_seen(msg["uid"])
                count += 1

            except Exception as e:
                logger.error("Error processing message %d: %s", msg["uid"], e)

        return count
