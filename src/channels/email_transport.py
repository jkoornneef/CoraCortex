"""
Email transport layer: IMAPClient for receiving, smtplib for sending.

This module provides the low-level transport for email operations:
- IMAPClient for persistent connection with IDLE mode (push-based)
- smtplib for outbound email sending

Key design decisions:
- IMAPClient IDLE mode: No polling, server pushes notifications
- Persistent connection: Reconnects automatically on drops
- smtplib: stdlib, no new dependency for outbound
"""

from __future__ import annotations

import logging
import smtplib
import ssl
import threading
from email.message import EmailMessage
from typing import Callable

from imapclient import IMAPClient

from src.config import EmailConfig
from src.ingestion.email_utils import parse_email

logger = logging.getLogger(__name__)


class IMAPClientManager:
    """Persistent IMAP connection with IDLE support.

    Maintains a single connection to the IMAP server and supports
    IDLE mode for push-based email notifications (no polling).

    Usage::

        manager = IMAPClientManager(config)
        manager.connect()
        manager.start_idle(callback)
        # ... callback fires on new messages ...
        manager.stop_idle()
        manager.disconnect()
    """

    def __init__(self, config: EmailConfig):
        """Initialize IMAP client manager.

        Parameters
        ----------
        config:
            EmailConfig with IMAP settings (host, port, username, password, etc.)
        """
        self.config = config
        self._client: IMAPClient | None = None
        self._idle_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._connected = False
        self._idle_lock = threading.Lock()

    @property
    def is_connected(self) -> bool:
        """Check if IMAP connection is active."""
        return self._connected and self._client is not None

    def connect(self) -> None:
        """Establish IMAP connection to the server.

        Raises
        ------
        ConnectionError
            If connection fails after retries.
        """
        if self._connected:
            return

        host = self.config.imap_host
        port = self.config.imap_port
        username = self.config.imap_username
        password = self.config.imap_password

        if not host:
            raise ConnectionError("IMAP host not configured")

        if not username:
            raise ConnectionError("IMAP username not configured")

        try:
            if self.config.imap_use_ssl:
                context = ssl.create_default_context()
                self._client = IMAPClient(
                    host, port=port, ssl=True, ssl_context=context
                )
            else:
                self._client = IMAPClient(host, port=port, ssl=False)

            self._client.login(username, password)
            self._connected = True
            logger.info("Connected to IMAP server: %s:%d", host, port)

            if self.config.mailbox:
                self._client.select_folder(self.config.mailbox, readonly=True)
                logger.info("Selected mailbox: %s", self.config.mailbox)

        except Exception as e:
            self._connected = False
            self._client = None
            raise ConnectionError(f"Failed to connect to IMAP server: {e}")

    def disconnect(self) -> None:
        """Disconnect from IMAP server."""
        self.stop_idle()

        if self._client:
            try:
                self._client.logout()
            except Exception:
                pass

        self._client = None
        self._connected = False
        logger.info("Disconnected from IMAP server")

    def fetch_unseen(self) -> list[dict]:
        """Fetch unseen messages from the selected mailbox.

        Returns
        -------
        list[dict]
            List of dicts with keys: uid, message_id, parsed (ParsedEmail), raw
        """
        if not self.is_connected:
            self.connect()
        logger.info("Starting fetch for unseen messages")

        try:
            unseen_uids = self._client.search(["UNSEEN"])

            if not unseen_uids:
                logger.info("No unseen messages found")
                return []

            logger.info("Found %d unseen messages", len(unseen_uids))
            messages = self._fetch_parsed_messages(unseen_uids)
            logger.info("Finished fetching unseen messages, total processed: %d", len(messages))
            return messages

        except Exception as e:
            logger.error("Failed to search for unseen messages: %s", e)
            self._connected = False
            raise

        except Exception as e:
            logger.error("Failed to search for unseen messages: %s", e)
            self._connected = False
            raise

    def fetch_since_date(self, since_date: str, limit: int = 25) -> list[dict]:
        """Fetch messages received since a given date.

        Parameters
        ----------
        since_date:
            IMAP date string, e.g. "01-Sep-2026" (day-month-year).
            Uses IMAP SINCE search (inclusive of the date).
        limit:
            Maximum number of messages to return (throttle).

        Returns
        -------
        list[dict]
            List of dicts with keys: uid, message_id, parsed (ParsedEmail), raw
        """
        if not self.is_connected:
            self.connect()

        logger.info("Fetching messages since %s (limit=%d)", since_date, limit)

        try:
            uids = self._client.search(["SINCE", since_date])
            if not uids:
                logger.info("No messages found since %s", since_date)
                return []

            # Apply throttle limit
            if len(uids) > limit:
                logger.info(
                    "Throttling: %d messages found, limiting to %d",
                    len(uids), limit,
                )
                # Take the most recent (highest UIDs)
                uids = sorted(uids)[-limit:]

            logger.info("Found %d messages since %s", len(uids), since_date)
            return self._fetch_parsed_messages(uids)

        except Exception as e:
            logger.error("Failed to search for messages since %s: %s", since_date, e)
            raise

    def fetch_by_uid_range(self, min_uid: int | None = None, limit: int = 25) -> list[dict]:
        """Fetch messages with UIDs greater than min_uid.

        Parameters
        ----------
        min_uid:
            Only fetch messages with UID > min_uid. None = fetch all.
        limit:
            Maximum number of messages to return (throttle).

        Returns
        -------
        list[dict]
            List of dicts with keys: uid, message_id, parsed (ParsedEmail), raw
        """
        if not self.is_connected:
            self.connect()

        try:
            if min_uid is not None:
                # IMAP UID search: fetch all, then filter client-side
                all_uids = self._client.search()
                uids = [u for u in all_uids if u > min_uid]
            else:
                uids = self._client.search()

            if not uids:
                logger.info("No messages found (min_uid=%s)", min_uid)
                return []

            # Apply throttle limit
            if len(uids) > limit:
                logger.info(
                    "Throttling: %d messages found, limiting to %d",
                    len(uids), limit,
                )
                uids = sorted(uids)[-limit:]

            logger.info("Found %d new messages (min_uid=%s)", len(uids), min_uid)
            return self._fetch_parsed_messages(uids)

        except Exception as e:
            logger.error("Failed to search for messages (min_uid=%s): %s", min_uid, e)
            raise

    def _fetch_parsed_messages(self, uids: list[int]) -> list[dict]:
        """Fetch and parse a list of message UIDs.

        Parameters
        ----------
        uids:
            List of IMAP UIDs to fetch.

        Returns
        -------
        list[dict]
            List of dicts with keys: uid, message_id, parsed (ParsedEmail), raw
        """
        logger.info("_fetch_parsed_messages: fetching %d UIDs: %s", len(uids), uids)
        messages = []
        for uid in uids:
            try:
                logger.info("_fetch_parsed_messages: fetching UID %d...", uid)
                raw_data = self._client.fetch([uid], [b"RFC822"])
                logger.info("_fetch_parsed_messages: raw_data keys for UID %d: %s",
                            uid, list(raw_data.get(uid, {}).keys()) if uid in raw_data else "UID NOT in response")

                if uid in raw_data and b"RFC822" in raw_data[uid]:
                    raw_email = raw_data[uid][b"RFC822"]
                    logger.info("_fetch_parsed_messages: UID %d RFC822 size=%d bytes", uid, len(raw_email))
                    parsed = parse_email(raw_email)
                    logger.info("_fetch_parsed_messages: UID %d parsed OK — Subject=%r, From=%r, Date=%r",
                                uid, parsed.subject, parsed.sender, parsed.date)
                    messages.append(
                        {
                            "uid": uid,
                            "message_id": parsed.message_id,
                            "parsed": parsed,
                            "raw": raw_email,
                        }
                    )
                else:
                    logger.warning("_fetch_parsed_messages: UID %d — RFC822 part missing from response", uid)
            except Exception as e:
                logger.warning("_fetch_parsed_messages: UID %d fetch FAILED: %s", uid, e, exc_info=True)

        logger.info("_fetch_parsed_messages: returning %d parsed messages", len(messages))
        return messages

    def mark_seen(self, uid: int) -> bool:
        """Mark a message as seen (adds SEEN flag).

        Temporarily re-selects the folder in read-write mode, sets the
        flag, then switches back to read-only for safety.

        Returns
        -------
        bool
            True on success, False on failure.
        """
        if not self.is_connected:
            logger.warning("mark_seen: not connected, cannot mark UID %d", uid)
            return False

        try:
            # Re-select in read-write mode to allow flag changes
            logger.info("mark_seen Step 1: selecting mailbox '%s' (readonly=False)...", self.config.mailbox)
            self._client.select_folder(self.config.mailbox, readonly=False)
            logger.info("mark_seen Step 2: setting \\Seen flag on UID %d...", uid)
            self._client.set_flags(uid, [b"\\Seen"])
            logger.info("mark_seen Step 3: re-selecting mailbox '%s' (readonly=True)...", self.config.mailbox)
            # Switch back to read-only for safety
            self._client.select_folder(self.config.mailbox, readonly=True)
            logger.info("mark_seen: successfully marked UID %d as seen", uid)
            return True
        except Exception as e:
            logger.warning("mark_seen: FAILED to mark UID %d as seen: %s", uid, e, exc_info=True)
            # Try to restore read-only mode
            try:
                self._client.select_folder(self.config.mailbox, readonly=True)
            except Exception:
                pass
            return False

    def select_folder(self, folder: str, readonly: bool = True) -> None:
        """Select a different IMAP folder.

        Parameters
        ----------
        folder : str
            Folder name (e.g. "INBOX", "Trash", "Archive").
        readonly : bool
            Open in read-only mode (True) or read-write (False).
        """
        if not self.is_connected:
            return
        try:
            self._client.select_folder(folder, readonly=readonly)
            logger.info("Selected folder: %s (readonly=%s)", folder, readonly)
        except Exception as e:
            logger.warning("Failed to select folder %s: %s", folder, e)

    def move_message(self, uid: int, dest_folder: str) -> bool:
        """Move a message to a different folder.

        Parameters
        ----------
        uid : int
            Message UID.
        dest_folder : str
            Destination folder name.

        Returns
        -------
        bool
            True on success.
        """
        if not self.is_connected:
            return False
        try:
            self._client.move(uid, dest_folder)
            logger.info("Moved message %d to %s", uid, dest_folder)
            return True
        except Exception as e:
            logger.warning("Failed to move message %d: %s", uid, e)
            return False

    def copy_message(self, uid: int, dest_folder: str) -> bool:
        """Copy a message to a folder (leaves original in place).

        Parameters
        ----------
        uid : int
            Message UID.
        dest_folder : str
            Destination folder name.

        Returns
        -------
        bool
            True on success.
        """
        if not self.is_connected:
            return False
        try:
            self._client.copy(uid, dest_folder)
            logger.info("Copied message %d to %s", uid, dest_folder)
            return True
        except Exception as e:
            logger.warning("Failed to copy message %d: %s", uid, e)
            return False

    def delete_message(self, uid: int, use_trash: bool = True) -> bool:
        """Delete a message.

        Parameters
        ----------
        uid : int
            Message UID.
        use_trash : bool
            If True, move to Trash folder. If False, permanently delete.

        Returns
        -------
        bool
            True on success.
        """
        if not self.is_connected:
            return False

        if use_trash:
            # Try common trash folder names
            for trash_name in ("Trash", "Deleted Messages", "[Gmail]/Trash"):
                if self.move_message(uid, trash_name):
                    return True
            logger.warning("No trash folder found; permanently deleting %d", uid)

        # Permanent delete: set \Deleted flag + EXPUNGE
        try:
            # Re-select in read-write mode for expunge
            self._client.select_folder(self.config.mailbox, readonly=False)
            self._client.set_flags(uid, [b"\\Deleted"])
            self._client.expunge()
            # Re-select read-only
            self._client.select_folder(self.config.mailbox, readonly=True)
            logger.info("Permanently deleted message %d", uid)
            return True
        except Exception as e:
            logger.warning("Failed to delete message %d: %s", uid, e)
            return False

    def get_folders(self) -> list[str]:
        """List all folders in the account.

        Returns
        -------
        list[str]
            List of folder names.
        """
        if not self.is_connected:
            return []
        try:
            folders = self._client.list_folders()
            return [
                f[2].decode() if isinstance(f[2], bytes) else str(f[2])
                for f in folders
            ]
        except Exception as e:
            logger.warning("Failed to list folders: %s", e)
            return []

    def start_idle(self, callback: Callable[[int], None]) -> None:
        """Enter IDLE mode and wait for new messages.

        IDLE mode allows the server to push notifications when new
        messages arrive, eliminating the need for polling.

        Parameters
        ----------
        callback:
            Function to call with the UID when a new message arrives.
        """
        if not self.is_connected:
            logger.info("start_idle: not connected, connecting first...")
            self.connect()

        with self._idle_lock:
            if self._idle_thread and self._idle_thread.is_alive():
                logger.warning("IDLE already running")
                return

            self._stop_event.clear()
            self._idle_thread = threading.Thread(
                target=self._idle_loop,
                args=(callback,),
                daemon=True,
                name="email-idle",
            )
            self._idle_thread.start()
            logger.info("Started IMAP IDLE monitoring (thread=%s)", self._idle_thread.name)

    def stop_idle(self) -> None:
        """Exit IDLE mode gracefully."""
        self._stop_event.set()

        if self._idle_thread:
            self._idle_thread.join(timeout=5)
            self._idle_thread = None

        with self._idle_lock:
            if self._client and self._connected:
                try:
                    self._client.idle_done()
                except Exception:
                    pass

        logger.info("Stopped IMAP IDLE monitoring")

    def _idle_loop(self, callback: Callable[[int], None]) -> None:
        """Background loop that maintains IDLE mode with auto-reconnect."""
        logger.info("IDLE loop starting")
        while not self._stop_event.is_set():
            try:
                # Step 1: Ensure connected
                if not self.is_connected:
                    logger.info("IDLE Step 1: reconnecting...")
                    self.connect()
                logger.info("IDLE Step 1: connected=%s", self._connected)

                # Step 2: Enter IDLE mode
                logger.info("IDLE Step 2: entering IDLE mode...")
                with self._idle_lock:
                    self._client.idle()
                logger.info("IDLE Step 2: IDLE mode active, waiting for server push...")

                # Step 3: Wait for server notification (max 29 min per IMAP spec)
                idle_timeout = min(self.config.imap_idle_timeout or 1740, 1740)
                logger.info("IDLE Step 3: idle_check(timeout=%d) blocking...", idle_timeout)
                responses = self._client.idle_check(timeout=idle_timeout)
                logger.info("IDLE Step 3: idle_check returned %d responses: %s",
                            len(responses), responses if responses else "(empty/timeout)")

                # Step 4: Exit IDLE mode
                logger.info("IDLE Step 4: exiting IDLE mode (idle_done)...")
                with self._idle_lock:
                    self._client.idle_done()
                logger.info("IDLE Step 4: IDLE mode exited")

                # Step 5: Process responses
                if not responses:
                    logger.info("IDLE Step 5: no responses (timeout), re-entering IDLE...")
                    continue

                for i, response in enumerate(responses):
                    logger.info("IDLE Step 5: response[%d] = %s", i, response)
                    # IMAPClient returns tuples in different orders depending on
                    # server: some send (b'EXISTS', 3), others send (3, b'EXISTS').
                    # Check both positions for the response type.
                    resp_type = None
                    if response and len(response) >= 2:
                        if response[0] == b"EXISTS":
                            resp_type = b"EXISTS"
                        elif response[1] == b"EXISTS":
                            resp_type = b"EXISTS"
                        elif response[0] == b"RECENT":
                            resp_type = b"RECENT"
                        elif response[1] == b"RECENT":
                            resp_type = b"RECENT"

                    if resp_type == b"EXISTS":
                        logger.info("IDLE Step 5: EXISTS notification detected — new message on server!")

                        try:
                            logger.info("IDLE Step 5a: fetching unseen messages...")
                            messages = self.fetch_unseen()
                            logger.info("IDLE Step 5a: fetch_unseen returned %d messages", len(messages))
                            for msg in messages:
                                logger.info("IDLE Step 5b: calling callback for UID %d (Message-ID: %s)",
                                            msg["uid"], msg.get("message_id", "?"))
                                try:
                                    callback(msg["uid"])
                                    logger.info("IDLE Step 5b: callback completed for UID %d", msg["uid"])
                                except Exception as e:
                                    logger.error("IDLE Step 5b: callback FAILED for UID %d: %s", msg["uid"], e)
                        except Exception as e:
                            logger.error("IDLE Step 5a: fetch_unseen FAILED: %s", e)
                    else:
                        logger.info("IDLE Step 5: ignoring non-EXISTS response: %s", response)

            except Exception as e:
                if not self._stop_event.is_set():
                    logger.warning("IDLE error (will reconnect in 5s): %s", e, exc_info=True)
                    self._connected = False
                    self._stop_event.wait(5)
                else:
                    logger.info("IDLE loop stopping (stop event set)")

        logger.info("IDLE loop exited")

    def __enter__(self):
        """Context manager support."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager cleanup."""
        self.disconnect()


def send_email(
    config: EmailConfig,
    to: str | list[str],
    subject: str,
    body: str,
    in_reply_to: str | None = None,
    html_body: str | None = None,
) -> bool:
    """Send an email using smtplib.

    Parameters
    ----------
    config:
        EmailConfig with SMTP settings.
    to:
        Recipient email address(es).
    subject:
        Email subject.
    body:
        Plain text body.
    in_reply_to:
        Message-ID of the message being replied to (for threading).
    html_body:
        Optional HTML body (alternative to plain text).

    Returns
    -------
    bool
        True if sent successfully, False otherwise.
    """
    host = config.smtp_host
    port = config.smtp_port
    username = config.smtp_username
    password = config.smtp_password

    if not host:
        logger.error("SMTP host not configured")
        return False

    if not username:
        logger.error("SMTP username not configured")
        return False

    # Build recipient list
    if isinstance(to, str):
        recipients = [to]
    else:
        recipients = list(to)

    if not recipients:
        logger.error("No recipients specified")
        return False

    # Build email message
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = username
    msg["To"] = ", ".join(recipients)

    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
        msg["References"] = in_reply_to

    # Set content
    if html_body:
        msg.set_content(body)
        msg.add_alternative(html_body, subtype="html")
    else:
        msg.set_content(body)

    try:
        if port == 465 or (config.smtp_use_tls and port != 587):
            # Port 465: implicit SSL/TLS (connect with SSL from the start)
            context = ssl.create_default_context()
            with smtplib.SMTP_SSL(host, port, context=context) as server:
                server.login(username, password)
                server.send_message(msg)
        elif config.smtp_use_tls:
            # Port 587: explicit STARTTLS (connect plain, then upgrade)
            context = ssl.create_default_context()
            with smtplib.SMTP(host, port) as server:
                server.starttls(context=context)
                server.login(username, password)
                server.send_message(msg)
        else:
            # No TLS (plaintext — not recommended)
            with smtplib.SMTP(host, port) as server:
                server.login(username, password)
                server.send_message(msg)

        logger.info("Email sent to %s: %s", ", ".join(recipients), subject)
        return True

    except Exception as e:
        logger.error("Failed to send email: %s", e)
        return False
