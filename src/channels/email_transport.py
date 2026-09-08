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
            List of dicts with keys: uid, message_id, parsed (ParsedEmail)
        """
        if not self.is_connected:
            self.connect()

        try:
            unseen_uids = self._client.search(["UNSEEN"])

            if not unseen_uids:
                return []

            messages = []
            for uid in unseen_uids:
                try:
                    raw_data = self._client.fetch([uid], ["RFC822"])

                    if uid in raw_data and "RFC822" in raw_data[uid]:
                        raw_email = raw_data[uid]["RFC822"]
                        parsed = parse_email(raw_email)

                        messages.append(
                            {
                                "uid": uid,
                                "message_id": parsed.message_id,
                                "parsed": parsed,
                                "raw": raw_email,
                            }
                        )
                except Exception as e:
                    logger.warning("Failed to fetch message %d: %s", uid, e)

            return messages

        except Exception as e:
            logger.error("Failed to search for unseen messages: %s", e)
            self._connected = False
            raise

    def mark_seen(self, uid: int) -> None:
        """Mark a message as seen (adds SEEN flag)."""
        if not self.is_connected:
            return

        try:
            self._client.set_flags(uid, [b"\\Seen"])
        except Exception as e:
            logger.warning("Failed to mark message %d as seen: %s", uid, e)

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
            logger.info("Started IMAP IDLE monitoring")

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
        while not self._stop_event.is_set():
            try:
                if not self.is_connected:
                    self.connect()

                with self._idle_lock:
                    self._client.idle()

                # Wait for response (max 29 min per IMAP spec)
                idle_timeout = min(self.config.imap_idle_timeout or 1740, 1740)
                responses = self._client.idle_check(timeout=idle_timeout)

                with self._idle_lock:
                    self._client.idle_done()

                # Process responses
                for response in responses:
                    if response and response[0] == b"EXISTS":
                        logger.info("New message notification received")

                        try:
                            messages = self.fetch_unseen()
                            for msg in messages:
                                try:
                                    callback(msg["uid"])
                                except Exception as e:
                                    logger.error("Error in IDLE callback: %s", e)
                        except Exception as e:
                            logger.error("Error fetching new messages: %s", e)

            except Exception as e:
                if not self._stop_event.is_set():
                    logger.warning("IDLE error (will reconnect): %s", e)
                    self._connected = False
                    self._stop_event.wait(5)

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
        if config.smtp_use_tls:
            context = ssl.create_default_context()
            with smtplib.SMTP(host, port) as server:
                server.starttls(context=context)
                server.login(username, password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(host, port) as server:
                server.login(username, password)
                server.send_message(msg)

        logger.info("Email sent to %s: %s", ", ".join(recipients), subject)
        return True

    except Exception as e:
        logger.error("Failed to send email: %s", e)
        return False
