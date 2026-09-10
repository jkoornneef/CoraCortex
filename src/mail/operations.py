"""
Mail operations: read, search, move, copy, delete, and send.

Provides a high-level API on top of IMAPClient for the plugin tool system.
Each operation selects the appropriate IMAP folder, performs the action,
and returns a human-readable status string.

Folder names use standard IMAP names:
- INBOX
- Trash / Deleted Messages / \\Trash
- Archive / All Mail / Archive
- Sent / Sent Messages
- Custom (user-specified)
"""

from __future__ import annotations

import logging
import smtplib
import ssl as _ssl
from email.message import EmailMessage
from typing import Optional

from imapclient import IMAPClient

from src.config import EmailConfig

logger = logging.getLogger(__name__)


# Common trash folder names to try when deleting
TRASH_FOLDERS = ("Trash", "Deleted Messages", "[Gmail]/Trash")


class EmailOperations:
    """High-level mail operations using IMAP.

    Provides read-only queries, move, copy, and delete operations
    on an IMAP mailbox. Connects on demand and reuses the connection.

    Usage::

        ops = EmailOperations(config)
        ops.connect()
        msgs = ops.search("FROM", "alice@example.com")
        ops.move(msgs[0]["uid"], "Archive")
        ops.disconnect()
    """

    def __init__(self, config: EmailConfig):
        self.config = config
        self._client: IMAPClient | None = None
        self._connected = False
        self._current_mailbox: str | None = None
        self._readonly: bool = True

    @property
    def is_connected(self) -> bool:
        return self._connected and self._client is not None

    # -- Connection ---------------------------------------------------------

    def connect(self) -> None:
        """Connect to IMAP server and select configured mailbox."""
        if self._connected:
            return

        import ssl as _ssl

        if not self.config.imap_host:
            raise ConnectionError("IMAP host not configured")
        if not self.config.imap_username:
            raise ConnectionError("IMAP username not configured")

        try:
            if self.config.imap_use_ssl:
                ctx = _ssl.create_default_context()
                self._client = IMAPClient(
                    self.config.imap_host,
                    port=self.config.imap_port,
                    ssl=True,
                    ssl_context=ctx,
                )
            else:
                self._client = IMAPClient(
                    self.config.imap_host,
                    port=self.config.imap_port,
                    ssl=False,
                )
            self._client.login(
                self.config.imap_username, self.config.imap_password
            )
            self._connected = True
            if self.config.mailbox:
                self._select(self.config.mailbox)
            logger.info(
                "Connected to %s:%d", self.config.imap_host, self.config.imap_port
            )
        except Exception as e:
            self._connected = False
            self._client = None
            raise ConnectionError(f"Failed to connect: {e}")

    def disconnect(self) -> None:
        """Disconnect from IMAP server."""
        if self._client:
            try:
                self._client.logout()
            except Exception:
                pass
        self._client = None
        self._connected = False
        self._readonly = True
        self._current_mailbox = None

    def _ensure_connected(self) -> None:
        """Connect if not already connected."""
        if not self.is_connected:
            self.connect()

    def _select(self, folder: str, readonly: bool = True) -> None:
        """Select a folder, optionally changing readonly mode."""
        if self._client and (self._current_mailbox != folder or
                             self._readonly != readonly):
            self._client.select_folder(folder, readonly=readonly)
            self._current_mailbox = folder
            self._readonly = readonly

    # -- Read operations ----------------------------------------------------

    def search(self, criteria: str, *args: str) -> list[dict]:
        """Search the current mailbox.

        Parameters
        ----------
        criteria : str
            IMAP search key (e.g. "FROM", "SUBJECT", "SINCE", "ALL").
        *args : str
            Additional search arguments.

        Returns
        -------
        list[dict]
            List of dicts with keys: uid, message_id, subject, sender,
            date, flags.
        """
        self._ensure_connected()
        try:
            search_keys = [criteria] + list(args)
            uids = self._client.search(search_keys)
            if not uids:
                return []
            fetched = self._client.fetch(
                uids,
                ["ENVELOPE", "FLAGS"],
            )
            results = []
            for uid in uids:
                data = fetched.get(uid, {})
                envelope = data.get(b"ENVELOPE")
                flags = [
                    f.decode() if isinstance(f, bytes) else f
                    for f in data.get(b"FLAGS", [])
                ]
                results.append({
                    "uid": uid,
                    "message_id": (
                        envelope.message_id.decode()
                        if envelope and envelope.message_id
                        else ""
                    ),
                    "subject": (
                        envelope.subject.decode()
                        if envelope and envelope.subject
                        else ""
                    ),
                    "sender": (
                        str(envelope.from_[0]) if envelope and envelope.from_ else ""
                    ),
                    "date": (
                        envelope.date.decode()
                        if envelope and envelope.date
                        else ""
                    ),
                    "flags": flags,
                })
            return results
        except Exception as e:
            logger.error("Search failed: %s", e)
            return []

    def get_folders(self) -> list[str]:
        """List all folders in the account."""
        self._ensure_connected()
        try:
            folders = self._client.list_folders()
            return [
                f[2].decode() if isinstance(f[2], bytes) else str(f[2])
                for f in folders
            ]
        except Exception as e:
            logger.error("Failed to list folders: %s", e)
            return []

    # -- Move / copy / delete -----------------------------------------------

    def move(self, uid: int, dest_folder: str) -> bool:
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
        self._ensure_connected()
        try:
            self._client.move(uid, dest_folder)
            logger.info("Moved message %d to %s", uid, dest_folder)
            return True
        except Exception as e:
            logger.error("Move failed for message %d: %s", uid, e)
            return False

    def copy(self, uid: int, dest_folder: str) -> bool:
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
        self._ensure_connected()
        try:
            self._client.copy(uid, dest_folder)
            logger.info("Copied message %d to %s", uid, dest_folder)
            return True
        except Exception as e:
            logger.error("Copy failed for message %d: %s", uid, e)
            return False

    def delete(self, uid: int, use_trash: bool = True) -> bool:
        """Delete a message.

        If ``use_trash`` is True, moves to the first available trash folder.
        Otherwise, permanently deletes via \\Deleted flag + EXPUNGE.

        Parameters
        ----------
        uid : int
            Message UID.
        use_trash : bool
            Move to trash instead of permanent delete.

        Returns
        -------
        bool
            True on success.
        """
        self._ensure_connected()
        if use_trash:
            # Try to move to a known trash folder
            available_folders = self.get_folders()
            for trash_name in TRASH_FOLDERS:
                if trash_name in available_folders:
                    return self.move(uid, trash_name)
            # Fallback: permanent delete
            logger.warning(
                "No trash folder found; permanently deleting message %d", uid
            )
        return self._permanent_delete(uid)

    def _permanent_delete(self, uid: int) -> bool:
        """Permanently delete a message (\\Deleted + EXPUNGE)."""
        try:
            # Re-select in read-write mode
            self._select(self.config.mailbox, readonly=False)
            self._client.set_flags(uid, [b"\\Deleted"])
            self._client.expunge()
            # Re-select read-only
            self._select(self.config.mailbox, readonly=True)
            logger.info("Permanently deleted message %d", uid)
            return True
        except Exception as e:
            logger.error("Delete failed for message %d: %s", uid, e)
            return False

    def mark_seen(self, uid: int) -> bool:
        """Mark a message as seen."""
        self._ensure_connected()
        try:
            self._client.set_flags(uid, [b"\\Seen"])
            return True
        except Exception as e:
            logger.error("Failed to mark message %d as seen: %s", uid, e)
            return False

    def add_flag(self, uid: int, flag: str) -> bool:
        """Add a flag to a message."""
        self._ensure_connected()
        try:
            self._client.set_flags(uid, [flag.encode()])
            return True
        except Exception as e:
            logger.error("Failed to add flag to message %d: %s", uid, e)
            return False

    # -- Read operations (full message) --------------------------------------

    def read(self, uid: int) -> dict:
        """Read the full content of a message by UID.

        Parameters
        ----------
        uid : int
            Message UID.

        Returns
        -------
        dict
            Keys: ``uid``, ``message_id``, ``subject``, ``sender``,
            ``recipients_to``, ``recipients_cc``, ``date``, ``body``,
            ``flags``, ``has_attachments``.
            Returns empty dict on failure.
        """
        self._ensure_connected()
        try:
            fetched = self._client.fetch(
                uid, ["RFC822", "ENVELOPE", "FLAGS"]
            )
            data = fetched.get(uid, {})
            if not data:
                logger.warning("No data returned for UID %d", uid)
                return {}

            # Parse the raw RFC822 message
            raw = data.get(b"RFC822")
            if not raw:
                return {}

            import email as _email
            from email import policy as _policy
            msg = _email.message_from_bytes(raw, policy=_policy.default)

            envelope = data.get(b"ENVELOPE")
            flags = [
                f.decode() if isinstance(f, bytes) else f
                for f in data.get(b"FLAGS", [])
            ]

            # Extract body
            body = ""
            if msg.is_multipart():
                for part in msg.walk():
                    ct = part.get_content_type()
                    disp = str(part.get("Content-Disposition", ""))
                    if "attachment" in disp:
                        continue
                    if ct == "text/plain":
                        body = part.get_content() if hasattr(part, "get_content") else str(part.get_payload(decode=True))
                        break
            else:
                body = msg.get_content() if hasattr(msg, "get_content") else str(msg.get_payload(decode=True))

            # Extract recipients
            to_list = []
            cc_list = []
            if envelope:
                if envelope.to:
                    to_list = [str(addr) for addr in envelope.to]
                if envelope.cc:
                    cc_list = [str(addr) for addr in envelope.cc]

            return {
                "uid": uid,
                "message_id": (
                    envelope.message_id.decode()
                    if envelope and envelope.message_id
                    else ""
                ),
                "subject": (
                    envelope.subject.decode()
                    if envelope and envelope.subject
                    else ""
                ),
                "sender": (
                    str(envelope.from_[0])
                    if envelope and envelope.from_
                    else ""
                ),
                "recipients_to": to_list,
                "recipients_cc": cc_list,
                "date": (
                    envelope.date.decode()
                    if envelope and envelope.date
                    else ""
                ),
                "body": body,
                "flags": flags,
                "has_attachments": any(
                    "attachment" in str(part.get("Content-Disposition", ""))
                    for part in msg.walk()
                ) if msg.is_multipart() else False,
            }
        except Exception as e:
            logger.error("Failed to read message %d: %s", uid, e)
            return {}

    def search_read(
        self,
        criteria: str,
        *args: str,
        max_messages: int = 10,
    ) -> list[dict]:
        """Search and read the full content of matching messages.

        Convenience method that combines ``search()`` and ``read()``,
        returning full message bodies for the most recent matches.

        Parameters
        ----------
        criteria : str
            IMAP search key (e.g. ``"FROM"``).
        *args : str
            Search arguments (e.g. ``"alice@example.com"``).
        max_messages : int
            Maximum number of messages to read.

        Returns
        -------
        list[dict]
            Full message dicts (see :meth:`read`).
        """
        summaries = self.search(criteria, *args)
        # Read most recent first, limited by max_messages
        results = []
        for entry in summaries[:max_messages]:
            full = self.read(entry["uid"])
            if full:
                results.append(full)
        return results

    # -- Send ----------------------------------------------------------------

    def send(
        self,
        to: str | list[str],
        subject: str,
        body: str,
        *,
        cc: str | list[str] | None = None,
        bcc: str | list[str] | None = None,
        in_reply_to: str | None = None,
        references: str | None = None,
    ) -> bool:
        """Send an email via SMTP.

        Parameters
        ----------
        to : str or list[str]
            Recipient address(es).
        subject : str
            Email subject line.
        body : str
            Plain-text body.
        cc : str or list[str], optional
            Cc recipients.
        bcc : str or list[str], optional
            Bcc recipients.
        in_reply_to : str, optional
            Message-ID of the message being replied to.
        references : str, optional
            Space-separated list of Message-IDs for the thread.

        Returns
        -------
        bool
            True on success.
        """
        if not self.config.smtp_host:
            logger.error("SMTP host not configured; cannot send email")
            return False

        msg = EmailMessage()
        msg["From"] = self.config.smtp_username or self.config.imap_username
        msg["Subject"] = subject
        msg.set_content(body)

        # To
        if isinstance(to, str):
            to = [to]
        msg["To"] = ", ".join(to)

        # Cc
        if cc:
            if isinstance(cc, str):
                cc = [cc]
            msg["Cc"] = ", ".join(cc)

        # Bcc
        if bcc:
            if isinstance(bcc, str):
                bcc = [bcc]
            msg["Bcc"] = ", ".join(bcc)

        # Reply threading
        if in_reply_to:
            msg["In-Reply-To"] = in_reply_to
            if references:
                msg["References"] = references
            else:
                msg["References"] = in_reply_to

        try:
            host = self.config.smtp_host
            port = self.config.smtp_port
            username = self.config.smtp_username or self.config.imap_username
            password = self.config.smtp_password or self.config.imap_password

            if self.config.smtp_use_tls:
                context = _ssl.create_default_context()
                with smtplib.SMTP(host, port) as server:
                    server.starttls(context=context)
                    if username and password:
                        server.login(username, password)
                    server.send_message(msg)
            else:
                with smtplib.SMTP(host, port) as server:
                    if username and password:
                        server.login(username, password)
                    server.send_message(msg)

            logger.info("Sent email to %s — subject: %s", msg["To"], subject)
            return True
        except Exception as e:
            logger.error("Failed to send email: %s", e)
            return False

    # -- Context manager ----------------------------------------------------

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()
