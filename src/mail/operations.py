"""
Mail operations: read-only queries, move, copy, and delete.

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

    # -- Context manager ----------------------------------------------------

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()
