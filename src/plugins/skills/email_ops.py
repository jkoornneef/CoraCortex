"""
Email Operations Skill — LLM tool-calling interface for email.

Exposes read, search, send, move, copy, and delete operations to the LLM
through the standard skill interface (``name``, ``description``, ``execute``).

The LLM can invoke any of the six actions via a single ``execute()`` call:

.. code-block:: json

    {
        "action": "search",
        "criteria": "FROM",
        "args": ["alice@example.com"]
    }

Supported actions
-----------------
- ``search``  — IMAP search; returns message summaries (uid, subject, sender, …).
- ``read``    — Read full message content by UID.
- ``send``    — Compose and send a new email.
- ``reply``   — Reply to an existing message (threaded via In-Reply-To).
- ``move``    — Move a message to a folder.
- ``copy``    — Copy a message to a folder.
- ``delete``  — Delete a message (move to Trash by default).
- ``folders`` — List all IMAP folders.

Configuration
-------------
The skill reads SMTP/IMAP credentials from the ``EmailConfig`` passed at
construction time.  No separate skill config block is needed — the
existing ``email:`` section in ``app.yaml`` provides everything.

Expected config block (from ``app.yaml``)::

    email:
      imap_host: imap.example.com
      imap_port: 993
      imap_username: user@example.com
      imap_password: ""              # use CORA_IMAP_PASSWORD env var
      smtp_host: smtp.example.com
      smtp_port: 587
      smtp_username: user@example.com
      smtp_password: ""              # use CORA_SMTP_PASSWORD env var
"""

from __future__ import annotations

import logging
from typing import Any

from src.config import EmailConfig
from src.mail.operations import EmailOperations

logger = logging.getLogger(__name__)


class EmailOpsSkill:
    """LLM-callable skill for email read, write, delete, and move operations.

    Usage::

        skill = EmailOpsSkill(config=config.chat_email)
        result = skill.execute(action="search", criteria="FROM", args=["alice@x.com"])
    """

    name = "email_ops"
    description = (
        "Read, search, send, reply, move, copy, or delete emails. "
        "Actions: search, read, send, reply, move, copy, delete, folders."
    )

    def __init__(self, config: EmailConfig):
        """
        Parameters
        ----------
        config:
            EmailConfig with IMAP and SMTP settings for the target account.
        """
        self.config = config
        self._ops: EmailOperations | None = None

    @property
    def ops(self) -> EmailOperations:
        """Lazy-initialised EmailOperations instance."""
        if self._ops is None:
            self._ops = EmailOperations(self.config)
        return self._ops

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def execute(self, action: str, **kwargs: Any) -> dict[str, Any]:
        """Execute an email operation.

        Parameters
        ----------
        action:
            One of: ``search``, ``read``, ``send``, ``reply``,
            ``move``, ``copy``, ``delete``, ``folders``.
        **kwargs:
            Action-specific parameters (see individual methods).

        Returns
        -------
        dict
            ``{"success": bool, "output": str, "data": Any}``
        """
        dispatch = {
            "search": self._action_search,
            "read": self._action_read,
            "send": self._action_send,
            "reply": self._action_reply,
            "move": self._action_move,
            "copy": self._action_copy,
            "delete": self._action_delete,
            "folders": self._action_folders,
        }

        handler = dispatch.get(action)
        if handler is None:
            return {
                "success": False,
                "output": f"Unknown action: {action!r}. "
                          f"Available: {', '.join(sorted(dispatch))}",
                "data": None,
            }

        try:
            return handler(**kwargs)
        except Exception as e:
            logger.error("Email skill action %r failed: %s", action, e)
            return {"success": False, "output": str(e), "data": None}

    # ------------------------------------------------------------------
    # Action handlers
    # ------------------------------------------------------------------

    def _action_search(
        self,
        criteria: str = "ALL",
        args: list[str] | None = None,
        max_messages: int = 10,
        **_: Any,
    ) -> dict[str, Any]:
        """Search the mailbox and return message summaries."""
        try:
            self.ops.connect()
            search_args = args or []
            summaries = self.ops.search(criteria, *search_args)
            limited = summaries[:max_messages]
            lines = [self._format_summary(s) for s in limited]
            output = (
                f"Found {len(summaries)} messages"
                f"{f' (showing {len(limited)})' if len(summaries) > len(limited) else ''}.\n\n"
                + "\n\n".join(lines)
                if lines
                else "No messages found."
            )
            return {"success": True, "output": output, "data": limited}
        finally:
            self.ops.disconnect()

    def _action_read(self, uid: int, **_: Any) -> dict[str, Any]:
        """Read the full content of a message by UID."""
        try:
            self.ops.connect()
            msg = self.ops.read(uid)
            if not msg:
                return {"success": False, "output": f"No message found with UID {uid}.", "data": None}

            output = self._format_full_message(msg)
            return {"success": True, "output": output, "data": msg}
        finally:
            self.ops.disconnect()

    def _action_send(
        self,
        to: str | list[str] = "",
        subject: str = "",
        body: str = "",
        cc: str | list[str] | None = None,
        bcc: str | list[str] | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        """Send a new email."""
        if not to:
            return {"success": False, "output": "Recipient (to) is required.", "data": None}
        if not subject:
            return {"success": False, "output": "Subject is required.", "data": None}

        try:
            self.ops.connect()
            ok = self.ops.send(to, subject, body, cc=cc, bcc=bcc)
            if ok:
                recipients = to if isinstance(to, list) else [to]
                return {
                    "success": True,
                    "output": f"Email sent to {', '.join(recipients)} — subject: {subject}",
                    "data": None,
                }
            return {"success": False, "output": "Failed to send email (SMTP error).", "data": None}
        finally:
            self.ops.disconnect()

    def _action_reply(
        self,
        uid: int = 0,
        body: str = "",
        **_: Any,
    ) -> dict[str, Any]:
        """Reply to an existing message."""
        if not uid:
            return {"success": False, "output": "Original message UID is required.", "data": None}
        if not body:
            return {"success": False, "output": "Reply body is required.", "data": None}

        try:
            self.ops.connect()
            original = self.ops.read(uid)
            if not original:
                return {"success": False, "output": f"Original message UID {uid} not found.", "data": None}

            subject = original.get("subject", "")
            if not subject.lower().startswith("re:"):
                subject = f"Re: {subject}"

            sender = original.get("sender", "")
            in_reply_to = original.get("message_id", "")
            references = in_reply_to  # simple single-message reference

            ok = self.ops.send(
                to=sender,
                subject=subject,
                body=body,
                in_reply_to=in_reply_to,
                references=references,
            )
            if ok:
                return {
                    "success": True,
                    "output": f"Reply sent to {sender} — subject: {subject}",
                    "data": None,
                }
            return {"success": False, "output": "Failed to send reply (SMTP error).", "data": None}
        finally:
            self.ops.disconnect()

    def _action_move(
        self, uid: int = 0, dest_folder: str = "", **_: Any
    ) -> dict[str, Any]:
        """Move a message to a different folder."""
        if not uid:
            return {"success": False, "output": "Message UID is required.", "data": None}
        if not dest_folder:
            return {"success": False, "output": "Destination folder is required.", "data": None}

        try:
            self.ops.connect()
            ok = self.ops.move(uid, dest_folder)
            if ok:
                return {
                    "success": True,
                    "output": f"Message {uid} moved to {dest_folder}.",
                    "data": None,
                }
            return {"success": False, "output": f"Failed to move message {uid} to {dest_folder}.", "data": None}
        finally:
            self.ops.disconnect()

    def _action_copy(
        self, uid: int = 0, dest_folder: str = "", **_: Any
    ) -> dict[str, Any]:
        """Copy a message to a folder."""
        if not uid:
            return {"success": False, "output": "Message UID is required.", "data": None}
        if not dest_folder:
            return {"success": False, "output": "Destination folder is required.", "data": None}

        try:
            self.ops.connect()
            ok = self.ops.copy(uid, dest_folder)
            if ok:
                return {
                    "success": True,
                    "output": f"Message {uid} copied to {dest_folder}.",
                    "data": None,
                }
            return {"success": False, "output": f"Failed to copy message {uid} to {dest_folder}.", "data": None}
        finally:
            self.ops.disconnect()

    def _action_delete(
        self, uid: int = 0, use_trash: bool = True, **_: Any
    ) -> dict[str, Any]:
        """Delete a message (move to Trash by default)."""
        if not uid:
            return {"success": False, "output": "Message UID is required.", "data": None}

        try:
            self.ops.connect()
            ok = self.ops.delete(uid, use_trash=use_trash)
            if ok:
                mode = "trashed" if use_trash else "permanently deleted"
                return {
                    "success": True,
                    "output": f"Message {uid} {mode}.",
                    "data": None,
                }
            return {"success": False, "output": f"Failed to delete message {uid}.", "data": None}
        finally:
            self.ops.disconnect()

    def _action_folders(self, **_: Any) -> dict[str, Any]:
        """List all IMAP folders."""
        try:
            self.ops.connect()
            folders = self.ops.get_folders()
            output = "Available folders:\n" + "\n".join(f"  - {f}" for f in folders)
            if not folders:
                output = "No folders found."
            return {"success": True, "output": output, "data": folders}
        finally:
            self.ops.disconnect()

    # ------------------------------------------------------------------
    # Formatting helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_summary(entry: dict) -> str:
        """Format a search result summary for display."""
        uid = entry.get("uid", "?")
        subject = entry.get("subject", "(no subject)")
        sender = entry.get("sender", "")
        date = entry.get("date", "")
        flags = entry.get("flags", [])
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        return f"[UID {uid}] {subject}\n  From: {sender}\n  Date: {date}{flag_str}"

    @staticmethod
    def _format_full_message(msg: dict) -> str:
        """Format a full message for display."""
        lines = []
        lines.append(f"Subject: {msg.get('subject', '')}")
        lines.append(f"From: {msg.get('sender', '')}")
        to = msg.get("recipients_to", [])
        if to:
            lines.append(f"To: {', '.join(to)}")
        cc = msg.get("recipients_cc", [])
        if cc:
            lines.append(f"Cc: {', '.join(cc)}")
        lines.append(f"Date: {msg.get('date', '')}")
        lines.append(f"Message-ID: {msg.get('message_id', '')}")
        flags = msg.get("flags", [])
        if flags:
            lines.append(f"Flags: {', '.join(flags)}")
        lines.append("")
        lines.append(msg.get("body", "(no body)"))
        return "\n".join(lines)
