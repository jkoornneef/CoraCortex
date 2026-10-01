from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


#: Roles the OpenAI chat-completions API understands.  ``tool`` and
#: ``system`` were previously rejected by the store even though ``llm_call``
#: produces both in its ``history_out`` — the assistant's ``tool_calls``
#: envelope and the ``role: tool`` results that answer it.
#:
#: ``tool_calls`` is *not* a role.  It is an assistant message that carries a
#: ``tool_calls`` array, and its presence is what makes the following
#: ``tool`` messages meaningful.  See :func:`is_tool_turn`.
VALID_ROLES = frozenset({"user", "assistant", "tool", "system"})


def is_tool_turn(message: dict[str, Any]) -> bool:
    """True if *message* is part of a tool exchange.

    Covers both halves: the assistant message that requested the call (it has
    a ``tool_calls`` envelope) and the ``tool`` result that answered it.
    Reconciliation has to drop both, because a ``tool`` message with no
    matching request is a protocol error at any endpoint.
    """
    if message.get("role") == "tool":
        return True
    return bool(message.get("tool_calls"))


def _iter_call_ids(serialised_calls: str) -> list[str]:
    """Extract ``tool_call.id`` values from a serialised ``tool_calls`` array.

    Returns an empty list on unreadable JSON rather than raising: a corrupt
    envelope must not stop a conversation from loading, and the message's
    text is still worth sending.
    """
    try:
        calls = json.loads(serialised_calls)
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(calls, list):
        return []
    return [
        call["id"] for call in calls
        if isinstance(call, dict) and call.get("id")
    ]


@dataclass(frozen=True)
class Message:
    message_id: int
    conversation_id: str
    role: str
    content: str
    channel: str
    external_id: str | None
    created_at: str
    #: ``"provider/model"`` that produced this message, when known.
    #: NULL means unknown — not "produced by no model".  Reconciliation needs
    #: this to tell a genuine model switch from a continuation.
    model: str | None = None
    #: Serialised ``tool_calls`` envelope for an assistant turn that requested
    #: tools.  Stored separately from ``content`` so a text-only reader can
    #: ignore it and a protocol-faithful reader can restore it.
    tool_calls: str | None = None
    tool_call_id: str | None = None
    #: The tool's name, when known.  Cheap to store and makes a stripped
    #: history legible in logs instead of a wall of anonymous JSON.
    tool_name: str | None = None

    def to_message_dict(self) -> dict[str, Any]:
        """Render as an OpenAI-shaped message dict.

        Reconstruction is deliberately lossless for the fields that matter
        to the API: a ``tool`` message keeps its ``tool_call_id``, and an
        assistant message that requested tools gets its envelope back.  A
        message with neither is plain ``{"role", "content"}``.
        """
        out: dict[str, Any] = {"role": self.role, "content": self.content or ""}
        if self.tool_calls:
            try:
                out["tool_calls"] = json.loads(self.tool_calls)
            except (json.JSONDecodeError, TypeError):
                # Corrupt envelope: drop it rather than send invalid JSON.
                # The text content still stands on its own.
                logger.warning(
                    "[conversation] Message %s has an unreadable tool_calls "
                    "envelope; dropping it and keeping the text.",
                    self.message_id,
                )
        if self.tool_call_id:
            out["tool_call_id"] = self.tool_call_id
        return out


@dataclass(frozen=True)
class ConversationRecord:
    conversation_id: str
    profile_id: str
    channel: str
    channel_conversation_id: str
    created_at: str
    updated_at: str


class ConversationStore:
    """SQLite persistence for one user's conversations and channel messages."""

    def __init__(self, db_path: str | Path):
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "ConversationStore":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS profiles (
                profile_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                profile_id TEXT NOT NULL,
                channel TEXT NOT NULL,
                channel_conversation_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(profile_id, channel, channel_conversation_id),
                FOREIGN KEY(profile_id) REFERENCES profiles(profile_id)
            );
            """
        )
        self._ensure_messages_table()
        self.conn.commit()

    #: Columns the current ``messages`` schema requires.  Checked on every
    #: startup; a table missing any of them is dropped and rebuilt.
    _MESSAGE_COLUMNS = (
        "message_id", "conversation_id", "role", "content", "channel",
        "external_id", "created_at", "model", "tool_calls",
        "tool_call_id", "tool_name",
    )

    def _ensure_messages_table(self) -> None:
        """Create ``messages``, rebuilding it if it predates this schema.

        A destructive rebuild rather than a migration: the previous schema
        could not represent a tool call at all, so every row it holds is
        text-only and cannot be reconciled.  There is nothing to migrate
        *to* — the old rows would simply be dropped by any correct
        reconciliation anyway, and doing it explicitly makes the loss
        visible instead of leaving rows that look replayable and are not.

        The rebuild is announced at WARNING rather than done quietly: losing
        conversation history is not a detail a user should learn about from
        a missing reply.
        """
        existing = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='messages'"
        ).fetchone()
        if existing is not None:
            columns = {
                row["name"]
                for row in self.conn.execute("PRAGMA table_info(messages)")
            }
            if set(self._MESSAGE_COLUMNS).issubset(columns):
                return
            dropped = self.conn.execute(
                "SELECT COUNT(*) FROM messages"
            ).fetchone()[0]
            logger.warning(
                "[conversation] Rebuilding the messages table for the "
                "tool-history schema. %d existing message(s) will be "
                "discarded — the old schema could not record tool calls, so "
                "none of them could be replayed to a model switch safely.",
                dropped,
            )
            self.conn.execute("DROP TABLE messages")

        self.conn.executescript(
            """
            CREATE TABLE messages (
                message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                channel TEXT NOT NULL,
                external_id TEXT,
                created_at TEXT NOT NULL,
                -- "provider/model" that produced this row; NULL = unknown.
                -- Reconciliation compares this to decide whether a turn
                -- happened under a different model than the next one.
                model TEXT,
                -- JSON array: the assistant's tool_calls envelope.
                tool_calls TEXT,
                -- Links a role='tool' result back to its request.
                tool_call_id TEXT,
                tool_name TEXT,
                UNIQUE(channel, external_id),
                FOREIGN KEY(conversation_id)
                    REFERENCES conversations(conversation_id)
            );
            -- Created here rather than in the script above: on a fresh
            -- database the table does not exist yet at that point, and
            -- CREATE INDEX on a missing table is an error, not a no-op.
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages(conversation_id, message_id);
            """
        )

    def ensure_profile(self, profile_id: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO profiles(profile_id, created_at) VALUES (?, ?)",
            (profile_id, self._now()),
        )
        self.conn.commit()

    def get_or_create_conversation(
        self,
        profile_id: str,
        channel: str,
        channel_conversation_id: str,
    ) -> str:
        self.ensure_profile(profile_id)
        conversation_id = f"{profile_id}:{channel}:{channel_conversation_id}"
        now = self._now()
        self.conn.execute(
            """
            INSERT OR IGNORE INTO conversations(
                conversation_id, profile_id, channel, channel_conversation_id,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (conversation_id, profile_id, channel, channel_conversation_id, now, now),
        )
        self.conn.commit()
        return conversation_id

    def find_message(self, channel: str, external_id: str | None) -> Message | None:
        if not external_id:
            return None
        row = self.conn.execute(
            "SELECT * FROM messages WHERE channel = ? AND external_id = ?",
            (channel, external_id),
        ).fetchone()
        return self._message(row) if row else None

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        channel: str,
        external_id: str | None = None,
        model: str | None = None,
        tool_calls: Any = None,
        tool_call_id: str | None = None,
        tool_name: str | None = None,
    ) -> Message:
        """Append one message.

        ``role`` is validated against :data:`VALID_ROLES`.  Rejecting an
        unknown role here rather than at the API keeps the failure next to
        the write that caused it — the previous constraint silently refused
        every ``tool`` message, which is why tool history could not be
        persisted at all.
        """
        if role not in VALID_ROLES:
            raise ValueError(
                f"Invalid message role {role!r}. Expected one of "
                f"{sorted(VALID_ROLES)}."
            )

        serialised_calls: str | None = None
        if tool_calls:
            serialised_calls = (
                tool_calls if isinstance(tool_calls, str)
                else json.dumps(tool_calls)
            )

        now = self._now()
        try:
            cursor = self.conn.execute(
                """
                INSERT INTO messages(
                    conversation_id, role, content, channel, external_id,
                    created_at, model, tool_calls, tool_call_id, tool_name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (conversation_id, role, content, channel, external_id, now,
                 model, serialised_calls, tool_call_id, tool_name),
            )
            self.conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
                (now, conversation_id),
            )
            self.conn.commit()
        except sqlite3.IntegrityError:
            existing = self.find_message(channel, external_id)
            if existing is None:
                raise
            return existing

        row = self.conn.execute(
            "SELECT * FROM messages WHERE message_id = ?", (cursor.lastrowid,)
        ).fetchone()
        return self._message(row)

    def list_messages(self, conversation_id: str, limit: int | None = None) -> list[Message]:
        if limit is None:
            rows = self.conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY message_id",
                (conversation_id,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? "
                "ORDER BY message_id DESC LIMIT ?",
                (conversation_id, limit),
            ).fetchall()
            rows = list(reversed(rows))
        return [self._message(row) for row in rows]

    def list_message_dicts(
        self,
        conversation_id: str,
        limit: int | None = None,
        model: str | None = None,
        reconcile: bool = True,
    ) -> list[dict[str, Any]]:
        """Return history as OpenAI-shaped message dicts, ready for a model.

        ``model`` is the model about to answer.  When ``reconcile`` is set and
        it differs from the model that produced the stored tool turns, those
        turns are stripped — see :meth:`_reconcile` for why.
        """
        rows = self.list_messages(conversation_id, limit)
        messages = [m.to_message_dict() for m in rows]

        if not reconcile or not model:
            return messages

        return self._reconcile(messages, rows, model)

    @staticmethod
    def _reconcile(
        messages: list[dict[str, Any]],
        rows: list[Message],
        model: str,
    ) -> list[dict[str, Any]]:
        """Strip tool turns the incoming *model* could not interpret.

        A ``tool`` message is only meaningful next to the assistant message
        that requested it, and a request is only meaningful to a model that
        can call tools.  Replaying a tool exchange to a model without tool
        support produces either a protocol error or, worse, a confident
        answer that treats a stale tool result as fresh context.

        On a switch:
          * an assistant message that requested tools keeps its **text** and
            loses the ``tool_calls`` envelope — the model's own words still
            stand, they are just no longer a call the new model must answer;
          * the ``tool`` results are dropped entirely, since they have no
            referent once the request is gone.

        Text turns are never touched.  A switch must not cost the
        conversation its actual content.
        """
        # Find the last message that came from a *different* model.  Only
        # tool turns attributed to that older model are at risk; tool turns
        # the incoming model itself produced are still interpretable.
        stale_tool_ids: set[str] = set()
        switch_index = -1
        for index, row in enumerate(rows):
            if row.model and row.model != model and (row.tool_calls or row.role == "tool"):
                switch_index = index
                break

        if switch_index < 0:
            return messages

        # Walk forward from the switch, collecting the ids of every tool
        # exchange that belongs to the previous model.
        for row in rows[switch_index:]:
            if not row.model or row.model == model:
                continue
            if row.tool_calls:
                for call in _iter_call_ids(row.tool_calls):
                    stale_tool_ids.add(call)
            if row.role == "tool" and row.tool_call_id:
                stale_tool_ids.add(row.tool_call_id)

        if not stale_tool_ids:
            return messages

        dropped = 0
        cleaned: list[dict[str, Any]] = []
        for message in messages:
            if message.get("role") == "tool":
                if message.get("tool_call_id") in stale_tool_ids:
                    dropped += 1
                    continue
            calls = message.get("tool_calls")
            if calls and any(
                call.get("id") in stale_tool_ids for call in calls
            ):
                # Keep the text, drop the envelope.
                message = {k: v for k, v in message.items() if k != "tool_calls"}
                dropped += 1
            cleaned.append(message)

        logger.info(
            "[conversation] Model switched to %s: stripped %d tool message(s) "
            "from %s that the previous model produced.",
            model, dropped, rows[switch_index].model or "an earlier model",
        )
        return cleaned

    def list_conversations_older_than(self, cutoff: datetime) -> list[ConversationRecord]:
        """Conversations whose last message is older than *cutoff* (stale chats)."""
        rows = self.conn.execute(
            "SELECT * FROM conversations WHERE updated_at < ? ORDER BY updated_at",
            (cutoff.isoformat(),),
        ).fetchall()
        return [
            ConversationRecord(
                conversation_id=row["conversation_id"],
                profile_id=row["profile_id"],
                channel=row["channel"],
                channel_conversation_id=row["channel_conversation_id"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    @staticmethod
    def _message(row: sqlite3.Row) -> Message:
        return Message(
            message_id=row["message_id"],
            conversation_id=row["conversation_id"],
            role=row["role"],
            content=row["content"],
            channel=row["channel"],
            external_id=row["external_id"],
            created_at=row["created_at"],
            model=row["model"],
            tool_calls=row["tool_calls"],
            tool_call_id=row["tool_call_id"],
            tool_name=row["tool_name"],
        )

    def purge_old(self, days: int) -> int:
        """Delete messages older than *days* days.  Returns the count removed.

        A value of ``days=0`` disables purging and returns 0 immediately.
        Conversations that become empty after purging are also removed.
        """
        if days <= 0:
            return 0

        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()

        # Count messages to be deleted
        count = self.conn.execute(
            "SELECT COUNT(*) FROM messages WHERE created_at < ?", (cutoff,)
        ).fetchone()[0]

        if count == 0:
            return 0

        self.conn.execute("DELETE FROM messages WHERE created_at < ?", (cutoff,))

        # Remove conversations that have no messages left
        self.conn.execute("""
            DELETE FROM conversations WHERE conversation_id NOT IN
            (SELECT DISTINCT conversation_id FROM messages)
        """)

        self.conn.commit()
        return count

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()
