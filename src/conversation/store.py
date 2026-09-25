from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path


@dataclass(frozen=True)
class Message:
    message_id: int
    conversation_id: str
    role: str
    content: str
    channel: str
    external_id: str | None
    created_at: str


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
            CREATE TABLE IF NOT EXISTS messages (
                message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                channel TEXT NOT NULL,
                external_id TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(channel, external_id),
                FOREIGN KEY(conversation_id) REFERENCES conversations(conversation_id)
            );
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages(conversation_id, message_id);
            """
        )
        self.conn.commit()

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
    ) -> Message:
        now = self._now()
        try:
            cursor = self.conn.execute(
                """
                INSERT INTO messages(
                    conversation_id, role, content, channel, external_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (conversation_id, role, content, channel, external_id, now),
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
