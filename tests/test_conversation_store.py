"""Tests for ConversationStore additions: staleness queries and capped history."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.conversation import ConversationRecord, ConversationStore


def test_list_conversations_older_than_returns_only_stale_ones(tmp_path: Path):
    with ConversationStore(tmp_path / "conversation.db") as store:
        stale_id = store.get_or_create_conversation("owner", "web", "stale-chat")
        store.add_message(stale_id, "user", "hello", "web")

        fresh_id = store.get_or_create_conversation("owner", "web", "fresh-chat")
        store.add_message(fresh_id, "user", "hi", "web")

        # Backdate the stale conversation's updated_at directly.
        old_timestamp = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
        store.conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
            (old_timestamp, stale_id),
        )
        store.conn.commit()

        cutoff = datetime.now(timezone.utc) - timedelta(minutes=5)
        stale = store.list_conversations_older_than(cutoff)

        assert [r.conversation_id for r in stale] == [stale_id]
        assert isinstance(stale[0], ConversationRecord)


def test_list_messages_limit_returns_last_n_in_order(tmp_path: Path):
    with ConversationStore(tmp_path / "conversation.db") as store:
        conversation_id = store.get_or_create_conversation("owner", "web", "chat-1")
        for i in range(5):
            store.add_message(conversation_id, "user", f"msg-{i}", "web")

        capped = store.list_messages(conversation_id, limit=2)

        assert [m.content for m in capped] == ["msg-3", "msg-4"]

        full = store.list_messages(conversation_id)
        assert [m.content for m in full] == [f"msg-{i}" for i in range(5)]
