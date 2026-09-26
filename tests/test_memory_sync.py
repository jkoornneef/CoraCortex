"""Tests for the memory-sync tick: skip-when-nothing-new + bounded retries.

The scheduler runs every ``sync_interval_minutes``; a tick with no
conversation newer than its reviewed watermark must do zero LLM calls and
report "nothing new" instead of running an empty start/end loop.
"""

from src.config import AppConfig
from src.conversation import ConversationStore
from src.main import PersonalAssistant
from src.stores.memory_store import MemoryStore
from src.stores.sync_state import SyncStateStore


VALID_REPLY = '```json\n{"user_name": "Jim"}\n```\n---\n- Likes sailing.\n'

# The exact decorated shape the local model produced in the wild (numbered
# sections, the `---` delimiter hidden inside a fence, markdown fenced too).
DECORATED_REPLY = (
    "1.\n```json\n{\"user_nickname\": \"happy\"}\n```\n\n"
    "2.\n```json\n---\n```\n\n"
    "3.\n```markdown\nJim likes sailing.\n```\n"
)


def _assistant(tmp_path, reply=VALID_REPLY):
    assistant = object.__new__(PersonalAssistant)
    assistant.config = AppConfig()
    assistant.conversation_store = ConversationStore(tmp_path / "conversations.db")
    assistant.memory_store = MemoryStore(
        tmp_path / "memory.json", tmp_path / "memory.md"
    )
    assistant.sync_state = SyncStateStore(tmp_path / "sync_state.json")
    calls: list[str] = []

    def _llm(prompt, system="", **kwargs):
        calls.append(prompt)
        return reply

    assistant._orchestrator_llm_call = _llm
    return assistant, calls


def _seed_stale_conversation(store) -> str:
    conversation_id = store.get_or_create_conversation("owner", "gradio", "gradio-main")
    store.add_message(conversation_id, "user", "Hi, my name is Jim", "gradio")
    # Force staleness regardless of the frozen test clock.
    store.conn.execute(
        "UPDATE conversations SET updated_at = ?", ("2000-01-01T00:00:00+00:00",)
    )
    store.conn.commit()
    return conversation_id


class TestNothingNewSkips:
    def test_empty_store_runs_no_llm(self, tmp_path):
        a, calls = _assistant(tmp_path)

        result = a._run_memory_sync_task({})

        assert calls == []
        assert result == {"processed": [], "updated": [], "skipped": []}

    def test_watermarked_conversation_runs_no_llm(self, tmp_path):
        a, calls = _assistant(tmp_path)
        cid = _seed_stale_conversation(a.conversation_store)
        last_id = a.conversation_store.list_messages(cid)[-1].message_id
        a.sync_state.set(f"memory_sync:{cid}", last_id)

        result = a._run_memory_sync_task({})

        assert calls == []
        assert result["processed"] == []
        assert cid in result["skipped"]

    def test_reviewed_conversation_not_reprocessed_next_tick(self, tmp_path):
        a, calls = _assistant(tmp_path)
        cid = _seed_stale_conversation(a.conversation_store)
        last_id = a.conversation_store.list_messages(cid)[-1].message_id

        first = a._run_memory_sync_task({})
        assert len(calls) == 1
        assert first["updated"] == [cid]
        assert int(a.sync_state.get(f"memory_sync:{cid}")) == last_id

        second = a._run_memory_sync_task({})
        assert len(calls) == 1  # nothing new since the last check
        assert second["processed"] == []

    def test_new_message_unblocks_review(self, tmp_path):
        a, calls = _assistant(tmp_path)
        cid = _seed_stale_conversation(a.conversation_store)
        a._run_memory_sync_task({})
        assert len(calls) == 1

        # A new message bumps the conversation past the watermark.
        store = a.conversation_store
        store.add_message(cid, "user", "I love sailing", "gradio")
        store.conn.execute(
            "UPDATE conversations SET updated_at = ?", ("2000-01-01T00:00:00+00:00",)
        )
        store.conn.commit()

        third = a._run_memory_sync_task({})
        assert len(calls) == 2
        assert third["updated"] == [cid]


class TestDecoratedReplyRecovered:
    def test_numbered_reply_lands_structured_and_markdown(self, tmp_path):
        a, calls = _assistant(tmp_path, reply=DECORATED_REPLY)
        cid = _seed_stale_conversation(a.conversation_store)

        result = a._run_memory_sync_task({})

        assert result["updated"] == [cid]
        assert a.memory_store.get("user_nickname") == "happy"
        assert a.memory_store.freeform() == "Jim likes sailing."
        assert a.sync_state.get(f"memory_sync_fail:{cid}") is None
        assert int(a.sync_state.get(f"memory_sync:{cid}")) > 0


class TestMalformedRepliesBounded:
    def test_malformed_replies_retry_then_give_up(self, tmp_path):
        a, calls = _assistant(tmp_path, reply="total garbage with no delimiter")
        cid = _seed_stale_conversation(a.conversation_store)

        for _ in range(3):
            a._run_memory_sync_task({})

        assert len(calls) == 3  # retried, not silently skipped

        # 3 strikes → watermark set, review stops until new messages arrive.
        a._run_memory_sync_task({})
        assert len(calls) == 3
        assert a.sync_state.get(f"memory_sync_fail:{cid}") is None
        assert int(a.sync_state.get(f"memory_sync:{cid}")) > 0
