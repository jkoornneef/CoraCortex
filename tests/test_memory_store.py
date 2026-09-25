"""Tests for the shared structured/freeform memory store."""

from pathlib import Path

from src.stores.memory_store import MemoryStore


def _store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(tmp_path / "memory.json", tmp_path / "memory.md")


class TestDirectGetSet:
    """Code can read/write individual keys with no LLM involved."""

    def test_get_missing_key_returns_default(self, tmp_path):
        store = _store(tmp_path)
        assert store.get("name") is None
        assert store.get("name", "unknown") == "unknown"

    def test_set_then_get_round_trips(self, tmp_path):
        store = _store(tmp_path)
        store.set("agent_name", "Cora")
        assert store.get("agent_name") == "Cora"

    def test_set_persists_across_new_instance(self, tmp_path):
        store = _store(tmp_path)
        store.set("agent_name", "Cora")

        reloaded = _store(tmp_path)
        assert reloaded.get("agent_name") == "Cora"

    def test_set_only_touches_the_given_key(self, tmp_path):
        store = _store(tmp_path)
        store.set("agent_name", "Cora")
        store.set("name", "Jim")

        assert store.snapshot() == {"agent_name": "Cora", "name": "Jim"}


class TestApplyLlmReplyMerges:
    """apply_llm_reply merges structured keys; it never wholesale-replaces."""

    def test_merge_preserves_existing_keys_not_mentioned(self, tmp_path):
        store = _store(tmp_path)
        store.set("agent_name", "Cora")

        reply = (
            "```json\n"
            '{"name": "Jim"}\n'
            "```\n"
            "---\n"
            "Jim mentioned he likes hiking.\n"
        )
        changed = store.apply_llm_reply(reply)

        assert changed is True
        assert store.snapshot() == {"agent_name": "Cora", "name": "Jim"}
        assert "hiking" in store.freeform()

    def test_merge_overwrites_a_key_that_is_mentioned(self, tmp_path):
        store = _store(tmp_path)
        store.set("name", "Jim")

        reply = '```json\n{"name": "James"}\n```\n---\n'
        store.apply_llm_reply(reply)

        assert store.get("name") == "James"

    def test_missing_delimiter_leaves_memory_unchanged(self, tmp_path):
        store = _store(tmp_path)
        store.set("name", "Jim")

        changed = store.apply_llm_reply('```json\n{"name": "James"}\n```')

        assert changed is False
        assert store.get("name") == "Jim"

    def test_invalid_json_leaves_structured_memory_unchanged(self, tmp_path):
        store = _store(tmp_path)
        store.set("name", "Jim")

        changed = store.apply_llm_reply("```json\nnot json\n```\n---\nsome notes")

        assert store.get("name") == "Jim"
        # Freeform notes still update even when the JSON block is invalid.
        assert changed is True
        assert "some notes" in store.freeform()


class TestContextBlock:
    def test_context_block_includes_both_parts(self, tmp_path):
        store = _store(tmp_path)
        store.set("name", "Jim")
        store.apply_llm_reply("```json\n{}\n```\n---\nLikes hiking.")

        block = store.context_block()

        assert '"name": "Jim"' in block
        assert "Likes hiking." in block
