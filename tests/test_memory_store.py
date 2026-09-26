"""Tests for the shared structured/freeform memory store."""

from pathlib import Path

from src.stores.memory_store import MemoryStore, split_memory_update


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


class TestApplyStatementReply:
    """3-tier statement replies: _meta stripped, memory.md never wiped."""

    @staticmethod
    def _reply(structured: str, md: str = "") -> str:
        return f"```json\n{structured}\n```\n---\n{md}"

    def test_meta_stripped_before_merge(self, tmp_path):
        store = _store(tmp_path)
        reply = self._reply(
            '{"user_name": "Jim", "_meta": {"category": "name",'
            ' "confidence": 0.95, "wiki": null}}'
        )

        meta = store.apply_statement_reply(reply)

        assert store.snapshot() == {"user_name": "Jim"}
        assert meta == {"category": "name", "confidence": 0.95, "wiki": None}

    def test_merge_preserves_existing_keys(self, tmp_path):
        store = _store(tmp_path)
        store.set("agent_name", "Cora")

        store.apply_statement_reply(
            self._reply('{"user_name": "Jim", "_meta": {"category": "name"}}')
        )

        assert store.snapshot() == {"agent_name": "Cora", "user_name": "Jim"}

    def test_empty_markdown_does_not_wipe_notes(self, tmp_path):
        store = _store(tmp_path)
        store.apply_llm_reply("```json\n{}\n```\n---\nLikes hiking.")

        store.apply_statement_reply(
            self._reply('{"_meta": {"category": "name"}}', md="")
        )

        assert "Likes hiking." in store.freeform()

    def test_non_empty_markdown_replaces_notes(self, tmp_path):
        store = _store(tmp_path)
        store.apply_llm_reply("```json\n{}\n```\n---\nOld note.")

        store.apply_statement_reply(
            self._reply('{"_meta": {"category": "preference"}}', md="New note.")
        )

        assert store.freeform() == "New note."

    def test_missing_delimiter_returns_none_and_writes_nothing(self, tmp_path):
        store = _store(tmp_path)
        store.set("user_name", "Jim")

        meta = store.apply_statement_reply('```json\n{"user_name": "Bob"}\n```')

        assert meta is None
        assert store.get("user_name") == "Jim"

    def test_reply_without_meta_returns_empty_dict(self, tmp_path):
        """A usable reply with no _meta is NOT an error (no wiki fallback)."""
        store = _store(tmp_path)

        meta = store.apply_statement_reply(self._reply('{"user_name": "Jim"}'))

        assert meta == {}
        assert store.get("user_name") == "Jim"


class TestSplitMemoryUpdateRobustness:
    """Decorated replies (numbered sections, extra fences) still parse."""

    def test_plain_fenced_reply_parses(self):
        structured, md = split_memory_update('```json\n{"a": 1}\n```\n---\nNotes.')
        assert structured == {"a": 1}
        assert md == "Notes."

    def test_recovers_nested_object_from_numbered_reply(self):
        reply = (
            "1.\n```json\n{\"user_children\": [{\"name\": \"x\"}]}\n```\n\n"
            "2.\n```json\n---\n```\n\n"
            "3.\n```markdown\nJim likes sailing.\n```\n"
        )
        structured, md = split_memory_update(reply)
        assert structured == {"user_children": [{"name": "x"}]}
        assert md == "Jim likes sailing."

    def test_nothing_usable_returns_none_tuple(self):
        assert split_memory_update("broken reply\n---\n") == (None, None)
        assert split_memory_update("no delimiter at all") == (None, None)

    def test_quiet_suppresses_but_behaves_the_same(self):
        assert split_memory_update("no delimiter", quiet=True) == (None, None)

    def test_invalid_json_with_markdown_keeps_markdown(self):
        structured, md = split_memory_update(
            "```json\nnot json\n```\n---\nsome notes"
        )
        assert structured is None
        assert md == "some notes"
