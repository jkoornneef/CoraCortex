"""Phase 6 — structured history, tool persistence, and reconciliation.

The plan's verify criteria:

* a tool call in turn 1 is visible as context in turn 2;
* a model switch drops tool turns and keeps text turns.

Both are tested here at the store level (what gets persisted and replayed)
and at the ``llm_call`` level (what actually reaches the API), because they
can pass at one and fail at the other.
"""

from __future__ import annotations

import sqlite3

import pytest

from src.conversation.service import ConversationService
from src.conversation.store import ConversationStore, is_tool_turn
from src.llm.llm_call import _prepare_history


@pytest.fixture
def store(tmp_path):
    s = ConversationStore(tmp_path / "conversations.db")
    yield s
    s.close()


@pytest.fixture
def conversation_id(store):
    return store.get_or_create_conversation("owner", "web", "main")


# ---------------------------------------------------------------------------
# 6.2 — the schema
# ---------------------------------------------------------------------------

class TestToolHistorySchema:
    def test_tool_results_can_be_stored(self, store, conversation_id):
        """The old schema rejected every `tool` row.

        That is the whole reason tool history could not be persisted: not a
        missing feature but an active refusal.
        """
        store.add_message(
            conversation_id, "tool", "42", "tool",
            model="ollama/mistral", tool_call_id="call_1", tool_name="calculate",
        )
        rows = store.list_messages(conversation_id)
        assert rows[-1].role == "tool"
        assert rows[-1].content == "42"
        assert rows[-1].tool_call_id == "call_1"

    def test_the_model_column_is_recorded(self, store, conversation_id):
        store.add_message(conversation_id, "assistant", "hi", "assistant",
                          model="ollama/qwen3.5")
        assert store.list_messages(conversation_id)[-1].model == "ollama/qwen3.5"

    def test_an_unknown_model_is_null_not_guessed(self, store, conversation_id):
        store.add_message(conversation_id, "assistant", "hi", "assistant")
        assert store.list_messages(conversation_id)[-1].model is None

    def test_an_invalid_role_is_rejected_with_a_useful_message(self, store,
                                                               conversation_id):
        with pytest.raises(ValueError, match="Invalid message role"):
            store.add_message(conversation_id, "wizard", "hi", "test")

    def test_system_role_is_accepted(self, store, conversation_id):
        store.add_message(conversation_id, "system", "be brief", "test")
        assert store.list_messages(conversation_id)[-1].role == "system"

    def test_the_tool_calls_envelope_round_trips(self, store, conversation_id):
        envelope = [{
            "id": "call_abc",
            "type": "function",
            "function": {"name": "calculate", "arguments": '{"a":1}'},
        }]
        store.add_message(
            conversation_id, "assistant", "", "assistant",
            model="ollama/mistral", tool_calls=envelope,
        )
        restored = store.list_messages(conversation_id)[-1].to_message_dict()
        assert restored["tool_calls"][0]["id"] == "call_abc"

    def test_a_corrupt_envelope_drops_the_envelope_not_the_message(
        self, store, conversation_id
    ):
        store.add_message(
            conversation_id, "assistant", "I computed 42", "assistant",
            tool_calls="{not json",
        )
        restored = store.list_messages(conversation_id)[-1].to_message_dict()
        assert "tool_calls" not in restored
        assert restored["content"] == "I computed 42", "the text still stands"


class TestLegacyDatabaseIsRebuilt:
    def _write_legacy_db(self, path):
        conn = sqlite3.connect(str(path))
        conn.executescript(
            """
            CREATE TABLE conversations (
                conversation_id TEXT PRIMARY KEY, profile_id TEXT NOT NULL,
                channel TEXT NOT NULL, channel_conversation_id TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE TABLE messages (
                message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL, role TEXT NOT NULL,
                content TEXT NOT NULL, channel TEXT NOT NULL,
                external_id TEXT, created_at TEXT NOT NULL);
            INSERT INTO messages(conversation_id, role, content, channel,
                                 external_id, created_at)
            VALUES ('c', 'user', 'old', 'web', NULL, '2026-01-01');
            """
        )
        conn.commit()
        conn.close()

    def test_an_old_schema_is_replaced_and_says_so(self, tmp_path, caplog):
        path = tmp_path / "legacy.db"
        self._write_legacy_db(path)

        with caplog.at_level("WARNING"):
            store = ConversationStore(path)
        try:
            assert "Rebuilding the messages table" in caplog.text
            columns = {
                r["name"]
                for r in store.conn.execute("PRAGMA table_info(messages)")
            }
            assert {"model", "tool_calls", "tool_call_id"} <= columns
            assert store.list_messages("c") == []
        finally:
            store.close()

    def test_the_rebuild_happens_only_once(self, tmp_path):
        """A second startup must not drop messages written under the new schema."""
        path = tmp_path / "twice.db"
        ConversationStore(path).close()

        store = ConversationStore(path)
        try:
            cid = store.get_or_create_conversation("owner", "web", "main")
            store.add_message(cid, "user", "keep me", "web")
        finally:
            store.close()

        again = ConversationStore(path)
        try:
            cid = again.get_or_create_conversation("owner", "web", "main")
            assert [m.content for m in again.list_messages(cid)] == ["keep me"]
        finally:
            again.close()


# ---------------------------------------------------------------------------
# 6.1 — history is structured, not flattened
# ---------------------------------------------------------------------------

class TestHistoryIsStructured:
    def test_history_entries_keep_role_and_content(self, store, conversation_id):
        store.add_message(conversation_id, "user", "hello", "web")
        store.add_message(conversation_id, "assistant", "hi", "assistant",
                          model="ollama/mistral")
        dicts = store.list_message_dicts(conversation_id)
        assert [d["role"] for d in dicts] == ["user", "assistant"]
        assert [d["content"] for d in dicts] == ["hello", "hi"]

    def test_the_api_view_carries_no_private_keys(self, store, conversation_id):
        store.add_message(conversation_id, "assistant", "hi", "assistant",
                          model="ollama/mistral")
        assert "_model" not in store.list_message_dicts(conversation_id)[0]

    def test_private_keys_never_reach_the_payload(self):
        history = [
            {"role": "user", "content": "hi", "_model": "ollama/mistral"},
            {"role": "assistant", "content": "yo", "_model": "ollama/mistral"},
        ]
        prepared = _prepare_history(history, "ollama/mistral")
        assert all("_model" not in entry for entry in prepared)

    def test_empty_history_stays_empty(self):
        assert _prepare_history([], "ollama/mistral") == []
        assert _prepare_history(None, "ollama/mistral") is None

    def test_a_malformed_entry_is_dropped_not_forwarded(self):
        history = [
            {"role": "user", "content": "hi"},
            "not a dict",
        ]
        prepared = _prepare_history(history, "ollama/mistral")
        assert prepared == [{"role": "user", "content": "hi"}]


# ---------------------------------------------------------------------------
# 6.3 — reconciliation
# ---------------------------------------------------------------------------

def _tool_exchange(store, conversation_id, model):
    """Persist one user/tool exchange attributed to *model*."""
    envelope = [{
        "id": "call_1",
        "type": "function",
        "function": {"name": "calculate", "arguments": "{}"},
    }]
    store.add_message(conversation_id, "user", "what is 6 times 7", "web")
    store.add_message(
        conversation_id, "assistant", "Let me compute that.", "assistant",
        model=model, tool_calls=envelope,
    )
    store.add_message(
        conversation_id, "tool", "42", "tool",
        model=model, tool_call_id="call_1", tool_name="calculate",
    )
    store.add_message(conversation_id, "assistant", "The answer is 42.",
                      "assistant", model=model)


class TestReconciliation:
    def test_a_switch_drops_tool_turns_and_keeps_text(self, store, conversation_id):
        """The core criterion: text survives, tool protocol does not."""
        _tool_exchange(store, conversation_id, "ollama/mistral")

        switched = store.list_message_dicts(
            conversation_id, model="ollama/llama3.1",
        )

        roles = [m["role"] for m in switched]
        assert "tool" not in roles, "a tool result with no request is a protocol error"
        contents = [m["content"] for m in switched]
        assert "what is 6 times 7" in contents, "the user's turn is untouched"

    def test_the_assistants_own_words_survive_a_switch(self, store, conversation_id):
        _tool_exchange(store, conversation_id, "ollama/mistral")

        switched = store.list_message_dicts(
            conversation_id, model="ollama/llama3.1",
        )

        texts = [m["content"] for m in switched]
        assert "Let me compute that." in texts, (
            "the model said this; a model switch must not cost us the words"
        )
        assert all("tool_calls" not in m for m in switched), (
            "the envelope is what the new model cannot answer"
        )

    def test_no_switch_keeps_everything(self, store, conversation_id):
        _tool_exchange(store, conversation_id, "ollama/mistral")

        same = store.list_message_dicts(conversation_id, model="ollama/mistral")

        assert any(m["role"] == "tool" for m in same), (
            "the model that made the call can still read its result"
        )
        assert any(m.get("tool_calls") for m in same)

    def test_reconciliation_can_be_switched_off(self, store, conversation_id):
        _tool_exchange(store, conversation_id, "ollama/mistral")
        raw = store.list_message_dicts(
            conversation_id, model="ollama/llama3.1", reconcile=False,
        )
        assert any(m["role"] == "tool" for m in raw)

    def test_an_unknown_model_reconciles_nothing(self, store, conversation_id):
        """No attribution means no basis for a switch claim."""
        _tool_exchange(store, conversation_id, "ollama/mistral")
        assert store.list_message_dicts(
            conversation_id, model=None
        ) == store.list_message_dicts(conversation_id, model=None, reconcile=False)

    def test_llm_call_applies_the_same_rules(self):
        """The rules must hold on the path that actually sends the request."""
        history = [
            {"role": "user", "content": "6 times 7?", "_model": "ollama/mistral"},
            {
                "role": "assistant", "content": "Let me compute that.",
                "tool_calls": [{"id": "call_1", "function": {"name": "calculate"}}],
                "_model": "ollama/mistral",
            },
            {"role": "tool", "content": "42", "tool_call_id": "call_1",
             "_model": "ollama/mistral"},
            {"role": "assistant", "content": "The answer is 42.",
             "_model": "ollama/mistral"},
        ]

        switched = _prepare_history(history, "ollama/llama3.1")

        assert [m["role"] for m in switched] == ["user", "assistant", "assistant"]
        assert all("tool_calls" not in m for m in switched)
        assert "Let me compute that." in [m["content"] for m in switched]

    def test_llm_call_keeps_the_exchange_for_the_same_model(self):
        history = [
            {
                "role": "assistant", "content": "computing",
                "tool_calls": [{"id": "call_1", "function": {"name": "calculate"}}],
                "_model": "ollama/mistral",
            },
            {"role": "tool", "content": "42", "tool_call_id": "call_1",
             "_model": "ollama/mistral"},
        ]
        assert len(_prepare_history(history, "ollama/mistral")) == 2

    def test_is_tool_turn_covers_both_halves(self):
        assert is_tool_turn({"role": "tool", "content": "42"})
        assert is_tool_turn({"role": "assistant", "tool_calls": [{"id": "x"}]})
        assert not is_tool_turn({"role": "assistant", "content": "hi"})


# ---------------------------------------------------------------------------
# 6.4 — history_out is no longer discarded
# ---------------------------------------------------------------------------

class TestToolTurnsArePersisted:
    def test_a_reported_exchange_is_written(self, store):
        service = ConversationService(store, lambda *a: "answer")
        cid = store.get_or_create_conversation("owner", "web", "main")

        service.note_tool_exchange(
            [{"role": "tool", "content": "42", "tool_call_id": "call_1",
              "name": "calculate"}],
            "ollama/mistral",
        )
        service._persist_tool_turns(cid, "ollama/mistral")

        tool_rows = [m for m in store.list_messages(cid) if m.role == "tool"]
        assert len(tool_rows) == 1
        assert tool_rows[0].content == "42"
        assert tool_rows[0].model == "ollama/mistral"

    def test_the_assistant_envelope_is_not_duplicated(self, store, conversation_id):
        """Only tool results get rows; the text message is already stored."""
        service = ConversationService(store, lambda *a: "answer")
        service.note_tool_exchange(
            [
                {"role": "assistant", "content": "computing",
                 "tool_calls": [{"id": "c1"}]},
                {"role": "tool", "content": "42", "tool_call_id": "c1"},
                {"role": "assistant", "content": "The answer is 42."},
            ],
            "ollama/mistral",
        )
        service._persist_tool_turns(conversation_id, "ollama/mistral")

        assert len(store.list_messages(conversation_id)) == 1, "only the tool result"

    def test_the_pending_exchange_is_drained(self, store, conversation_id):
        """A stale exchange must not leak into the next turn."""
        service = ConversationService(store, lambda *a: "answer")
        service.note_tool_exchange(
            [{"role": "tool", "content": "42", "tool_call_id": "c1"}],
            "ollama/mistral",
        )
        service._persist_tool_turns(conversation_id, "ollama/mistral")
        service._persist_tool_turns(conversation_id, "ollama/mistral")

        assert len([m for m in store.list_messages(conversation_id)
                    if m.role == "tool"]) == 1

    def test_no_exchange_means_no_writes(self, store, conversation_id):
        service = ConversationService(store, lambda *a: "answer")
        service._persist_tool_turns(conversation_id, "ollama/mistral")
        assert store.list_messages(conversation_id) == []


# ---------------------------------------------------------------------------
# Attribution
# ---------------------------------------------------------------------------

class TestModelAttribution:
    def test_the_answering_model_is_recorded_by_default(self, store):
        service = ConversationService(store, lambda *a: "answer")
        service.set_answering_model("ollama/mistral")
        result = service.handle_message(
            profile_id="owner", channel="web",
            channel_conversation_id="main", content="hi",
        )
        rows = store.list_messages(result["conversation_id"])
        assert rows[-1].model == "ollama/mistral"

    def test_an_explicit_model_wins(self, store):
        service = ConversationService(store, lambda *a: "answer")
        service.set_answering_model("ollama/mistral")
        result = service.handle_message(
            profile_id="owner", channel="web", channel_conversation_id="main",
            content="hi", model="ollama/llama3.1",
        )
        rows = store.list_messages(result["conversation_id"])
        assert rows[-1].model == "ollama/llama3.1"

    def test_no_model_anywhere_is_recorded_as_null(self, store):
        service = ConversationService(store, lambda *a: "answer")
        result = service.handle_message(
            profile_id="owner", channel="web",
            channel_conversation_id="main", content="hi",
        )
        assert store.list_messages(result["conversation_id"])[-1].model is None


# ---------------------------------------------------------------------------
# End to end — the criterion the plan actually states
# ---------------------------------------------------------------------------

class TestToolCallIsVisibleNextTurn:
    def test_a_tool_result_from_turn_1_reaches_the_model_in_turn_2(self, store):
        """The whole point of persisting tool history.

        Turn 1 calls a tool and gets 42.  Turn 2 must arrive with that
        exchange already in the history the model sees — not as a
        ``"Recent conversation:"`` summary that happens to contain the
        number, but as a real ``role: tool`` message.

        The exchange is written at the tail of turn 1, the way the app does
        it: the responder reports it, ``handle_message`` drains it once the
        assistant's text is stored.
        """
        seen: list[list[dict]] = []
        cid = store.get_or_create_conversation("owner", "web", "main")

        def responder(content, history, state):
            seen.append(list(history))
            # Stand in for the generator: report this turn's tool exchange
            # the way `_answer` does, before returning.
            service.note_tool_exchange(
                [{"role": "tool", "content": "42", "tool_call_id": "call_1",
                  "name": "calculate"}],
                "ollama/mistral",
            )
            return "answer"

        service = ConversationService(store, responder)
        service.set_answering_model("ollama/mistral")

        service.handle_message(
            profile_id="owner", channel="web",
            channel_conversation_id="main", content="6 times 7?",
        )
        assert any(m.role == "tool" for m in store.list_messages(cid)), (
            "turn 1's tool result should have been persisted"
        )

        service.handle_message(
            profile_id="owner", channel="web",
            channel_conversation_id="main", content="and 6 times 8?",
        )

        second_turn = seen[-1]
        assert any(
            m.get("role") == "tool" and m.get("content") == "42"
            for m in second_turn
        ), f"the tool result was not in turn 2's history: {second_turn}"

    def test_a_switch_makes_that_turn_2_history_safe_to_send(self, store):
        """The same history, replayed to a model that cannot call tools."""
        cid = store.get_or_create_conversation("owner", "web", "main")
        _tool_exchange(store, cid, "ollama/mistral")

        service = ConversationService(store, lambda *a: "answer")
        service.set_answering_model("ollama/llama3.1")   # a different model

        seen: list[list[dict]] = []

        def responder(content, history, state):
            seen.append(list(history))
            return "answer"

        service.responder = responder
        service.handle_message(
            profile_id="owner", channel="web",
            channel_conversation_id="main", content="and 6 times 8?",
        )

        sent = _prepare_history(seen[-1], "ollama/llama3.1")
        assert all(m["role"] != "tool" for m in sent), (
            "an unanswerable tool turn must not be sent to the new model"
        )
        assert any(m["content"] == "what is 6 times 7" for m in sent), (
            "the user's own words must survive the switch"
        )

    def test_and_it_survives_the_llm_call_payload_preparation(self, store):
        """...and reaches the API with its role intact."""
        history = [{"role": "tool", "content": "42", "tool_call_id": "c1"}]
        prepared = _prepare_history(history, "ollama/mistral")
        assert prepared[0]["role"] == "tool"
        assert prepared[0]["tool_call_id"] == "c1"
        assert prepared[0]["content"] == "42"
