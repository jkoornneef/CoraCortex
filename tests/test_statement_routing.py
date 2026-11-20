"""Tests for the 3-tier personal-statement write-out (JSON → memory.md → wiki).

Tier 1 profile keys → memory.json (always on)
Tier 2 freeform notes → memory.md (always on)
Tier 3 wiki page — gated by wiki.auto_promote {enabled, min_confidence}
"""

from types import SimpleNamespace

from src.config import AppConfig
from src.conversation import ConversationService, ConversationStore
from src.main import PersonalAssistant
from src.stores.memory_store import MemoryStore
from src.wiki import WikiStore


STATEMENT = "I love sailing on weekends."
ACK = "Sailing sounds wonderful."

# Profile-only fact: structured keys written, wiki must stay null.
PROFILE_REPLY = (
    "```json\n"
    '{"user_name": "Jim", "user_pronouns": "he/him",'
    ' "_meta": {"category": "name", "confidence": 0.95, "wiki": null}}\n'
    "```\n"
    "---\n"
)

# Preference with a wiki proposal — tier 3 candidate.
PREF_REPLY = (
    "```json\n"
    '{"_meta": {"category": "preference", "confidence": 0.9,'
    ' "wiki": {"page_type": "preferences", "title": "Loves sailing",'
    ' "tags": ["sailing"]}}}\n'
    "```\n"
    "---\n"
    "- Loves sailing on weekends.\n"
)


def _assistant(
    tmp_path,
    *,
    auto_promote=True,
    min_confidence=0.7,
    reply=None,
    raise_error=False,
):
    """A bare PersonalAssistant with just the pieces the router touches."""
    assistant = object.__new__(PersonalAssistant)
    config = AppConfig()
    config.auto_wiki_write = False
    config.wiki_auto_promote.enabled = auto_promote
    config.wiki_auto_promote.min_confidence = min_confidence
    assistant.config = config
    assistant.memory_store = MemoryStore(
        tmp_path / "memory.json", tmp_path / "memory.md"
    )
    wiki = WikiStore(tmp_path / "wiki")
    wiki.initialize()
    assistant.wiki_store = wiki
    if raise_error:
        def _boom(prompt, system="", **kwargs):
            raise RuntimeError("llm down")
        assistant._orchestrator_llm_call = _boom
    else:
        assistant._orchestrator_llm_call = (
            lambda prompt, system="", **kwargs: reply
        )
    return assistant


def _pages(assistant):
    return list(assistant.wiki_store.list_all_pages())


# ---------------------------------------------------------------------------
# Tier 1 + 2: memory.json / memory.md (always on)
# ---------------------------------------------------------------------------

class TestProfileTier:
    def test_profile_fact_writes_json_only(self, tmp_path):
        a = _assistant(tmp_path, reply=PROFILE_REPLY)

        a._route_personal_fact("Hi there, my name is Jim, I'm a happy guy.", "Hello Jim.")

        assert a.memory_store.get("user_name") == "Jim"
        assert a.memory_store.get("user_pronouns") == "he/him"
        assert "_meta" not in a.memory_store.snapshot()
        assert _pages(a) == []  # profile facts never generate wiki pages

    def test_preference_writes_markdown(self, tmp_path):
        a = _assistant(tmp_path, reply=PREF_REPLY)

        a._route_personal_fact(STATEMENT, ACK)

        assert "Loves sailing on weekends." in a.memory_store.freeform()


# ---------------------------------------------------------------------------
# Tier 3: wiki page (gated by wiki.auto_promote)
# ---------------------------------------------------------------------------

class TestWikiTier:
    def test_proposal_writes_wiki_page_with_real_confidence(self, tmp_path):
        a = _assistant(tmp_path, reply=PREF_REPLY)

        a._route_personal_fact(STATEMENT, ACK)

        pages = _pages(a)
        assert len(pages) == 1
        page = pages[0]
        assert page.relative_path == "preferences/love-sailing-on-weekends.md"
        assert page.metadata["confidence"] == 0.9  # real score, not hard-coded 1.0
        assert set(page.metadata["tags"]) >= {"sailing", "personal-fact", "statement"}
        assert STATEMENT in page.content and ACK in page.content

    def test_auto_promote_off_blocks_wiki_tier_only(self, tmp_path):
        a = _assistant(tmp_path, auto_promote=False, reply=PREF_REPLY)

        a._route_personal_fact(STATEMENT, ACK)

        assert "Loves sailing" in a.memory_store.freeform()  # tiers 1+2 still run
        assert _pages(a) == []

    def test_low_confidence_blocks_wiki_tier_only(self, tmp_path):
        reply = PREF_REPLY.replace('"confidence": 0.9', '"confidence": 0.4')
        a = _assistant(tmp_path, min_confidence=0.7, reply=reply)

        a._route_personal_fact(STATEMENT, ACK)

        assert "Loves sailing" in a.memory_store.freeform()
        assert _pages(a) == []

    def test_invalid_wiki_page_type_coerced_to_preferences(self, tmp_path):
        reply = PREF_REPLY.replace(
            '"page_type": "preferences"', '"page_type": "Bad Type!"'
        )
        a = _assistant(tmp_path, reply=reply)

        a._route_personal_fact(STATEMENT, ACK)

        pages = _pages(a)
        assert len(pages) == 1
        assert pages[0].page_type == "preferences"


# ---------------------------------------------------------------------------
# Failure handling: unusable reply → legacy wiki fallback
# ---------------------------------------------------------------------------

class TestFallback:
    def test_unusable_reply_falls_back_to_wiki(self, tmp_path):
        a = _assistant(tmp_path, reply="no delimiter at all")

        a._route_personal_fact(STATEMENT, ACK)

        pages = _pages(a)
        assert len(pages) == 1  # statement is never silently dropped
        assert pages[0].metadata["confidence"] == 1.0  # legacy fallback score

    def test_extractor_failure_falls_back_to_wiki(self, tmp_path):
        a = _assistant(tmp_path, raise_error=True)

        a._route_personal_fact(STATEMENT, ACK)

        assert len(_pages(a)) == 1

    def test_usable_reply_without_meta_does_not_fall_back(self, tmp_path):
        a = _assistant(tmp_path, reply="```json\n{}\n```\n---\n")

        a._route_personal_fact(STATEMENT, ACK)

        assert _pages(a) == []


# ---------------------------------------------------------------------------
# Phase 1: Gradio chat persists through the conversation service
# ---------------------------------------------------------------------------

class TestGradioPersistence:
    def _assistant_with_store(self, tmp_path, answer):
        assistant = object.__new__(PersonalAssistant)
        store = ConversationStore(tmp_path / "conversations.db")
        assistant.conversation_service = ConversationService(store, answer)
        assistant.llm_lock = SimpleNamespace(
            claim_user_priority=lambda **kwargs: None,
            clear_user_priority=lambda: None,
        )
        return assistant, store

    def test_chat_persists_both_turns_and_passes_store_history(self, tmp_path):
        seen = {}

        def fake_answer(query, history):
            seen["history"] = history
            return f"echo:{query}"

        assistant, store = self._assistant_with_store(tmp_path, fake_answer)

        reply = assistant.chat("Hi there, my name is Jim", [])

        assert reply == "echo:Hi there, my name is Jim"
        messages = store.list_messages("owner:gradio:gradio-cora")
        assert [(m.role, m.content) for m in messages] == [
            ("user", "Hi there, my name is Jim"),
            ("assistant", "echo:Hi there, my name is Jim"),
        ]
        # _answer receives the store transcript, including the current turn
        assert seen["history"][-1] == {
            "role": "user",
            "content": "Hi there, my name is Jim",
        }
        # The ConversationStore is the single record of the transcript.
        # There is deliberately no assistant-level in-memory copy: a
        # `chat_history` list used to be appended to here and never read,
        # so it could silently disagree with what was persisted.

    def test_chat_ignores_blank_queries(self, tmp_path):
        assistant, store = self._assistant_with_store(
            tmp_path, lambda query, history: "unused"
        )

        assert assistant.chat("   ", []) == ""
        assert store.list_messages("owner:gradio:gradio-cora") == []

    def test_chat_two_turns_accumulate_one_conversation(self, tmp_path):
        assistant, store = self._assistant_with_store(
            tmp_path, lambda query, history: f"n={len(history)}"
        )

        assistant.chat("first", [])
        assistant.chat("second", [])

        messages = store.list_messages("owner:gradio:gradio-cora")
        assert [m.content for m in messages] == [
            "first", "n=1", "second", "n=3",
        ]
