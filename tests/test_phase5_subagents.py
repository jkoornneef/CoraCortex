"""Phase 5 — subagents and conversation relations.

The verify criteria from the plan are direct:

* a SIDE call's tool results never appear in the parent conversation;
* a NEW call starts a fresh clock;
* a CONTINUES call advances the shared one.

Plus the properties the relations are supposed to guarantee about skill
state and memory.  ``tests/conftest.py`` freezes the clock for every test,
and ``TimeState`` reads ``monotonic()`` (which freeze mode pins to 0.0),
so any elapsed-time assertion has to opt back into real time with
``use_real_time()`` — jumping the wall clock alone does not move
``monotonic()``.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.conversation.state import Conversation, ConversationRegistry
from src.conversation.subagent import MemoryWriter, Relation, SubagentRunner
from src.llm.modality import LLMPermissionRequest
from src.llm.time_awareness import TimeState
from src.skills.session import SkillSession


class RecordingLLMCall:
    """Stands in for ``llm_call`` and records what it was handed.

    Advances ``request.time_state`` the way the real ``llm_call`` does (via
    the ``[now: ...]`` stamping helper, which is the only place
    ``begin_turn``/``end_turn`` are called).  Without this a test asserting
    that CONTINUES advances the shared clock would pass vacuously, because
    a stub that never touches the clock can never fail to advance it.
    """

    def __init__(self, response: str = "ok") -> None:
        self.response = response
        self.calls: list[dict] = []

    def __call__(self, request: LLMPermissionRequest, **kwargs):
        time_state = getattr(request, "time_state", None)
        if time_state is not None:
            time_state.begin_turn()
            time_state.end_turn()
        skill_session = getattr(request, "skill_session", None)
        if skill_session is not None:
            skill_session.consume_turn()
        self.calls.append({"request": request, **kwargs})
        return self.response, [{"role": "assistant", "content": self.response}]


def make_runner(llm=None, **overrides) -> tuple[SubagentRunner, RecordingLLMCall]:
    llm = llm or RecordingLLMCall()
    runner = SubagentRunner(llm, **overrides)
    return runner, llm


def make_conversation() -> Conversation:
    registry = ConversationRegistry()
    return registry.get_or_create("owner:web:main")


# ---------------------------------------------------------------------------
# The relation table
# ---------------------------------------------------------------------------

class TestRelationStateSemantics:
    """Which state each relation may see."""

    def test_continues_shares_the_callers_skill_and_clock(self):
        runner, llm = make_runner()
        conv = make_conversation()
        conv.skill_session = SkillSession()
        conv.skill_session.activate("photo")
        conv.time_state.turn_no = 7

        runner.run("hi", relation=Relation.CONTINUES, conversation=conv)

        req = llm.calls[0]["request"]
        assert req.skill_session is conv.skill_session
        assert req.time_state is conv.time_state

    def test_side_gets_fresh_state_and_leaves_the_callers_alone(self):
        runner, llm = make_runner()
        conv = make_conversation()
        conv.skill_session = SkillSession()
        conv.skill_session.activate("photo")
        conv.time_state.turn_no = 7

        runner.run("explore", relation=Relation.SIDE, conversation=conv)

        req = llm.calls[0]["request"]
        assert req.skill_session is None, "SIDE must not reuse the active skill"
        assert req.time_state is not conv.time_state
        # And the caller's own state is untouched.
        assert conv.time_state.turn_no == 7
        assert conv.skill_session.active == "photo"
        assert conv.skill_session.turns_remaining == conv.skill_session.ttl

    def test_new_starts_a_fresh_clock_and_skill(self):
        runner, llm = make_runner()
        conv = make_conversation()
        conv.skill_session = SkillSession()
        conv.skill_session.activate("photo")
        conv.time_state.turn_no = 7

        runner.run("describe", relation=Relation.NEW, conversation=conv)

        req = llm.calls[0]["request"]
        assert req.skill_session is not conv.skill_session
        assert req.time_state is not conv.time_state
        assert req.skill_session.is_active is False
        assert conv.time_state.turn_no == 7, "the caller's clock is untouched"
        assert conv.skill_session.active == "photo"

    def test_continues_without_a_conversation_degrades_to_fresh(self):
        """Better to admit there is nothing to share than invent a clock."""
        runner, llm = make_runner()

        result = runner.run("hi", relation=Relation.CONTINUES, conversation=None)

        req = llm.calls[0]["request"]
        assert req.skill_session is None
        assert req.time_state is not None
        assert result.saw_elapsed is False


# ---------------------------------------------------------------------------
# The plan's explicit verify criteria
# ---------------------------------------------------------------------------

class TestClockSharing:
    def test_new_call_starts_a_fresh_clock(self):
        runner, _ = make_runner()
        conv = make_conversation()
        conv.time_state.turn_no = 3

        runner.run("x", relation=Relation.NEW, conversation=conv)
        # NEW's own state starts at zero and the parent's is unchanged.
        assert conv.time_state.turn_no == 3

    def test_continues_advances_the_shared_clock(self):
        """Opt into real time: TimeState reads monotonic(), which freeze pins to 0."""
        from src.clock import use_real_time

        use_real_time()
        runner, _ = make_runner()
        conv = make_conversation()

        runner.run("first", relation=Relation.CONTINUES, conversation=conv)
        assert conv.time_state.turn_no == 1
        runner.run("second", relation=Relation.CONTINUES, conversation=conv)
        assert conv.time_state.turn_no == 2, "the shared clock advanced twice"

    def test_side_does_not_advance_the_shared_clock(self):
        runner, _ = make_runner()
        conv = make_conversation()

        runner.run("sidework", relation=Relation.SIDE, conversation=conv)
        assert conv.time_state.turn_no == 0, "a SIDE call must not move the parent's turn"


class TestSideIsolation:
    def test_side_tool_results_never_enter_the_parent_conversation(self):
        """The core SIDE guarantee: its history is its own.

        ``history`` is returned on the result so callers *could* merge it —
        it is returned only so it can be inspected or logged.  This test
        pins that the parent's transcript object is not touched and that the
        returned history is the subagent's, not an echo of the parent's.
        """
        runner, _ = make_runner(RecordingLLMCall("side answer"))
        conv = make_conversation()
        parent_history = [{"role": "user", "content": "parent question"}]

        result = runner.run(
            "side task",
            relation=Relation.SIDE,
            conversation=conv,
            history=parent_history,
        )

        # The subagent's own reply, not the parent's transcript.
        assert result.text == "side answer"
        assert result.history == [{"role": "assistant", "content": "side answer"}]
        assert result.history != parent_history


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

class FakeMemoryStore:
    def __init__(self) -> None:
        self.data: dict = {"agent_name": "Cora"}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = value

    def snapshot(self):
        return dict(self.data)


class TestMemoryGrant:
    def test_reading_memory_is_always_allowed(self):
        store = FakeMemoryStore()
        runner, _ = make_runner(memory_reader=store)
        assert runner.read_memory("agent_name") == "Cora"

    def test_reading_without_a_store_returns_the_default(self):
        runner, _ = make_runner()
        assert runner.read_memory("agent_name", "fallback") == "fallback"

    def test_side_cannot_write_without_an_explicit_grant(self):
        runner, _ = make_runner(memory_reader=FakeMemoryStore())
        store = runner._memory_reader

        result = runner.run("side", relation=Relation.SIDE)

        assert result.write_memory("leaked", "value") is False
        assert "leaked" not in store.snapshot(), "no write reached the store"

    def test_side_writes_when_the_caller_grants_a_writer(self):
        store = FakeMemoryStore()
        runner, _ = make_runner(memory_reader=store)
        writer = MemoryWriter(store, label="test")

        result = runner.run("side", relation=Relation.SIDE, memory=writer)
        assert result.write_memory("remembered", "yes") is True
        assert store.get("remembered") == "yes"

    def test_the_runner_itself_holds_no_writer(self):
        """The grant is per-call; a runner must never carry one implicitly."""
        runner, _ = make_runner(memory_reader=FakeMemoryStore())
        assert not hasattr(runner, "_memory_writer")


# ---------------------------------------------------------------------------
# Request construction
# ---------------------------------------------------------------------------

class TestRequestConstruction:
    def test_tool_request_defaults_to_synthesis_profile(self):
        runner, llm = make_runner()
        runner.run("calculate", tools=["calculate"])
        runner.run("summarize")

        assert llm.calls[0]["request"].model_category == "synthesis"
        assert llm.calls[1]["request"].model_category == "analysis"

    def test_tools_are_declared_on_the_request(self):
        runner, llm = make_runner()
        runner.run("x", route_name="synthesis", tools=["calculate", "load_skill"])
        req = llm.calls[0]["request"]
        assert req.tools is True
        assert req.requested_tools == ["calculate", "load_skill"]
        assert req.model_category == "synthesis"

    def test_vision_flag_reaches_the_request(self):
        runner, llm = make_runner()
        runner.run("describe", route_name="vision", vision=True)
        assert llm.calls[0]["request"].vision is True

    def test_attachments_are_passed_through(self):
        runner, llm = make_runner()
        att = [{"type": "image_url", "image_url": {"url": "data:..."}}]
        runner.run("describe", route_name="vision", vision=True, attachments=att)
        assert llm.calls[0]["attachments"] == att

    def test_turn_no_is_carried_into_the_context(self):
        """The TurnContext reports the conversation it belongs to."""
        runner, _ = make_runner()
        conv = make_conversation()
        result = runner.run("x", relation=Relation.CONTINUES, conversation=conv)
        assert result.conversation_id == conv.conversation_id

    def test_a_side_turn_reports_no_conversation(self):
        """SIDE belongs to no conversation, and says so."""
        runner, _ = make_runner()
        conv = make_conversation()
        result = runner.run("x", relation=Relation.SIDE, conversation=conv)
        assert result.conversation_id == ""

    def test_saw_elapsed_reflects_whether_a_clock_was_shared(self):
        runner, _ = make_runner()
        conv = make_conversation()
        assert runner.run("a", relation=Relation.SIDE, conversation=conv).saw_elapsed is False
        assert runner.run("b", relation=Relation.CONTINUES, conversation=conv).saw_elapsed is True


# ---------------------------------------------------------------------------
# 5.3 — the two existing nested-LLM paths, remapped
# ---------------------------------------------------------------------------

class TestOrchestratorIsContinues:
    """The orchestrator answers the *same* user turn, so it shares state.

    It used to hardcode ``skill_session=None, time_state=None`` — which was
    neither CONTINUES nor NEW but an unnamed third thing, indistinguishable
    from "nobody wired this up".
    """

    def test_orchestrator_call_shares_the_conversation_clock(self):
        from src.conversation.subagent import Relation as R

        runner, llm = make_runner()
        conv = make_conversation()
        conv.skill_session.activate("travel")
        conv.time_state.turn_no = 2

        runner.run(
            '{"days": 3}',
            relation=R.CONTINUES,
            conversation=conv,
            route_name="analysis",
            tools=[],
            preserve_system=True,
        )

        req = llm.calls[0]["request"]
        assert req.time_state is conv.time_state
        assert req.skill_session is conv.skill_session
        assert req.model_category == "analysis"
        assert req.requested_tools is None, "empty tools must stay inert"

    def test_orchestrator_tools_stay_off(self):
        """Adding tools here would reactivate two-phase skill routing."""
        runner, llm = make_runner()
        conv = make_conversation()
        runner.run("x", relation=Relation.CONTINUES, conversation=conv,
                   route_name="analysis", tools=[])
        req = llm.calls[0]["request"]
        assert req.tools is False
        assert req.requested_tools is None

    def test_a_scheduled_check_in_is_side_not_continues(self):
        """A check-in is not answering a user turn and must not advance one."""
        runner, llm = make_runner()
        conv = make_conversation()
        conv.time_state.turn_no = 4

        runner.run("check in?", relation=Relation.SIDE, conversation=None,
                   route_name="analysis", tools=[])

        assert conv.time_state.turn_no == 4, "no conversation was advanced"
        assert llm.calls[0]["request"].time_state is not conv.time_state


class TestImageEnrichmentIsNew:
    """Ingesting a folder of images is not part of any user's turn."""

    def test_enrichment_runs_as_a_new_subagent(self):
        from src.ingestion.image_enrich import ImageEnrichOptions, describe_image

        runner, llm = make_runner(RecordingLLMCall("a sandy beach"))
        out = describe_image(
            b"jpeg",
            "describe this",
            options=ImageEnrichOptions(describe=True),
            subagents=runner,
        )

        assert out == "a sandy beach"
        req = llm.calls[0]["request"]
        # The ingest profile, not the chat one.  Background enrichment wants a
        # small, fast model; ``vision`` is reserved for a user asking about an
        # image in chat.
        assert req.model_category == "vision_ingest"
        assert req.vision is True
        assert req.requested_tools is None, "never hand the agent toolset to images"
        assert req.time_state is not None
        assert req.time_state.turn_no == 1, "a NEW thread, not the user's"

    def test_enrichment_never_gets_a_memory_writer(self):
        """A description of untrusted third-party content must not persist."""
        from src.ingestion.image_enrich import ImageEnrichOptions, describe_image

        store = FakeMemoryStore()
        runner, _ = make_runner(memory_reader=store)
        describe_image(
            b"jpeg",
            "describe this",
            options=ImageEnrichOptions(describe=True),
            subagents=runner,
        )
        assert store.snapshot() == {"agent_name": "Cora"}

    def test_enrichment_without_a_runner_still_routes_through_llm_call(self):
        """No runner means the bare ``llm_call`` shape — not a raw ChatAgent.

        There is exactly one production path now.  Previously an unwired
        plugin fell back to building a ``ChatAgent`` directly, which skipped
        the capability resolver, the tool policy, and time awareness; it was
        the last reader of the retired ``vision_provider``/``vision_model``
        fields.  Without either a runner or a router there is no call at all.
        """
        from src.ingestion.image_enrich import ImageEnrichOptions, describe_image
        from src.llm.modality import LLMPermissionRequest
        import src.llm.llm_call as llm_call_mod
        import src.llm.llmrequest as llmrequest

        agent = MagicMock()
        agent.run.return_value = ("raw path", None)
        original_chat = llmrequest.ChatAgent
        original_call = llm_call_mod.llm_call
        llmrequest.ChatAgent = lambda **kwargs: agent

        seen = {}

        def _fake_call(request: LLMPermissionRequest, **kwargs):
            seen["request"] = request
            return ("routed path", [])

        llm_call_mod.llm_call = _fake_call
        try:
            out = describe_image(
                b"jpeg",
                "describe this",
                options=ImageEnrichOptions(describe=True),
                model_router=MagicMock(),
            )
            # And with nothing wired, no call is made at all.
            no_router = describe_image(
                b"jpeg",
                "describe this",
                options=ImageEnrichOptions(describe=True),
            )
        finally:
            llmrequest.ChatAgent = original_chat
            llm_call_mod.llm_call = original_call

        agent.run.assert_not_called(), "the raw ChatAgent path must be unreachable"
        assert out == "routed path"
        assert seen["request"].model_category == "vision_ingest"
        assert no_router is None


# ---------------------------------------------------------------------------
# The trust boundary
# ---------------------------------------------------------------------------

class TestTrustBoundary:
    def test_the_runner_is_injected_not_imported(self):
        """No module-level singleton: construction is the grant."""
        import src.conversation.subagent as mod

        # There is no accessor that hands out a runner.
        assert not hasattr(mod, "get_subagent_runner")
        assert not hasattr(mod, "get_runner")
        assert not hasattr(mod, "_RUNNER")

    def test_the_relations_are_exhaustive(self):
        assert {r.value for r in Relation} == {"continues", "side", "new"}


# ---------------------------------------------------------------------------
# TurnContext is now actually used
# ---------------------------------------------------------------------------

class TestTurnContextIsWired:
    def test_the_runner_reuses_the_turn_context_shape(self):
        """TurnContext was dead code in Phase 1; the subagent path fills it.

        Asserted structurally rather than by patching: the runner builds a
        ``TurnContext`` and feeds ``turn.history`` to ``llm_call``, so a
        non-empty history handed in must arrive in the call.
        """
        runner, llm = make_runner()
        history = [{"role": "user", "content": "earlier"}]
        runner.run("x", history=history)

        assert llm.calls[0]["history"] == history

    def test_no_history_means_none_not_an_empty_list(self):
        """An empty list would clear the model's context; None preserves it."""
        runner, llm = make_runner()
        runner.run("x")
        assert llm.calls[0]["history"] is None
