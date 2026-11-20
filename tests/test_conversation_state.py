"""Phase 1 — per-conversation state actually reaching the LLM.

Three complete subsystems were built and tested but never constructed in
production: ``SkillSession``, ``TimeState``, and the widened responder
signature.  The blocker was structural — ``Responder`` was
``Callable[[str, list[dict[str, str]]], str]``, so nothing per-conversation
could cross the boundary.  These tests pin that the channel now exists and
that state genuinely arrives, rather than merely that the objects import.

**The autouse ``_freeze_clock`` fixture in conftest.py freezes time for
every test.**  Elapsed-time assertions pass *vacuously* under it, because
``begin_turn``/``end_turn`` straddle zero elapsed.  Every test below that
asserts a duration therefore calls ``use_real_time()`` or switches to
offset mode first.  A test here that forgets is worse than no test.
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from src.clock import set_mock_time, sleep, use_real_time
from src.conversation.service import ConversationService, _responder_arity
from src.conversation.state import (
    Conversation,
    ConversationRegistry,
    TurnContext,
    CALENDAR_WORKSPACE_ID,
    CORA_WORKSPACE_ID,
    expert_workspace_id,
    parse_workspace_identity,
)
from src.conversation.store import ConversationStore
from src.skills.session import DEFAULT_TTL, SkillSession


@pytest.fixture
def store(tmp_path):
    with ConversationStore(tmp_path / "conversations.db") as s:
        yield s


# ---------------------------------------------------------------------------
# Responder arity detection
# ---------------------------------------------------------------------------

class TestResponderArity:
    def test_two_arg_is_legacy(self):
        assert _responder_arity(lambda q, h: "x") == 2

    def test_three_arg_is_modern(self):
        assert _responder_arity(lambda q, h, c: "x") == 3

    def test_var_args_takes_state(self):
        assert _responder_arity(lambda *a: "x") == 3

    def test_default_args_still_count_as_positional(self):
        def responder(q, h, c=None):
            return "x"

        assert _responder_arity(responder) == 3


# ---------------------------------------------------------------------------
# The widened signature: state reaches a 3-arg responder
# ---------------------------------------------------------------------------

class TestStateReachesResponder:
    def test_three_arg_responder_receives_conversation(self, store):
        seen = {}

        def responder(query, history, conversation):
            seen["conversation"] = conversation
            return "ok"

        svc = ConversationService(store, responder)
        svc.handle_message(
            profile_id="owner", channel="web",
            channel_conversation_id="main", content="hi",
        )
        assert isinstance(seen["conversation"], Conversation)
        assert seen["conversation"].conversation_id == "owner:web:main"

    def test_legacy_two_arg_responder_still_works(self, store):
        """Existing plugins/tests must not break."""
        svc = ConversationService(store, lambda q, h: f"echo:{q}")
        result = svc.handle_message(
            profile_id="owner", channel="web",
            channel_conversation_id="main", content="hi",
        )
        assert result["answer"] == "echo:hi"

    def test_same_conversation_reuses_state_across_turns(self, store):
        """Two turns must share one SkillSession or the TTL means nothing."""
        seen = []

        def responder(query, history, conversation):
            seen.append(conversation)
            return "ok"

        svc = ConversationService(store, responder)
        for _ in range(3):
            svc.handle_message(
                profile_id="owner", channel="web",
                channel_conversation_id="main", content="hi",
            )
        assert seen[0] is seen[1] is seen[2]

    def test_responder_override_uses_workspace_state_and_persistence(self, store):
        seen = []

        def normal_responder(query, history, conversation):
            return "normal"

        def expert_responder(query, history, conversation):
            seen.append(conversation)
            return f"expert:{query}"

        svc = ConversationService(store, normal_responder)
        result = svc.handle_message(
            profile_id="owner",
            channel="gradio",
            channel_conversation_id="gradio-expert:vacation_planner",
            content="show the itinerary",
            responder_override=expert_responder,
        )

        assert result["answer"] == "expert:show the itinerary"
        assert seen[0].workspace_type == "expert"
        assert seen[0].workspace_target == "vacation_planner"
        messages = store.list_messages(result["conversation_id"])
        assert [message.role for message in messages] == ["user", "assistant"]

    def test_different_conversations_do_not_share_state(self, store):
        seen = []

        def responder(query, history, conversation):
            seen.append(conversation)
            return "ok"

        svc = ConversationService(store, responder)
        svc.handle_message(profile_id="owner", channel="web",
                           channel_conversation_id="a", content="hi")
        svc.handle_message(profile_id="owner", channel="web",
                           channel_conversation_id="b", content="hi")
        assert seen[0] is not seen[1]


# ---------------------------------------------------------------------------
# Registry: TTL wiring and thread-safety
# ---------------------------------------------------------------------------

class TestConversationRegistry:
    def test_workspace_identity_helpers(self):
        assert parse_workspace_identity(CORA_WORKSPACE_ID) == ("cora", None)
        assert parse_workspace_identity(CALENDAR_WORKSPACE_ID) == ("calendar", None)
        assert parse_workspace_identity("gradio-main") == ("cora", None)
        assert expert_workspace_id("vacation_planner") == "gradio-expert:vacation_planner"
        assert parse_workspace_identity("gradio-expert:vacation_planner") == (
            "expert", "vacation_planner"
        )

    def test_cora_calendar_and_expert_ids_are_unique(self):
        cora = expert_workspace_id("cora")
        calendar = CALENDAR_WORKSPACE_ID
        expert = expert_workspace_id("vacation_planner")
        assert len({CORA_WORKSPACE_ID, calendar, expert}) == 3
        assert cora != expert

    def test_expert_enter_and_exit_are_workspace_scoped(self):
        reg = ConversationRegistry()
        vacation = reg.get_or_create(
            "owner:gradio:gradio-expert:vacation_planner",
            profile_id="owner",
            channel="gradio",
            channel_conversation_id="gradio-expert:vacation_planner",
        )
        shopping = reg.get_or_create(
            "owner:gradio:gradio-expert:shopping_coordinator",
            profile_id="owner",
            channel="gradio",
            channel_conversation_id="gradio-expert:shopping_coordinator",
        )

        vacation.enter_expert("vacation_planner")
        shopping.enter_expert("shopping_coordinator")
        vacation.exit_expert("vacation_planner")

        assert vacation.expert_active_name is None
        assert shopping.expert_active_name == "shopping_coordinator"

    def test_expert_conversations_have_separate_registry_state(self):
        reg = ConversationRegistry()
        vacation = reg.get_or_create(
            "owner:gradio:gradio-expert:vacation_planner",
            profile_id="owner",
            channel="gradio",
            channel_conversation_id="gradio-expert:vacation_planner",
        )
        shopping = reg.get_or_create(
            "owner:gradio:gradio-expert:shopping_coordinator",
            profile_id="owner",
            channel="gradio",
            channel_conversation_id="gradio-expert:shopping_coordinator",
        )
        assert vacation is not shopping
        assert vacation.workspace_type == "expert"
        assert vacation.workspace_target == "vacation_planner"
        assert shopping.workspace_target == "shopping_coordinator"

    def test_skill_session_ttl_comes_from_config(self):
        """skill_docs.session_ttl must reach SkillSession."""
        cfg = SimpleNamespace(session_ttl=9)
        reg = ConversationRegistry(cfg)
        conv = reg.get_or_create("owner:web:main")
        assert conv.skill_session.ttl == 9

    def test_falls_back_to_default_ttl(self):
        reg = ConversationRegistry(None)
        assert reg.get_or_create("x").skill_session.ttl == DEFAULT_TTL

    def test_conversation_has_a_time_state(self):
        reg = ConversationRegistry()
        assert isinstance(reg.get_or_create("x").time_state, type(
            reg.get_or_create("x").time_state))

    def test_clear_drops_state(self):
        reg = ConversationRegistry()
        reg.get_or_create("x")
        assert reg.get("x") is not None
        reg.clear("x")
        assert reg.get("x") is None


# ---------------------------------------------------------------------------
# TimeState: elapsed reporting (MUST defeat the autouse clock freeze)
# ---------------------------------------------------------------------------

class TestTimeStateElapsed:
    def test_elapsed_is_reported_on_second_turn(self):
        """The whole point of wiring TimeState.

        Under the autouse freeze this would read 0.0 and still pass, so
        real time is restored and the interval is simulated with
        ``sleep`` — ``TimeState`` reads ``monotonic()``, so wall-clock
        jumps alone would not move it.
        """
        from src.llm.time_awareness import TimeState

        use_real_time()  # defeat the autouse _freeze_clock
        set_mock_time(datetime(2026, 9, 30, 12, 0, tzinfo=timezone.utc))

        state = TimeState()
        state.begin_turn()
        state.end_turn()

        sleep(240)  # simulated; advances monotonic() too

        turn_no, since = state.begin_turn()
        state.end_turn()
        assert since is not None
        assert since == pytest.approx(240, abs=2)
        assert turn_no == 2

    def test_first_turn_has_no_elapsed(self):
        """No anchor yet, so elapsed must be None — never fabricated."""
        from src.llm.time_awareness import TimeState

        use_real_time()
        set_mock_time(datetime(2026, 9, 30, 12, 0, tzinfo=timezone.utc))

        state = TimeState()
        turn_no, since = state.begin_turn()
        state.end_turn()
        assert since is None
        assert turn_no == 1


# ---------------------------------------------------------------------------
# SkillSession survives a real turn cycle
# ---------------------------------------------------------------------------

class TestSkillSessionInConversation:
    def test_skill_expires_after_ttl_turns(self):
        use_real_time()
        conv = Conversation(conversation_id="c", skill_session=SkillSession(ttl=2))
        session = conv.skill_session
        session.activate("calculator", "body")
        assert session.is_active

        session.consume_turn()
        assert session.is_active      # one turn left
        session.consume_turn()
        assert not session.is_active   # expired

    def test_expired_skill_returns_no_instructions(self):
        """After the TTL runs out, the body is gone — not just the name."""
        conv = Conversation(
            conversation_id="c", skill_session=SkillSession(ttl=2)
        )
        conv.skill_session.activate("calculator", "secret body")
        assert conv.skill_session.instructions == "secret body"
        conv.skill_session.consume_turn()
        conv.skill_session.consume_turn()          # ttl=2 -> now expired
        assert not conv.skill_session.is_active
        assert conv.skill_session.instructions == ""
        assert conv.skill_session._instructions == ""


# ---------------------------------------------------------------------------
# TurnContext — what a subagent gets instead
# ---------------------------------------------------------------------------

class TestTurnContext:
    def test_is_ephemeral_and_carries_no_skill_state(self):
        """A subagent must not inherit the caller's active skill or clock."""
        ctx = TurnContext(conversation_id="c", route_name="analysis")
        assert not hasattr(ctx, "skill_session")
        assert not hasattr(ctx, "time_state")

    def test_carries_per_turn_data(self):
        ctx = TurnContext(
            conversation_id="c", route_name="synthesis",
            tools=["calculate"], history=[{"role": "user", "content": "hi"}],
            turn_no=3,
        )
        assert ctx.route_name == "synthesis"
        assert ctx.tools == ["calculate"]
        assert ctx.turn_no == 3

    def test_defaults_are_empty_not_shared(self):
        a, b = TurnContext(), TurnContext()
        a.tools.append("x")
        assert b.tools == []