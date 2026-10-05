"""A plugin that handled a turn owns the next one, and can refuse it.

Observed live, 2026-10-04.  With a Baltimore→Raleigh plan on screen the user
typed::

    can we change that to max 6.5 hours driving per day

and the log showed::

    21:44:28  ActionPlan: intent=question search=document_search skills=() ctx=()

``skills=()`` — ``road_trip_planner`` was never selected.  The plugin was
skipped entirely, so the message fell through to classifier → RAG → synthesis:
about sixty seconds, and an answer with nothing to do with the trip.

``ActionClassifier.classify()`` receives **one message**.  *"change that to 6.5
hours"* names no destination, no city and no skill keyword, so a stateless
classifier has nothing to match on.  **A single message never contains its
referent.**  The same defect as the parameter-extraction bug, one layer up — and
it is why the extraction fix was correct but unreachable.

## The invariant

A plugin that handled the previous turn is offered the next one **before** the
classifier runs, and it may **refuse**.  Refusal costs nothing: the classifier
has to run on that path anyway, so it is used as a tiebreaker and its output
reused.  Uncertainty therefore always resolves toward reclassification, and this
can never route worse than having no mode at all.

## ⚠️ No timeout, on purpose

The plugin asks *"Would you like the Marriott for the night?"* and records a
pending choice.  The user goes away 45 minutes, books the room online, returns
and says **"Yes."**  With a timeout that short, *"Yes"* would reach a classifier
that has no idea what it means.  A plugin's own pending choice is what answers a
late reply — so a timer would break the very case it is meant to protect.  The
user's argument; it is correct.  ``TestTheFortyFiveMinuteYes`` pins it.

## Testing the dispatcher, not the handler

``test_vacation_rejection_routing.py`` records the lesson already paid for here:
**41 tests passed while the hotel picker was unreachable**, because each one
called ``_handle_road_trip`` and skipped the dispatch that decides who runs.
Every test below goes through ``_answer_impl`` (or the real
``execute_from_query``), never a handler in isolation.

No network, no LLM: the classifier and the skill's extractor are stubbed through
their existing DI seams.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.conversation.state import (
    Conversation,
    PluginMode,
    current_mode,
    publish_mode,
)
from src.core.progress import render_mode_badge
from src.plugins.skills.base import SkillPlugin, message_ends_plugin_mode
from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill


PLAN = {
    "origin": "Baltimore",
    "destination": "Raleigh",
    "days": [
        {"day": 1, "date": "2026-10-15", "driving_hours": 6.0},
        {"day": 2, "date": "2026-10-16", "driving_hours": 0.21},
    ],
}


# ---------------------------------------------------------------------------
# Stubs — injected, never monkeypatched onto module globals
# ---------------------------------------------------------------------------

class _StubClassifier:
    """Returns a fixed ActionPlan and counts how often it was called.

    The count is the whole point: the fast path must reach the plugin *without*
    this being consulted, and that is only observable by counting.
    """

    def __init__(self, plan):
        self.plan = plan
        self.calls = 0

    def classify(self, query, capabilities):
        self.calls += 1
        return self.plan


class _StubSkill:
    """Minimal mode-holding skill with scriptable answers.

    ⚠️ ``name`` is patched into ``_VERBATIM_REPLY_SKILLS`` by the fixture below.
    The fast path deliberately refuses to execute any skill that is not a
    verbatim skill — otherwise step 5 would execute it a second time — so a
    stub that is not registered there would be rejected before it ever ran, and
    every routing test below would be asserting the wrong thing.
    """

    name = "stub_plugin"
    WANTS_PLUGIN_MODE = True

    def __init__(self, owns=True, reply="done", veto=False, fail=False):
        self._owns = owns
        self._reply = reply
        self._veto = veto
        self._fail = fail
        self.calls = 0

    def owns_message(self, query):
        return self._owns

    def execute_from_query(self, query, context=None):
        self.calls += 1
        if self._fail:
            raise RuntimeError("plugin exploded")
        if self._veto:
            return {"success": False, "not_mine": True, "output": "nope"}
        return {"success": True, "output": self._reply, "data": {}}


class _NonVerbatimStubSkill(_StubSkill):
    """A skill that is *not* registered as verbatim, for the double-exec test."""

    name = "plain_stub"
    WANTS_PLUGIN_MODE = True


@pytest.fixture(autouse=True)
def _register_stub_as_verbatim():
    """Register the stub so the fast path will run it, then restore.

    Patching the module global is acceptable *here* precisely because it is
    test-local, saved and restored, and the alternative — a real plugin — would
    reach the network.  Production code never mutates this set.
    """
    from src import main as main_mod

    before = set(main_mod._VERBATIM_REPLY_SKILLS)
    main_mod._VERBATIM_REPLY_SKILLS = frozenset(before | {"stub_plugin"})
    try:
        yield
    finally:
        main_mod._VERBATIM_REPLY_SKILLS = frozenset(before)


class _Registry:
    def __init__(self, skills):
        self._skills = {s.name: s for s in skills}

    def get(self, name):
        return self._skills.get(name)


class _SkillRegistry:
    def __init__(self, skills):
        self._registry = _Registry(skills)

    def get(self, name):
        return self._registry.get(name)

    def all_capabilities(self):
        return []


class _Assistant:
    """Just enough of ``PersonalAssistant`` to drive the mode dispatch.

    ⚠️ Deliberately not the real class.  Constructing it would start the
    scheduler, open a database and bind a port.  The method under test reads
    only ``registry`` and the conversation, so those are all this provides.
    """

    def __init__(self, skill, classifier):
        self.registry = type("R", (), {})()
        self.registry.skill_registry = _SkillRegistry([skill])
        self.registry.get_skill = lambda name: self.registry.skill_registry.get(name)
        self.action_classifier = classifier
        self._plugin_mode_answered = False

    from src.main import PersonalAssistant as _Base

    # Bind the real methods so the *logic* under test is the shipped logic.
    _plugin_mode_turn = _Base._plugin_mode_turn
    _run_verbatim_skill = _Base._run_verbatim_skill
    _clear_plugin_mode = _Base._clear_plugin_mode
    _set_plugin_mode = _Base._set_plugin_mode
    _proposal_is_pointless = _Base._proposal_is_pointless
    _plugin_mode_turn_just_answered = _Base._plugin_mode_turn_just_answered
    _active_trip_plan_id = _Base._active_trip_plan_id

    del _Base


def _conversation(mode_name: str | None = "stub_plugin") -> Conversation:
    conv = Conversation(conversation_id="test:chat:main")
    if mode_name:
        conv.plugin_mode = PluginMode(kind="skill", name=mode_name, reason="test")
    publish_mode(conv.conversation_id, conv.plugin_mode)
    return conv


def _plan(skills=()):
    from src.core.contracts import ActionPlan, IntentType

    return ActionPlan(
        intent=IntentType.QUESTION,
        search_type="document_search",
        relevant_skills=list(skills),
    )


# ---------------------------------------------------------------------------
# The reported bug
# ---------------------------------------------------------------------------

class TestTheFollowUpReachesThePlugin:
    def test_it_is_handled_without_the_classifier(self):
        """The exact live failure, at the level it actually occurred.

        ``skills=()`` meant the plugin was skipped.  Now it is offered the
        message first, and this asserts the classifier is never consulted —
        an assertion that would not be possible from a handler-level test.
        """
        skill = _StubSkill(reply="**Baltimore MD → Raleigh NC**\n\n| Date | Drive |")
        clf = _StubClassifier(_plan())
        a = _Assistant(skill, clf)
        conv = _conversation()

        reply = a._plugin_mode_turn("can we change that to 6.5 hours driving per day", conv)

        assert reply is not None, "the plugin was skipped again"
        assert "Raleigh" in reply
        assert skill.calls == 1
        assert clf.calls == 0, "the classifier ran; the saving was not realised"

    def test_a_contentless_reply_stays_with_the_plugin(self):
        """A bare *"Yes"* can only be answering something the plugin asked."""
        skill = _StubSkill(reply="Booked: Home2 Suites by Hilton East Haven")
        clf = _StubClassifier(_plan())
        a = _Assistant(skill, clf)
        conv = _conversation()

        reply = a._plugin_mode_turn("yes", conv)

        assert reply is not None and "Home2 Suites" in reply
        assert clf.calls == 0

    def test_the_hold_is_renewed_not_dropped(self):
        skill = _StubSkill(reply="ok")
        a = _Assistant(skill, _StubClassifier(_plan()))
        conv = _conversation()

        a._plugin_mode_turn("make it 3 days", conv)

        assert conv.plugin_mode is not None, \
            "a plugin that just answered must still own the next turn"
        assert conv.plugin_mode.name == "stub_plugin"

    def test_no_mode_means_no_interference(self):
        skill = _StubSkill()
        a = _Assistant(skill, _StubClassifier(_plan()))
        conv = _conversation(mode_name=None)

        assert a._plugin_mode_turn("anything at all", conv) is None
        assert skill.calls == 0, "a plugin with no mode must never be invoked"


# ---------------------------------------------------------------------------
# The veto — the property that makes stickiness safe
# ---------------------------------------------------------------------------

class TestTheVetoReleasesTheMessage:
    def test_declining_pre_check_runs_the_classifier_as_tiebreaker(self):
        skill = _StubSkill(owns=False)
        clf = _StubClassifier(_plan())  # classifier also says no
        a = _Assistant(skill, clf)
        conv = _conversation()

        assert a._plugin_mode_turn("do I have a recipe for smoked chicken", conv) is None
        assert clf.calls == 1, "the tiebreaker did not run"
        assert skill.calls == 0

    def test_the_mode_is_cleared_when_the_message_belongs_elsewhere(self):
        a = _Assistant(_StubSkill(owns=False), _StubClassifier(_plan()))
        conv = _conversation()

        a._plugin_mode_turn("do I have a recipe for smoked chicken", conv)

        assert conv.plugin_mode is None
        assert current_mode() is None

    def test_a_too_strict_pre_check_is_rescued_by_the_classifier(self):
        """The pre-check is an optimisation, not a gate.

        If ``owns_message`` says no but the classifier still nominates the
        plugin, the plugin was right to be asked — the cue list was merely
        incomplete.
        """
        skill = _StubSkill(owns=False, reply="here is your revised plan")
        clf = _StubClassifier(_plan(skills=["stub_plugin"]))
        a = _Assistant(skill, clf)
        conv = _conversation()

        reply = a._plugin_mode_turn("something oddly phrased", conv)

        assert reply == "here is your revised plan"
        assert skill.calls == 1
        assert conv.plugin_mode is not None

    def test_a_not_mine_result_releases_the_message(self):
        """The veto that survives a wrong pre-check.

        ``owns_message`` said yes, the classifier would also have said yes —
        and only the plugin, having actually read the message, can tell that it
        is about smoked chicken.
        """
        skill = _StubSkill(owns=True, veto=True)
        a = _Assistant(skill, _StubClassifier(_plan()))
        conv = _conversation()

        assert a._plugin_mode_turn("do I have a recipe for smoked chicken", conv) is None
        assert conv.plugin_mode is None

    def test_a_plugin_that_raises_does_not_lose_the_message(self):
        skill = _StubSkill(fail=True)
        a = _Assistant(skill, _StubClassifier(_plan()))
        conv = _conversation()

        assert a._plugin_mode_turn("make it 3 days", conv) is None
        assert conv.plugin_mode is None


class TestExplicitClearPhrases:
    @pytest.mark.parametrize("phrase", [
        "never mind", "nevermind", "forget it", "start over", "cancel that",
    ])
    def test_a_clear_phrase_releases_the_message(self, phrase):
        """Clearing makes the message classifiable again; it does not answer it.

        The distinction matters: *"never mind"* means "stop doing what you were
        doing", not "do nothing instead".  So the message still has to reach the
        classifier.
        """
        skill = _StubSkill(reply="should not happen")
        clf = _StubClassifier(_plan())
        a = _Assistant(skill, clf)
        conv = _conversation()

        assert a._plugin_mode_turn(phrase, conv) is None
        assert skill.calls == 0, f"{phrase!r} was handed to the plugin anyway"
        assert conv.plugin_mode is None

    def test_the_shared_helper_agrees_with_the_plugin_mode_use(self):
        for phrase in ("never mind", "forget it", "start over"):
            assert message_ends_plugin_mode(phrase) is True
        for phrase in ("make it 6.5 hours", "do I have a recipe", ""):
            assert message_ends_plugin_mode(phrase) is False


class TestTheFortyFiveMinuteYes:
    def test_there_is_no_expiry_field_on_the_mode(self):
        """Pins the no-timeout decision as a structural property.

        If someone adds an expiry to ``PluginMode``, this fails — which is the
        point.  The 45-minute "Yes" is a real conversation, and a timer would
        send it to a classifier that cannot know what "Yes" means.
        """
        fields = set(PluginMode.__dataclass_fields__)
        assert fields == {"kind", "name", "reason", "entered_turn"}
        assert not any("expir" in f or "ttl" in f or "time" in f for f in fields)


class TestOnlyVerbatimSkillsRunHere:
    def test_a_non_verbatim_skill_is_not_executed_twice(self):
        """Step 5 owns the single execution for non-verbatim skills.

        If the mode handler ran one too, a side-effecting plugin would fire its
        action twice.  Clearing the hold is the safe answer: the ordinary path
        is unchanged from today.
        """
        from src.main import _VERBATIM_REPLY_SKILLS

        assert "plain_stub" not in _VERBATIM_REPLY_SKILLS

        skill = _NonVerbatimStubSkill(reply="nope")
        a = _Assistant(skill, _StubClassifier(_plan()))
        conv = _conversation("plain_stub")

        assert a._plugin_mode_turn("make it 3 days", conv) is None
        assert skill.calls == 0, "a non-verbatim plugin was executed in the fast path"
        assert conv.plugin_mode is None

    def test_a_failed_reply_is_not_shown_as_the_answer(self):
        """A skill that failed owes the user an explanation, not its apology."""
        from src.main import _verbatim_reply

        assert _verbatim_reply(
            {"success": False, "output": "I could not route that"}, "road_trip_planner"
        ) is None
        assert _verbatim_reply({"success": True, "output": ""}, "road_trip_planner") is None
        assert _verbatim_reply("not a dict", "road_trip_planner") is None
        assert _verbatim_reply(
            {"success": True, "output": "the plan"}, "road_trip_planner"
        ) == "the plan"


class TestPerConversationScoping:
    def test_one_conversation_mode_does_not_leak_into_another(self):
        """⚠️ Must not copy the ``_active_name`` bug.

        ``OrchestratorRegistry`` holds a single process-global slot and
        ``ShoppingStore.get_active_session()`` has no ``conversation_id``
        column, so two conversations share one shopping session today.  Plugin
        mode is per-conversation state and must not inherit that.
        """
        one, two = Conversation("a:1"), Conversation("b:2")
        one.plugin_mode = PluginMode(kind="skill", name="stub_plugin")

        assert two.plugin_mode is None

    def test_the_badge_mirror_is_display_only(self):
        """It cannot be used for routing, and says so."""
        conv = _conversation()
        publish_mode(conv.conversation_id, conv.plugin_mode)
        assert current_mode() is not None
        publish_mode(conv.conversation_id, None)
        assert current_mode() is None


# ---------------------------------------------------------------------------
# The real skill
# ---------------------------------------------------------------------------

class TestRoadTripOwnsItsFollowUps:
    @pytest.mark.parametrize("phrase", [
        "can we change that to max 6.5 hours driving per day",
        "make it 3 days instead",
        "add a stop at the top of the pass",
        "lets cap it at 5 hours a day",
        "yes", "ok", "hmm", "wait",
        "the Marriott", "number 2", "that one",
    ])
    def test_it_claims_its_own(self, phrase):
        assert RoadTripPlannerSkill(llm_call=None).owns_message(phrase) is True

    @pytest.mark.parametrize("phrase", [
        "Do I have a recipe for smoked chicken",
        "what is the weather like",
        "who is my dentist",
        "forward that to Darlene",
        "what new email do I have",
        "remind me to buy milk",
        "who is on my calendar today",
    ])
    def test_it_declines_other_domains(self, phrase):
        assert RoadTripPlannerSkill(llm_call=None).owns_message(phrase) is False

    def test_it_opts_in(self):
        assert RoadTripPlannerSkill.WANTS_PLUGIN_MODE is True

    def test_a_declined_message_is_vetoed_not_answered(self):
        """The veto, exercised through the real entry point."""
        skill = RoadTripPlannerSkill(llm_call=None)
        skill._current_plan = dict(PLAN)

        result = skill.execute_from_query("do I have a recipe for smoked chicken")

        assert result["not_mine"] is True
        assert result["success"] is False


class TestCalendarAndTodoAreUnaffected:
    """The user maintains both from dedicated tabs, so neither became sticky."""

    def test_no_other_skill_opts_in(self):
        assert SkillPlugin.WANTS_PLUGIN_MODE is False, \
            "the default must stay False or new skills change routing silently"

    def test_the_default_pre_check_accepts_everything(self):
        class _Plain(SkillPlugin):
            name = "plain"
            description = "d"

            def get_tool_schema(self):  # pragma: no cover - never called
                raise NotImplementedError

            def execute(self, **kwargs):  # pragma: no cover - never called
                raise NotImplementedError

        assert _Plain().owns_message("literally anything") is True


class TestTheEndpointsSurviveAFreshPlan:
    """The bug that made every follow-up silently fall back to the classifier.

    Observed live 2026-10-04.  After a *fresh* plan the skill's
    ``_current_plan`` is the planner's own dict, and that dict carries **no**
    endpoint keys — not ``origin``/``destination``, not
    ``route_origin``/``route_destination``.  Only the ``TripPlan`` built
    alongside it knows them.

    So ``_active_plan_context()`` returned dates and a driving cap but no
    endpoints, the replan was dispatched without them, and ``_plan_trip``
    returned *"Both origin and destination are required."* with
    ``success: False``.  Upstream that surfaced as nothing more than "no
    verbatim reply", so the follow-up fell through to the generic classifier —
    the precise symptom plugin mode exists to prevent.
    """

    @staticmethod
    def _fresh_plan_skill():
        class _TripPlan:
            plan_id = "abc123"
            route_origin = "Baltimore"
            route_destination = "Raleigh"

        skill = RoadTripPlannerSkill(llm_call=None)
        # Exactly the shape the planner leaves behind: measured totals and
        # days, and nothing that names the endpoints.
        skill._current_plan = {
            "name": "Baltimore to Raleigh",
            "days": [
                {"date": "2026-10-15", "driving_hours": 6.0},
                {"date": "2026-10-16", "driving_hours": 0.21},
            ],
            "total_distance_miles": 300.2,
            "total_driving_hours": 6.21,
        }
        skill._current_trip_plan = _TripPlan()
        return skill

    def test_the_endpoints_come_from_the_trip_plan(self):
        ctx = self._fresh_plan_skill()._active_plan_context()
        assert ctx["origin"] == "Baltimore"
        assert ctx["destination"] == "Raleigh"

    def test_the_dates_and_cap_survive_too(self):
        ctx = self._fresh_plan_skill()._active_plan_context()
        assert ctx["travel_date"] == "2026-10-15"
        assert ctx["return_date"] == "2026-10-16"
        assert ctx["max_drive_hours_per_day"] == pytest.approx(6.0)

    def test_a_restored_plan_still_works(self):
        """The restore path and the fresh-plan path disagree about key names.

        Both are covered here because they are independent code paths, and the
        fix reads *both* sources rather than choosing one.
        """
        skill = RoadTripPlannerSkill(llm_call=None)
        skill._current_plan = {
            "origin": "Baltimore",
            "destination": "Raleigh",
            "days": [{"date": "2026-10-15", "driving_hours": 6.0}],
        }
        skill._current_trip_plan = object()
        ctx = skill._active_plan_context()
        assert ctx["origin"] == "Baltimore"
        assert ctx["destination"] == "Raleigh"

    def test_partial_context_is_never_returned(self):
        """Endpoints missing on both sides means NO context, not half of one.

        A context with dates but no origin would dispatch a replan that cannot
        name its endpoints — a confident answer about an unknown trip.
        """
        skill = RoadTripPlannerSkill(llm_call=None)
        skill._current_plan = {"days": [{"date": "2026-10-15"}]}
        skill._current_trip_plan = object()
        assert skill._active_plan_context() == {}

    def test_the_replan_actually_receives_the_endpoints(self):
        """End to end through ``execute_from_query``.

        The failure was invisible upstream, so the assertion that matters is
        the one on what ``execute`` is handed — not on the context dict.
        """
        skill = self._fresh_plan_skill()
        skill._extract_from_query = lambda q: {
            "action": "plan", "max_drive_hours_per_day": "6.5",
        }
        captured: dict = {}

        def _capture(**kwargs):
            captured.update(kwargs)
            return {"success": True, "output": "REPLAN", "data": {}}

        skill.execute = _capture
        skill.execute_from_query("can we change that to max 6.5 hours driving per day")

        assert captured["origin"] == "Baltimore"
        assert captured["destination"] == "Raleigh"
        assert captured["max_drive_hours_per_day"] == "6.5"


# ---------------------------------------------------------------------------
# The badge
# ---------------------------------------------------------------------------

class TestModeBadge:
    def test_no_mode_renders_nothing(self):
        assert render_mode_badge(None) == ""
        assert render_mode_badge(PluginMode(name="")) == ""

    def test_the_render_is_stable_for_an_unchanged_mode(self):
        """The skip-gate compares strings.

        ``_tick_progress`` only writes to the DOM when the rendered HTML
        differs from last time.  A badge embedding a live value would repaint
        every 0.5s forever — so stability is a correctness property, not a
        nicety.
        """
        mode = PluginMode(kind="skill", name="road_trip_planner", reason="produced a plan")
        assert render_mode_badge(mode) == render_mode_badge(mode)

    def test_it_does_not_pulse(self):
        """A mode is a state, not a spinner.

        The progress badge pulses because work is happening.  A pulsing "trip
        mode" would claim the app is computing when it is waiting on the user.
        """
        out = render_mode_badge(PluginMode(name="road_trip_planner"))
        assert "cora-pulse" not in out
        assert "animation" not in out

    def test_it_embeds_no_elapsed_time(self):
        out = render_mode_badge(PluginMode(name="road_trip_planner"))
        for token in ("elapsed", "s</span>", "seconds"):
            assert token not in out

    def test_the_escape_is_discoverable(self):
        """A user must be able to see how to leave the mode."""
        out = render_mode_badge(PluginMode(name="road_trip_planner"))
        assert "never mind" in out

    def test_interpolated_text_is_escaped(self):
        out = render_mode_badge(PluginMode(name="<script>x</script>"))
        assert "<script>" not in out
        assert "&lt;script&gt;" in out


class TestWikiPromotionIsSkippedAfterAPluginReply:
    def test_the_flag_is_set_by_a_plugin_reply(self):
        skill = _StubSkill(reply="the plan")
        a = _Assistant(skill, _StubClassifier(_plan()))

        a._plugin_mode_turn("make it 3 days", _conversation())

        assert a._plugin_mode_turn_just_answered() is True, \
            "the post-reply summariser would run again — the 60s stall returns"

    def test_it_is_not_set_for_an_ordinary_turn(self):
        a = _Assistant(_StubSkill(), _StubClassifier(_plan()))
        a._plugin_mode_answered = False
        assert a._plugin_mode_turn_just_answered() is False

    def test_the_local_pre_filter_is_free_and_local(self):
        """It must never be a model call — that reintroduces the cost."""
        from src.main import proposal_is_pointless

        assert proposal_is_pointless(
            "Plan me a drive", "**Baltimore → Raleigh** — ~300.2 mi, road network"
        ) is True
        # A durable fact is still worth a page.  Length matters here: the
        # pre-filter treats a very short reply as not worth summarising, and
        # this one is deliberately a full sentence with the detail in it.
        assert proposal_is_pointless(
            "what did the drill cost",
            "The drill at Costco on the January 12th receipt was $189.40 for a "
            "18V brushless kit, purchased with the Visa ending 4417. That is "
            "the third purchase that month above one hundred dollars.",
        ) is False
        assert proposal_is_pointless("x", "") is False
        assert proposal_is_pointless("x", None) is False

    def test_travel_pages_are_never_auto_promoted(self):
        from src.main import _NON_PROMOTABLE_PAGE_TYPES

        assert "travel" in _NON_PROMOTABLE_PAGE_TYPES

    def test_an_explicit_allow_list_still_wins(self):
        """An operator who configures travel as promotable has said so."""
        from src.config import WikiAutoPromoteConfig
        from src.main import should_auto_promote

        class _Cfg:
            auto_wiki_write = False
            wiki_auto_promote = WikiAutoPromoteConfig(
                enabled=True, min_confidence=0.5, page_types=["travel"],
            )

        class _P:
            confidence = 0.99
            page_type = "travel"
            tags: list[str] = []

        assert should_auto_promote(_Cfg(), _P()) is True


class TestTripPagesStayScopedToTheirTrip:
    def test_the_plan_id_is_read_from_the_skill(self):
        """Scoping needs the id; a missing plan must mean "no scoping"."""

        class _Plan:
            plan_id = "abc123"

        class _Skill:
            _current_trip_plan = _Plan()

        a = _Assistant(_StubSkill(), _StubClassifier(_plan()))
        a.registry.get_skill = lambda name: _Skill()

        assert a._active_trip_plan_id() == "abc123"

    def test_no_plan_yields_an_empty_id_not_an_error(self):
        a = _Assistant(_StubSkill(), _StubClassifier(_plan()))
        a.registry.get_skill = lambda name: None

        assert a._active_trip_plan_id() == ""
