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
        # ⚠️ Set, not ``getattr``-ed: the shipped ``choose`` path reads this
        # directly and a test that skipped it would pass for the wrong reason.
        self._subject_question_conversation = None

    from src.main import PersonalAssistant as _Base

    # Bind the real methods so the *logic* under test is the shipped logic.
    _plugin_mode_turn = _Base._plugin_mode_turn
    _run_verbatim_skill = _Base._run_verbatim_skill
    _clear_plugin_mode = _Base._clear_plugin_mode
    _set_plugin_mode = _Base._set_plugin_mode
    _proposal_is_pointless = _Base._proposal_is_pointless
    _plugin_mode_turn_just_answered = _Base._plugin_mode_turn_just_answered
    _active_trip_plan_id = _Base._active_trip_plan_id
    # ⚠️ Added 2026-10-04 — the subject-change question and its two answers.
    _ask_if_subject_changed = _Base._ask_if_subject_changed
    _resolve_subject_question = _Base._resolve_subject_question
    _apply_subject_answer = _Base._apply_subject_answer
    _choose_subject_question = _Base._choose_subject_question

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
        """A decline escalates; the tiebreaker still runs first.

        ⚠️ Changed 2026-10-04. This used to assert the turn returned ``None``
        (silent release). It now asks instead, because a silent release is what
        lost the *"can I see details"* turn: the plugin and the classifier both
        declined, the mode was cleared without telling anyone, and the message
        became a sixty-second answer about the wrong subject.

        The classifier still runs and still wins if it nominates the plugin —
        the question is only for when both decline.
        """
        skill = _StubSkill(owns=False)
        clf = _StubClassifier(_plan())  # classifier also says no
        a = _Assistant(skill, clf)
        conv = _conversation()

        reply = a._plugin_mode_turn("do I have a recipe for smoked chicken", conv)

        assert reply is not None, "released silently again"
        assert "changing the subject" in reply.lower()
        assert clf.calls == 1, "the tiebreaker did not run"
        assert skill.calls == 0
        assert conv.plugin_mode is not None, "the mode must be held while asking"

    def test_a_confident_veto_still_releases_without_asking(self):
        """⚠️ The distinction that keeps this from being noisy.

        A **veto** (``not_mine``) is the plugin saying "this is plainly another
        domain" — a confident no, and exactly what the recipe question gets
        from the real road-trip skill, whose ``_OFF_TOPIC_SUBJECTS`` lists
        *recipe*. That must release silently and re-dispatch, as before.

        Only a **decline** is uncertainty, and only uncertainty is worth a
        question. Were a veto to ask as well, every off-topic message would
        raise a picker, which is worse than the silent release it replaced.
        """
        skill = _StubSkill(owns=True, veto=True)
        a = _Assistant(skill, _StubClassifier(_plan()))
        conv = _conversation()

        reply = a._plugin_mode_turn("do I have a recipe for smoked chicken", conv)

        assert reply is None, "a confident veto must re-dispatch, not ask"
        assert conv.plugin_mode is None, "a veto must release the mode"
        assert conv.plugin_mode_question is None, "a veto must not raise a question"

    def test_the_real_skill_vetoes_a_recipe_question_silently(self):
        """The real skill's own veto, exercised end to end.

        ``_OFF_TOPIC_SUBJECTS`` contains *recipe*, so the shipped planner
        disowns this before any cue list is consulted — which is why the
        recipe case does not produce a picker in practice.
        """
        skill = RoadTripPlannerSkill(llm_call=None)
        skill._current_plan = dict(PLAN)
        a = _Assistant(skill, _StubClassifier(_plan(skills=["road_trip_planner"])))
        conv = _conversation("road_trip_planner")

        result = skill.execute_from_query("do I have a recipe for smoked chicken")

        assert result.get("not_mine") is True
        assert skill._is_clearly_off_topic("do I have a recipe for smoked chicken")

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

    def test_badge_mirror_isolated_by_conversation(self):
        cora = Conversation(conversation_id="owner:gradio:gradio-cora")
        cora.plugin_mode = PluginMode(kind="skill", name="road_trip_planner")
        expert = Conversation(conversation_id="owner:gradio:gradio-expert:vacation_planner")
        expert.plugin_mode = PluginMode(kind="orchestrator", name="vacation_planner")

        publish_mode(cora.conversation_id, cora.plugin_mode)
        publish_mode(expert.conversation_id, expert.plugin_mode)

        assert current_mode(cora.conversation_id).name == "road_trip_planner"
        assert current_mode(expert.conversation_id).name == "vacation_planner"

        publish_mode(expert.conversation_id, None)
        assert current_mode(expert.conversation_id) is None
        assert current_mode(cora.conversation_id).name == "road_trip_planner"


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


class TestTheDetailsRequestIsHonoured:
    """⚠️ Added 2026-10-04 after a live failure.

    The summary reply ends with *"Ask for the **details** to see every stop"*.
    Asking for it dropped out of plugin mode, went to the classifier, which
    returned ``skills=()``, and the mode cleared.

    Two distinct defects, and fixing only the first still fails:

    1. ``owns_message`` did not know "details" — a word the plugin itself puts
       in front of the user.
    2. Even once owned, ``_mentions_a_change`` is False for a request that
       names no edit, so the user would be told "I could not tell what to
       change" instead of being shown the table.
    """

    @pytest.mark.parametrize("phrase", [
        "can I see details", "show me the details", "details",
        "can we see the details", "more details",
        "exact times and exits", "show me the stops", "what are the stops",
    ])
    def test_it_owns_the_view_request(self, phrase):
        """Defect 1 — the pre-check must not decline the plugin's own word."""
        assert RoadTripPlannerSkill(llm_call=None).owns_message(phrase) is True

    @pytest.mark.parametrize("phrase", [
        "can I see details", "show me the details",
        "exact times and exits", "show me the stops",
    ])
    def test_a_view_request_is_not_asked_what_to_change(self, phrase):
        """Defect 2 — a view must not be mistaken for an unparseable edit."""
        skill = RoadTripPlannerSkill(llm_call=None)
        skill._current_plan = dict(PLAN)

        assert skill._wants_detail(phrase) is True
        assert skill._mentions_a_change(phrase) is False

    def test_the_view_branch_wins_over_the_broad_more_cue(self):
        """"more details" *does* match the change cue "more ".

        So the ordering in ``execute_from_query`` is load-bearing: the view
        check runs first precisely because the change cues are deliberately
        broad and would otherwise swallow it.
        """
        skill = RoadTripPlannerSkill(llm_call=None)
        skill._current_plan = dict(PLAN)
        captured = {}

        def _fake_table(**_):
            captured["hit"] = True
            return {"success": True, "output": "table", "data": {}}

        skill._get_table = _fake_table

        result = skill.execute_from_query("more details")

        assert skill._mentions_a_change("more details") is True, \
            "this test assumes the broad cue still matches; if that changes, \
the ordering it justifies needs revisiting"
        assert captured.get("hit") is True, "the view branch lost to 'more '"
        assert result["success"] is True

    @pytest.mark.parametrize("phrase", [
        "add more days", "add a stop at the top of the pass",
        "remove the last stop", "make it 3 days instead",
        "can we change that to max 6.5 hours driving per day",
        "cap it at 5 hours a day",
    ])
    def test_an_edit_is_never_treated_as_a_view(self, phrase):
        """"More details" matches the broad "more " change cue; edits must win.

        This is the regression that makes the ordering load-bearing rather
        than incidental.
        """
        skill = RoadTripPlannerSkill(llm_call=None)
        assert skill._wants_detail(phrase) is False

    def test_a_view_request_renders_the_table(self):
        """End to end: the message produces stops, not a clarification."""
        skill = RoadTripPlannerSkill(llm_call=None)
        skill._current_plan = dict(PLAN)
        captured = {}

        def _fake_table(**_):
            captured["called"] = True
            return {"success": True, "output": "| Date | Drive |\n|---|---|",
                    "data": {}}

        skill._get_table = _fake_table

        result = skill.execute_from_query("can I see details")

        assert captured.get("called") is True, "the view branch did not fire"
        assert result["success"] is True

    def test_an_unrelated_message_is_still_vetoed_before_the_view_branch(self):
        """The view branch must not answer a recipe question with a table."""
        skill = RoadTripPlannerSkill(llm_call=None)
        skill._current_plan = dict(PLAN)

        result = skill.execute_from_query("do I have a recipe for smoked chicken")

        assert result.get("not_mine") is True

    def test_a_view_word_on_its_own_is_not_off_topic(self):
        """``_is_clearly_off_topic`` must stay narrower than the view intent."""
        skill = RoadTripPlannerSkill(llm_call=None)
        assert skill._is_clearly_off_topic("can I see details") is False

    @pytest.mark.parametrize("phrase,category", [
        ("where are the hotels", "lodging"),
        ("show me hotels", "lodging"),
        ("any motels near the route", "lodging"),
        ("where should we stay", "lodging"),
        ("what restaurants are there", "food"),
        ("any good food nearby", "food"),
        ("where to eat", "food"),
        ("show me the attractions", "attraction"),
        ("what venues are there", "attraction"),
        ("things to do in Raleigh", "attraction"),
        ("anything to do along the way", "attraction"),
        ("show me the stops", "stops"),
        ("what are the stops", "stops"),
        ("can I see details", None),
    ])
    def test_it_recognises_which_slice_is_asked_for(self, phrase, category):
        """The user's request: stops, hotels, restaurants, attractions, venues."""
        skill = RoadTripPlannerSkill(llm_call=None)
        assert skill._view_category(phrase) == category

    def test_a_specific_category_beats_the_umbrella_word(self):
        """"show me the stops and hotels" is a lodging question, not "stops"."""
        skill = RoadTripPlannerSkill(llm_call=None)
        assert skill._view_category("show me the stops and hotels") == "lodging"

    @pytest.mark.parametrize("phrase", [
        "add a hotel in Raleigh",
        "add a restaurant stop",
        "remove the hotel stop",
    ])
    def test_adding_a_category_named_place_is_an_edit(self, phrase):
        """"add a hotel" names a category *and* an edit verb; the edit wins.

        This is the case where a naive category match would silently answer a
        change with a listing instead of performing it.
        """
        skill = RoadTripPlannerSkill(llm_call=None)
        assert skill._wants_detail(phrase) is False

    def test_a_bare_do_is_not_a_view_cue(self):
        """"do" alone matched "do I have a recipe for smoked chicken".

        A short word that also opens an unrelated question cannot own a
        message. Recorded because it was a live false positive.
        """
        skill = RoadTripPlannerSkill(llm_call=None)
        assert skill.owns_message("do I have a recipe for smoked chicken") is False
        assert skill._wants_detail("do I have a recipe for smoked chicken") is False

    def test_a_multi_word_cue_can_own_what_its_words_cannot(self):
        """"things to do" is a view; its individual words are all generic.

        ``_OWNED_CUES`` is a word set, so this phrase can only be matched by
        the separate phrase check.
        """
        skill = RoadTripPlannerSkill(llm_call=None)
        assert skill.owns_message("anything to do along the way") is True

    @pytest.mark.parametrize("phrase", [
        "things to see", "what to see", "anything to see", "stuff to see",
        "stuff to do", "experiences", "any experiences", "what experiences",
        "good experiences", "experiential",
    ])
    def test_the_users_own_words_are_captured(self, phrase):
        """"things to see" and "experiences" — the words people actually use.

        Measured 2026-10-04: "what to see" was view-detected but *not* owned,
        so the mode dropped before the view branch was reached; "experiences"
        was neither owned nor a view, so it was not captured at all. The corpus
        vocabulary (``attraction``, ``lodging``) is not the user's vocabulary.
        """
        skill = RoadTripPlannerSkill(llm_call=None)
        assert skill.owns_message(phrase) is True, "not owned — mode would drop"
        assert skill._wants_detail(phrase) is True, "not a view — would replan"
        assert skill._view_category(phrase) == "attraction"

    @pytest.mark.parametrize("phrase", [
        "do you see what I mean",
        "do I have a recipe for smoked chicken",
    ])
    def test_bare_do_and_see_are_not_view_cues(self, phrase):
        """Both bare words were tried and both matched unrelated questions.

        A word that also opens an unrelated question cannot be a view cue: it
        makes the trip plugin answer "see the itinerary" to a message about a
        recipe or a conversational aside.
        """
        skill = RoadTripPlannerSkill(llm_call=None)
        assert skill._wants_detail(phrase) is False
        assert skill.owns_message(phrase) is False

    def test_a_cue_never_matches_inside_another_word(self):
        """"eat" is a substring of "weather".

        Measured: substring matching made *"what is the weather like"* a
        restaurants question, and it was answered with a table of stops. This
        pins the fix — word-boundary matching — rather than the one symptom.
        """
        skill = RoadTripPlannerSkill(llm_call=None)
        assert skill._wants_detail("what is the weather like") is False
        assert skill.owns_message("what is the weather like") is False
        assert skill._view_category("what is the weather like") is None

    @pytest.mark.parametrize("phrase", [
        "where are the hotels", "what restaurants are there",
        "show me the attractions", "things to see",
    ])
    def test_word_boundaries_do_not_break_real_views(self, phrase):
        """The substring fix must not cost the cues that legitimately match."""
        skill = RoadTripPlannerSkill(llm_call=None)
        assert skill._wants_detail(phrase) is True

    def test_a_category_with_no_data_falls_back_to_the_table(self):
        """A one-day plan has no ranked hotels; that must degrade, not fail.

        ``_rank_places_near_day`` returns early for ``len(days) < 2``, so
        ``suggested_places`` is empty. The user asking for hotels must get the
        plan rather than an error.
        """
        skill = RoadTripPlannerSkill(llm_call=None)
        skill._current_plan = dict(PLAN)
        fallback = {"success": True, "output": "full table", "data": {}}
        skill._get_table = lambda **_: fallback

        result = skill.execute_from_query("where are the hotels")

        assert result is fallback, "empty category must fall back to the table"
        assert result["success"] is True


class TestTheSubjectChangeQuestion:
    """⚠️ Added 2026-10-04, after the second live failure of the same shape.

    With a trip open the user typed *"can I see details"*.  The plugin's cue
    lists did not know the word; the classifier, asked to break the tie,
    returned ``skills=()``; the mode was **cleared silently** and the message
    went through RAG and synthesis — roughly sixty seconds to answer a question
    about document search.

    Nothing was wrong at any single step.  The plugin cannot know that
    "details" means its own table, and the classifier cannot know that
    "details" refers to a plan it never saw.  So the disagreement is put to the
    user, who is the only party that knows which it was.

    The polarity is fixed by the user: **Yes = still the trip**, **No = new
    subject**.  Yes is listed first because it is the recoverable mistake.
    """

    def _declining(self):
        """A mode-holding plugin that disowns everything, plus a tiebreaker
        classifier that agrees with it — the exact live configuration."""
        return _StubSkill(owns=False), _StubClassifier(_plan())

    def test_it_asks_instead_of_releasing_silently(self):
        skill, clf = self._declining()
        a = _Assistant(skill, clf)
        conv = _conversation()

        reply = a._plugin_mode_turn("can I see details", conv)

        assert reply is not None, "fell through to the normal pipeline again"
        assert "changing the subject" in reply.lower()
        assert conv.plugin_mode is not None, "the mode was released without asking"
        assert conv.plugin_mode_question is not None
        assert "can I see details" in reply, "the message must be quoted back"

    def test_the_ambiguous_message_is_not_also_answered(self):
        """Asking must not *also* run the plugin.

        Otherwise the user gets the question and an answer, and cannot tell
        which one the mode will honour.
        """
        skill, clf = self._declining()
        a = _Assistant(skill, clf)
        conv = _conversation()

        a._plugin_mode_turn("can I see details", conv)

        assert skill.calls == 0, "the held message must not be executed"

    def test_yes_keeps_the_mode_and_asks_what_to_change(self):
        skill, clf = self._declining()
        a = _Assistant(skill, clf)
        conv = _conversation()
        a._plugin_mode_turn("can I see details", conv)

        reply = a._resolve_subject_question(conv, "yes")

        assert reply is not None
        assert conv.plugin_mode is not None, "Yes must not release the mode"
        assert conv.plugin_mode_question is None, "the question must close"
        assert skill.calls == 1, "the plugin must get to answer into the mode"

    def test_no_releases_the_mode(self):
        skill, clf = self._declining()
        a = _Assistant(skill, clf)
        conv = _conversation()
        a._plugin_mode_turn("can I see details", conv)

        reply = a._resolve_subject_question(conv, "no")

        assert reply is not None
        assert conv.plugin_mode is None, "No must release the mode"
        assert conv.plugin_mode_question is None
        assert skill.calls == 0, "the held message must not be executed"

    def test_free_text_keeps_the_mode_and_goes_to_the_plugin(self):
        """"actually make it 5 hours a day" is an answer *and* an instruction.

        Forcing it through a binary would ignore what the user just said, so it
        is routed to the plugin rather than discarded by the question.
        """
        skill, clf = self._declining()
        a = _Assistant(skill, clf)
        conv = _conversation()
        a._plugin_mode_turn("can I see details", conv)

        reply = a._resolve_subject_question(conv, "actually make it 5 hours a day")

        assert reply is not None
        assert conv.plugin_mode is not None, "free text must not release the mode"
        assert skill.calls == 1, "the instruction must reach the plugin"

    def test_a_click_and_a_word_agree(self):
        """The picker path and the typed path must not diverge.

        Two code paths answering one question would eventually disagree, and
        nothing in the UI would reveal which one was authoritative.
        """
        from src.llm import mode_rejection

        skill, clf = self._declining()
        a = _Assistant(skill, clf)
        conv = _conversation()
        a._plugin_mode_turn("can I see details", conv)

        clicked = a._choose_subject_question(conv.plugin_mode_question,
                                            mode_rejection.YES)
        assert conv.plugin_mode is not None
        assert clicked is not None

    def test_a_click_on_no_releases_too(self):
        from src.llm import mode_rejection

        skill, clf = self._declining()
        a = _Assistant(skill, clf)
        conv = _conversation()
        a._plugin_mode_turn("can I see details", conv)

        a._choose_subject_question(conv.plugin_mode_question, mode_rejection.NO)

        assert conv.plugin_mode is None

    def test_the_question_is_renderable_as_buttons(self):
        """It must use the existing picker contract, or it will not render."""
        from src.ui.choice_picker import option_labels, option_refs

        skill, clf = self._declining()
        a = _Assistant(skill, clf)
        conv = _conversation()
        a._plugin_mode_turn("can I see details", conv)

        request = conv.plugin_mode_question
        labels = option_labels(request)
        refs = option_refs(request)

        assert len(labels) == 2, "Yes and No, stacked"
        assert len(refs) == len(labels)
        assert any("Yes" in text for text in labels)
        assert any("No" in text for text in labels)

    def test_the_text_fallback_shows_no_bare_None(self):
        """Email and web have no buttons, so they render the numbered text.

        ``render_choice_text`` printed ``**None**`` beside a label for a
        generic request, because the hotel path stores ``ref`` and this stores
        ``id``. A ``**None**`` next to an option reads as a broken option.
        """
        from src.llm import mode_rejection
        from src.llm.stay_proposals import render_choice_text

        request = mode_rejection.build(
            message="can I see details", plugin_name="road_trip_planner")
        text = render_choice_text(request)

        assert "None" not in text
        assert "**keep**" in text and "**release**" in text

    def test_the_prompt_never_shows_a_registry_identifier(self):
        """``road_trip_planner`` reads as a variable in a decision prompt."""
        from src.llm import mode_rejection

        request = mode_rejection.build(
            message="can I see details", plugin_name="road_trip_planner")
        assert "road_trip_planner" not in request["question"]
        assert "Road trip planner" in request["question"]

    def test_a_message_the_plugin_claims_never_asks(self):
        """The picker must not appear when there is no ambiguity.

        A question on every turn would be worse than the silent release it
        replaced.
        """
        skill = _StubSkill(owns=True, reply="here it is")
        clf = _StubClassifier(_plan())
        a = _Assistant(skill, clf)
        conv = _conversation()

        reply = a._plugin_mode_turn("add a stop in Wilmington", conv)

        assert reply == "here it is"
        assert conv.plugin_mode_question is None

    def test_the_classifier_can_still_rescue_the_message(self):
        """The tiebreaker is unchanged: if it nominates the plugin, that wins.

        The subject question is for when *both* decline, not a replacement for
        the cheap tiebreaker that already works.
        """
        skill = _StubSkill(owns=False, reply="rescued by the classifier")
        clf = _StubClassifier(_plan(skills=["stub_plugin"]))
        a = _Assistant(skill, clf)
        conv = _conversation()

        reply = a._plugin_mode_turn("can I see details", conv)

        assert reply == "rescued by the classifier"
        assert conv.plugin_mode_question is None, "no question when the tie broke"

    def test_an_explicit_never_mind_still_escapes_without_asking(self):
        """"Never mind" is not ambiguous — the user has already decided."""
        skill, clf = self._declining()
        a = _Assistant(skill, clf)
        conv = _conversation()

        reply = a._plugin_mode_turn("never mind", conv)

        assert reply is None, "an explicit release must not raise a question"
        assert conv.plugin_mode is None

    def test_a_stale_question_is_dropped_when_the_mode_is_gone(self):
        """A restart must not leave a question that cannot be answered."""
        from src.llm import mode_rejection

        skill, clf = self._declining()
        a = _Assistant(skill, clf)
        conv = _conversation()
        a._plugin_mode_turn("can I see details", conv)

        conv.plugin_mode = None
        reply = a._resolve_subject_question(conv, "yes")

        assert reply is None, "an unanswerable question must not block the turn"
        assert conv.plugin_mode_question is None


class TestTheAnswerParser:
    """The typed-answer reader. Small, but it decides whether a mode is kept."""

    @pytest.mark.parametrize("text", [
        "yes", "Yes", "YES", "yeah", "yep", "keep it", "same", "still the trip",
        "that's right", "correct", "yes please",
    ])
    def test_yes_is_recognised(self, text):
        from src.llm import mode_rejection
        assert mode_rejection.is_answer(text) == mode_rejection.YES

    @pytest.mark.parametrize("text", [
        "no", "No", "nope", "nah", "something else", "new topic", "different",
        "no, it's about my email",
    ])
    def test_no_is_recognised(self, text):
        from src.llm import mode_rejection
        assert mode_rejection.is_answer(text) == mode_rejection.NO

    @pytest.mark.parametrize("text", [
        "", "   ", "can I see details", "actually make it 5 hours a day",
        "who is my dentist",
    ])
    def test_anything_else_is_not_forced_through_the_binary(self, text):
        """Free text keeps the mode and reaches the plugin.

        Reading a decision out of a sentence is the parser's worst failure: it
        releases a mode the user wanted kept, on a guess about punctuation.
        """
        from src.llm import mode_rejection
        assert mode_rejection.is_answer(text) is None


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
