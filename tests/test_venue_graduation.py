"""Graduation: frequent observations become stated preferences — asked once.

The flow these tests pin down, in the order the design settled it:

1. **Candidates are frequent, food-only, unstated, unasked.** Three distinct
   sources is a pattern; one receipt is an accident. An observation whose
   graduation state is anything at all (offered/declined/graduated) is
   terminal — re-asking a declined question reads as not having listened.
2. **The question mirrors the calendar question exactly** (the one pattern
   this codebase has already paid for): text line appended to the reply AND
   a two-button picker, answer accepted as click id, button label, or typed
   words, intercepted before anything reads the message as a trip
   instruction — because "no" names no change.
3. **"I don't like X" must NOT be swallowed as a No.** It is a *stated
   dislike* — a stronger, different answer the rejection path records. So
   ``graduation_answer`` returns ``None`` for it and the turn falls through.
4. **Yes promotes to trip-preferences.md** via ``remember_venue_like``
   (the Phase 0+1 positive-preference path) and marks the observation
   graduated; a failed save re-opens the candidate rather than dead-ending
   it behind an offer flag that was written at question time.
5. **Every dispatch surface is wired**: skill catalog + handler + schema
   enum (enforced by test_road_trip_tool_schema), orchestrator typed-answer
   route, and ``_CHOICE_ACTIONS`` for button clicks (an unlisted kind
   renders buttons that do nothing — the trap main.py documents).
"""

from __future__ import annotations

from src.llm.trip_plan import TripPlanStore
from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator
from src.plugins.skills import trip_memory
from src.plugins.skills.road_trip_planner import (
    ACTION_CATALOG,
    GRAD_NO,
    GRADUATION_KIND,
    GRAD_YES,
    RoadTripPlannerSkill,
    graduation_answer,
)
from src.plugins.skills.trip_memory import (
    GRADUATION_DECLINED,
    GRADUATION_GRADUATED,
    GRADUATION_MIN_SOURCES,
    GRADUATION_OFFERED,
    graduation_candidates,
    read_cuisine_graduations,
    read_cuisine_preferences,
    read_preferences,
    read_venue_observations,
    read_venue_preferences,
    record_venue_observation,
    set_graduation_state,
)
from src.wiki import WikiStore
from tests.test_planner_config import _StubGeo, _StubRouting

VENUE = "Chili's Grill & Bar"


def _wiki(tmp_path):
    return WikiStore(tmp_path / "wiki")


def _skill(tmp_path, **kwargs):
    kwargs.setdefault("routing_service", _StubRouting())
    kwargs.setdefault("geocoding_service", _StubGeo())
    kwargs.setdefault("plan_store", TripPlanStore(":memory:"))
    kwargs.setdefault("wiki_store", _wiki(tmp_path))
    return RoadTripPlannerSkill(**kwargs)


def _seed(wiki, name=VENUE, sources=GRADUATION_MIN_SOURCES, **kw):
    """Plant *sources* distinct sightings so the venue clears the threshold."""
    for i in range(sources):
        record_venue_observation(
            wiki, name=name, source=f"file:doc{i}.md", **kw,
        )


def _plan(skill, **kwargs):
    kwargs.setdefault("origin", "Scranton")
    kwargs.setdefault("destination", "Philadelphia")
    kwargs.setdefault("travel_date", "2027-01-10")
    result = skill.execute(action="plan", **kwargs)
    assert result["success"] is True, result.get("output")
    return result


def _graduation_request():
    """A pending request in the shape _offer_graduation builds."""
    return {
        "kind": GRADUATION_KIND,
        "question": f"Save {VENUE} as a travel preference? [Yes|No]",
        "options": [
            {"id": GRAD_YES, "label": "Yes", "ref": GRAD_YES, "name": "Yes"},
            {"id": GRAD_NO, "label": "No", "ref": GRAD_NO, "name": "No"},
        ],
        "allow_free_text": False,
        "name": VENUE,
        "kind_record": "chain",
        "count": 3,
    }


# ---------------------------------------------------------------------------
# Candidate selection
# ---------------------------------------------------------------------------

class TestGraduationCandidates:

    def test_below_threshold_is_not_a_candidate(self, tmp_path):
        wiki = _wiki(tmp_path)
        _seed(wiki, sources=GRADUATION_MIN_SOURCES - 1)
        assert graduation_candidates(wiki) == []

    def test_threshold_met_is_a_candidate_sorted_by_frequency(self, tmp_path):
        wiki = _wiki(tmp_path)
        _seed(wiki, name="Chili's Grill & Bar", sources=3)
        _seed(wiki, name="Texas Roadhouse", sources=5)
        candidates = graduation_candidates(wiki)
        assert [c["name"] for c in candidates] == [
            "Texas Roadhouse", "Chili's Grill & Bar",
        ]

    def test_every_graduation_state_is_terminal(self, tmp_path):
        for state in (GRADUATION_OFFERED, GRADUATION_DECLINED,
                      GRADUATION_GRADUATED):
            wiki = _wiki(tmp_path / state.replace("-", "_"))
            _seed(wiki)
            assert set_graduation_state(wiki, VENUE, state)
            assert graduation_candidates(wiki) == [], state

    def test_an_already_stated_preference_is_not_re_offered(self, tmp_path):
        # Either polarity: offering to SAVE a dislike as a preference would
        # invert the traveller's own words.
        wiki = _wiki(tmp_path)
        _seed(wiki)
        from src.plugins.skills.trip_memory import remember_venue_dislike

        remember_venue_dislike(wiki, VENUE)
        assert graduation_candidates(wiki) == []

    def test_a_hand_edited_prose_preference_also_blocks(self, tmp_path):
        # Preferences can be typed straight into the page without a
        # structured record; the candidate filter reads both.
        wiki = _wiki(tmp_path)
        _seed(wiki)
        from src.plugins.skills.trip_memory import write_preferences

        write_preferences(wiki, [f"Avoids {VENUE} — the traveller said so."])
        assert graduation_candidates(wiki) == []

    def test_non_food_observations_never_become_meal_preferences(self, tmp_path):
        # No consumer reads hotel observations as preferences yet —
        # offering to save one promises a behaviour that does not exist.
        wiki = _wiki(tmp_path)
        _seed(wiki, name="Hampton Inn", category="place")
        assert graduation_candidates(wiki) == []

    def test_unknown_graduation_state_is_rejected_not_stored(self, tmp_path):
        wiki = _wiki(tmp_path)
        _seed(wiki)
        assert set_graduation_state(wiki, VENUE, "maybe") is False
        assert read_venue_observations(wiki)[0]["graduation"] == ""


# ---------------------------------------------------------------------------
# The answer resolver — especially what it must NOT answer
# ---------------------------------------------------------------------------

class TestGraduationAnswer:

    def test_click_label_and_typed_words_all_resolve(self):
        pending = _graduation_request()
        assert graduation_answer(GRAD_YES, pending) is True
        assert graduation_answer("Yes", pending) is True
        assert graduation_answer("sure, save it", pending) is True
        assert graduation_answer("no thanks", pending) is False
        assert graduation_answer("not now", pending) is False
        assert graduation_answer("don't save it", pending) is False

    def test_a_stated_dislike_is_not_a_no(self):
        # The load-bearing fall-through: this sentence is a *dislike*, which
        # the rejection path records durably. Swallowing it as a No would
        # lose the stronger answer and dead-end the observation as declined.
        assert graduation_answer(
            "I don't like Clean Juice for dinner.",
            _graduation_request(),
        ) is None
        assert graduation_answer(
            "I don't like Chili's",
            _graduation_request(),
        ) is None

    def test_unrelated_text_is_not_an_answer(self):
        assert graduation_answer(
            "what else is around for dinner?",
            _graduation_request(),
        ) is None
        assert graduation_answer("", _graduation_request()) is None


# ---------------------------------------------------------------------------
# The offer — asked once, never clobbering another question
# ---------------------------------------------------------------------------

class TestTheOffer:

    def test_a_candidate_becomes_a_pending_question(self, tmp_path):
        skill = _skill(tmp_path)
        _seed(skill._wiki())
        question = skill._offer_graduation()
        assert VENUE in question and "[Yes|No]" in question
        pending = skill._pending_choice
        assert pending["kind"] == GRADUATION_KIND
        assert pending["name"] == VENUE
        assert pending["kind_record"] == "chain"
        assert [o["label"] for o in pending["options"]] == ["Yes", "No"]
        assert pending["allow_free_text"] is False
        # Marked at OFFER: the flag records the question, not the answer.
        assert read_venue_observations(skill._wiki())[0]["graduation"] == (
            GRADUATION_OFFERED
        )

    def test_the_question_is_never_asked_twice(self, tmp_path):
        skill = _skill(tmp_path)
        _seed(skill._wiki())
        assert skill._offer_graduation()
        skill._pending_choice = None  # ignored, not answered
        assert skill._offer_graduation() == ""

    def test_another_pending_question_vetoes_rather_than_being_clobbered(
        self, tmp_path,
    ):
        # Single choice slot: overwriting the calendar's outstanding
        # question would strand buttons that can no longer be replied to.
        skill = _skill(tmp_path)
        _seed(skill._wiki())
        skill._pending_choice = {"kind": "calendar_add", "options": []}
        assert skill._offer_graduation() == ""
        assert skill._pending_choice["kind"] == "calendar_add"
        # And nothing was marked — the question was never asked.
        assert read_venue_observations(skill._wiki())[0]["graduation"] == ""

    def test_no_wiki_and_no_candidates_both_decline_silently(self, tmp_path):
        assert _skill(tmp_path)._offer_graduation() == ""
        skill = _skill(tmp_path)  # wiki, but empty
        assert skill._offer_graduation() == ""


# ---------------------------------------------------------------------------
# The answer applied
# ---------------------------------------------------------------------------

class TestSayingYes:

    def test_yes_promotes_to_a_stated_preference(self, tmp_path):
        skill = _skill(tmp_path)
        _seed(skill._wiki())
        skill._offer_graduation()

        result = skill.execute(action="choose_graduation", choice=GRAD_YES)

        assert result["success"] is True, result["output"]
        # The Phase 0+1 write side, in full: prose line AND structured
        # record — which is what the meal scorer reads.
        assert any(
            line.startswith(f"Likes {VENUE}") for line in read_preferences(skill._wiki())
        )
        assert any(
            r["name"] == VENUE and r["polarity"] == "like"
            for r in read_venue_preferences(skill._wiki())
        )
        assert read_venue_observations(skill._wiki())[0]["graduation"] == (
            GRADUATION_GRADUATED
        )
        assert skill._pending_choice is None, "the question must not stay open"

    def test_graduated_and_stated_together_block_any_future_offer(
        self, tmp_path,
    ):
        skill = _skill(tmp_path)
        _seed(skill._wiki())
        skill._offer_graduation()
        skill.execute(action="choose_graduation", choice="yes")
        assert graduation_candidates(skill._wiki()) == []

    def test_a_failed_save_is_honest_and_reopens_the_candidate(self, tmp_path):
        # The offer flag was already written; if the save then fails, the
        # candidate must come back or "ask me later" in the message is a lie.
        skill = _skill(tmp_path)
        _seed(skill._wiki())
        skill._offer_graduation()
        monkey_no_save = lambda *a, **k: False
        original = trip_memory.remember_venue_like
        trip_memory.remember_venue_like = monkey_no_save
        try:
            result = skill.execute(action="choose_graduation", choice="yes")
        finally:
            trip_memory.remember_venue_like = original
        assert result["success"] is False
        assert "couldn't save" in result["output"]
        assert graduation_candidates(skill._wiki()), (
            "a failed save must not dead-end the candidate"
        )


class TestSayingNo:

    def test_no_marks_declined_and_writes_no_preference(self, tmp_path):
        skill = _skill(tmp_path)
        _seed(skill._wiki())
        skill._offer_graduation()

        result = skill.execute(action="choose_graduation", choice="No")

        assert result["success"] is True, result["output"]
        assert read_preferences(skill._wiki()) == []
        assert read_venue_observations(skill._wiki())[0]["graduation"] == (
            GRADUATION_DECLINED
        )
        assert skill._pending_choice is None

    def test_a_half_answer_keeps_the_question_open(self, tmp_path):
        skill = _skill(tmp_path)
        _seed(skill._wiki())
        skill._offer_graduation()
        result = skill.execute(
            action="choose_graduation", choice="sometime next week",
        )
        assert result["success"] is False
        assert result.get("needs_choice")["kind"] == GRADUATION_KIND
        assert skill._pending_choice is not None, (
            "dropping the question would leave buttons on screen for "
            "something that can no longer be replied to"
        )


# ---------------------------------------------------------------------------
# Integration: the plan reply carries the question
# ---------------------------------------------------------------------------

class TestThePlanReplyCarriesTheQuestion:

    def test_the_question_rides_the_reply_when_the_calendar_stays_silent(
        self, tmp_path,
    ):
        skill = _skill(tmp_path)
        # No calendar store → the calendar question declines → graduation
        # gets the one question slot for this reply.
        skill._calendar_store = None
        _seed(skill._wiki())
        result = _plan(skill)
        assert skill._pending_choice["kind"] == GRADUATION_KIND
        assert VENUE in result["output"]
        assert result["needs_choice"] == skill._pending_choice

    def test_the_calendar_takes_the_slot_and_graduation_waits_its_turn(
        self, tmp_path,
    ):
        # One question per reply, calendar first (it is the more
        # time-sensitive of the two). Graduation is NOT marked offered, so
        # it gets the next available reply.
        skill = _skill(tmp_path)
        skill._calendar_store = _CalendarStub()
        _seed(skill._wiki())
        _plan(skill)
        assert skill._pending_choice["kind"] == "calendar_add"
        assert read_venue_observations(skill._wiki())[0]["graduation"] == ""

        skill.execute(action="choose_calendar", choice="no")
        _plan(skill)
        assert skill._pending_choice["kind"] == GRADUATION_KIND

    def test_a_fresh_wiki_keeps_the_reply_question_free(self, tmp_path):
        # The default state every existing planning test relies on: no
        # observations → no candidates → _pending_choice untouched.
        skill = _skill(tmp_path)
        skill._calendar_store = None
        _plan(skill)
        assert skill._pending_choice is None


class _CalendarStub:
    """Enough of CalendarStore for the calendar question to ask and record."""

    def __init__(self) -> None:
        from types import SimpleNamespace

        self._ns = SimpleNamespace
        self.created: list[dict] = []

    def create(self, summary, start_time, end_time, **kwargs):
        record = {
            "event_id": f"evt{len(self.created) + 1}",
            "summary": summary,
            "start_time": start_time,
            "end_time": end_time,
            **kwargs,
        }
        self.created.append(record)
        return self._ns(**record)

    def update(self, event_id, **fields):
        return self._ns(event_id=event_id, **fields)

    def get(self, event_id):
        return None


# ---------------------------------------------------------------------------
# Answer routing on every surface
# ---------------------------------------------------------------------------

class TestTypedAnswerInterception:

    def test_execute_from_query_answers_before_the_change_detector(
        self, tmp_path,
    ):
        # "Yes" is no trip instruction — without the intercept the change
        # detector answers "I could not tell what to change" to a Yes/No
        # that is on screen.
        skill = _skill(tmp_path)
        _seed(skill._wiki())
        _plan(skill)
        skill._pending_choice = _graduation_request()

        result = skill.execute_from_query("Yes")

        assert result["success"] is True, result["output"]
        assert "Saved" in result["output"]
        assert skill._pending_choice is None

    def test_execute_from_query_falls_through_for_a_dislike(self, tmp_path):
        # A dislike while the question is pending must not be recorded as a
        # graduation No — it should reach normal dispatch. Here it lands in
        # the change detector ("could not tell what to change"), which is
        # the correct non-interception: the graduation path stayed out of it.
        skill = _skill(tmp_path)
        _seed(skill._wiki())
        _plan(skill)
        skill._pending_choice = _graduation_request()

        result = skill.execute_from_query("I don't like Chili's")

        assert skill._pending_choice is not None, (
            "a dislike must not answer the graduation question"
        )
        assert read_venue_observations(skill._wiki())[0]["graduation"] != (
            GRADUATION_DECLINED
        )

    def test_choose_graduation_is_in_the_catalog_the_model_sees(self):
        catalog_names = {entry.name for entry in ACTION_CATALOG}
        assert "choose_graduation" in catalog_names
        skill = _skill_route()
        assert "choose_graduation" in skill._action_handlers()
        assert "choose_graduation" in (
            skill.get_tool_schema().parameters["properties"]["action"]["enum"]
        )


def _skill_route():
    from src.llm.trip_plan import TripPlanStore as Store

    return RoadTripPlannerSkill(
        routing_service=object(),
        geocoding_service=object(),
        plan_store=Store(":memory:"),
    )


def test_button_click_kind_is_dispatched_by_the_host():
    # The trap main.py documents: an unlisted kind renders buttons that do
    # nothing when pressed, because the click arrives as an opaque id and
    # never as chat text.
    import src.main as m

    assert m.PersonalAssistant._CHOICE_ACTIONS[GRADUATION_KIND] == (
        "choose_graduation"
    )


# ---------------------------------------------------------------------------
# Orchestrator route (typed answer through handle_message)
# ---------------------------------------------------------------------------

class _FakeRoadTripSkill:
    def __init__(self, *, pending=None):
        self.calls: list[tuple[str, dict]] = []
        self._pending_choice = dict(pending) if pending else None

    def execute(self, action=None, **kwargs):
        self.calls.append((action, dict(kwargs)))
        if action == "choose_graduation":
            self._pending_choice = None
            answer = str(kwargs.get("choice") or "").casefold()
            graduated = answer in ("yes", GRAD_YES, "sure", "save")
            return {
                "success": True,
                "output": "Saved — I'll nudge it up the list.",
                "data": {"name": VENUE, "graduated": graduated},
            }
        return {"success": True, "output": "ok", "data": {}}

    def actions(self):
        return [a for a, _ in self.calls]


class _Registry:
    def __init__(self, skill):
        self._skill = skill

    def get(self, name):
        return self._skill if name == "road_trip_planner" else None


def _orchestrator(skill):
    from src.plugins.orchestrators.vacation.store import TripStore

    planner = VacationPlannerOrchestrator(trip_store=TripStore(":memory:"))
    planner._pending_choice = None
    return planner


def test_orchestrator_routes_a_typed_yes_to_choose_graduation():
    skill = _FakeRoadTripSkill(pending=_graduation_request())
    planner = _orchestrator(skill)
    reply = planner._maybe_answer_graduation("yes", _Registry(skill))
    assert reply is not None
    assert "choose_graduation" in skill.actions()
    assert dict(skill.calls)["choose_graduation"]["choice"] == "yes"
    assert planner._pending_choice is None


def test_orchestrator_leaves_non_answers_alone():
    skill = _FakeRoadTripSkill(pending=_graduation_request())
    planner = _orchestrator(skill)
    assert (
        planner._maybe_answer_graduation("what else is for dinner?", _Registry(skill))
        is None
    )
    assert skill.actions() == []
    # Pending stays — the question is still on screen.
    assert skill._pending_choice is not None


def test_orchestrator_without_a_pending_question_does_nothing():
    skill = _FakeRoadTripSkill(pending=None)
    planner = _orchestrator(skill)
    assert planner._maybe_answer_graduation("yes", _Registry(skill)) is None
    assert skill.actions() == []


# ---------------------------------------------------------------------------
# Cuisine graduation — same slot, same answers, different store
# ---------------------------------------------------------------------------

class TestCuisineGraduationQuestion:
    """The class-level twin: derived candidates, one shared question slot.

    Each venue seeded here is individually BELOW the venue threshold —
    that is the point: this is the branch that runs when no single venue
    qualifies but a class does.
    """

    def _seed_cuisine_evidence(self, wiki) -> None:
        for i in range(2):
            record_venue_observation(
                wiki, name="Thai Palace", source=f"file:tp{i}.md",
            )
        record_venue_observation(wiki, name="Thai Basil", source="file:sg.md")

    def test_the_cuisine_question_is_offered_when_no_venue_qualifies(
        self, tmp_path,
    ):
        skill = _skill(tmp_path)
        self._seed_cuisine_evidence(skill._wiki())
        question = skill._offer_graduation()
        assert "thai cuisine" in question and "[Yes|No]" in question
        pending = skill._pending_choice
        assert pending["kind"] == GRADUATION_KIND
        assert pending["cuisine"] == "thai"
        assert "name" not in pending, "the venue fields must not leak in"
        # Marked at OFFER, same as venues — and never asked twice.
        assert read_cuisine_graduations(skill._wiki())["thai"] == (
            GRADUATION_OFFERED
        )
        skill._pending_choice = None
        assert skill._offer_graduation() == ""

    def test_a_qualifying_venue_takes_the_single_slot_first(self, tmp_path):
        # One question per reply: a graduation-worthy VENUE outranks the
        # class question derived from weaker evidence.
        skill = _skill(tmp_path)
        self._seed_cuisine_evidence(skill._wiki())
        _seed(skill._wiki())  # the venue helper: 3 sources of VENUE
        question = skill._offer_graduation()
        assert VENUE in question
        pending = skill._pending_choice
        assert pending.get("name") == VENUE
        assert "cuisine" not in pending

    def test_yes_saves_a_stated_cuisine_like(self, tmp_path):
        skill = _skill(tmp_path)
        self._seed_cuisine_evidence(skill._wiki())
        skill._offer_graduation()
        result = skill.execute(action="choose_graduation", choice=GRAD_YES)
        assert result["success"] is True, result["output"]
        assert "thai" in result["output"]
        assert {
            "cuisine": "thai", "polarity": "like",
            "meal": "", "regions": [],
        } in read_cuisine_preferences(skill._wiki())
        assert read_cuisine_graduations(skill._wiki())["thai"] == (
            GRADUATION_GRADUATED
        )
        assert skill._pending_choice is None

    def test_no_declines_without_writing_a_preference(self, tmp_path):
        skill = _skill(tmp_path)
        self._seed_cuisine_evidence(skill._wiki())
        skill._offer_graduation()
        result = skill.execute(action="choose_graduation", choice=GRAD_NO)
        assert result["success"] is True, result["output"]
        assert "won't suggest" in result["output"]
        assert read_cuisine_preferences(skill._wiki()) == []
        assert read_cuisine_graduations(skill._wiki())["thai"] == (
            GRADUATION_DECLINED
        )
        assert skill._pending_choice is None

    def test_a_failed_save_reopens_the_candidate(self, tmp_path):
        # The offer flag is already written; a failed save must reset it or
        # "ask me later" in the failure message is a lie.
        skill = _skill(tmp_path)
        self._seed_cuisine_evidence(skill._wiki())
        skill._offer_graduation()
        original = trip_memory.remember_cuisine
        trip_memory.remember_cuisine = lambda *a, **k: False
        try:
            result = skill.execute(action="choose_graduation", choice=GRAD_YES)
        finally:
            trip_memory.remember_cuisine = original
        assert result["success"] is False
        assert "couldn't save" in result["output"]
        assert "thai" not in read_cuisine_graduations(skill._wiki()), (
            "a failed save must not dead-end the candidate"
        )

    def test_a_typed_yes_is_intercepted_before_the_change_detector(
        self, tmp_path,
    ):
        # "Yes" names no trip change — without the intercept the detector
        # answers "I could not tell what to change" to a question on screen.
        skill = _skill(tmp_path)
        self._seed_cuisine_evidence(skill._wiki())
        skill._offer_graduation()
        result = skill.execute_from_query("Yes")
        assert result["success"] is True, result["output"]
        assert "thai" in result["output"]
        assert read_cuisine_preferences(skill._wiki())
        assert skill._pending_choice is None

    def test_a_half_answer_keeps_the_cuisine_question_open(self, tmp_path):
        skill = _skill(tmp_path)
        self._seed_cuisine_evidence(skill._wiki())
        skill._offer_graduation()
        result = skill.execute(
            action="choose_graduation", choice="sometime next week",
        )
        assert result["success"] is False
        assert result.get("needs_choice")["kind"] == GRADUATION_KIND
        assert skill._pending_choice is not None
        assert skill._pending_choice["cuisine"] == "thai"

    def test_the_orchestrator_routes_a_cuisine_pending_question(self):
        # Same kind, same answer path — the orchestrator's route must work
        # without knowing which shape it is.
        request = dict(_graduation_request())
        request.pop("name", None)
        request["cuisine"] = "thai"
        skill = _FakeRoadTripSkill(pending=request)
        planner = _orchestrator(skill)
        reply = planner._maybe_answer_graduation("yes", _Registry(skill))
        assert reply is not None
        assert dict(skill.calls)["choose_graduation"]["choice"] == "yes"
