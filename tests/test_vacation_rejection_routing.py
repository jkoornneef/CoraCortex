"""The rejection flow must be reachable by typing, not just by clicking.

The scope question works when the skill is called directly (see
``test_rejection_scope_question.py``), but nothing in the chat path ever got
there. Saying **"not Cici's, it's closed"** in the app matched none of the
preparation keywords ("drive"/"road trip"/"packing"/"checklist"), so it fell
to the default menu — and the traveller's rejection silently vanished.

⚠️ These tests go through ``handle_message``, never a handler directly. That
is the lesson already paid for in ``test_vacation_stay_choice.py``: 41 tests
passed while the hotel picker was unreachable, because each one called
``_handle_road_trip`` and skipped the very dispatch that decides who runs. A
test that bypasses the dispatcher is a test of a path no user reaches.

Two things have to work:

1. **Rejecting a place** — "not Cici's" reaches ``remove_stop``, carrying the
   traveller's reason so a stated closure is inferred and nothing is asked.
2. **Answering the scope question** — the reply reaches ``choose_scope``.

The second is the delicate one. A pending scope question must beat the keyword
dispatch, or the answer "all trips" hits the default menu and the question is
stranded — the traveller is left looking at buttons for a question that can no
longer be answered.
"""

from __future__ import annotations

import pytest

from src.plugins.orchestrators.vacation.models import Trip, TravelParty, TripType
from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator
from src.plugins.orchestrators.vacation.store import TripStore


SCOPE_REQUEST = {
    "kind": "rejection_scope",
    "question": "How long should I remember that Cici's Pizza is out?",
    "allow_free_text": False,
    "removed": ["Cici's Pizza"],
    "options": [
        {"id": "scope:day", "label": "Just today"},
        {"id": "scope:trip", "label": "This trip"},
        {"id": "scope:all", "label": "All trips"},
    ],
}

MEAL_REQUEST = {
    "kind": "meal_venue",
    "question": "Choose a different restaurant for dinner:",
    "allow_free_text": False,
    "options": [{"id": "venue:1", "label": "Burger King"}],
}


class FakeRoadTripSkill:
    """Records what the orchestrator asked for and answers predictably."""

    def __init__(self, *, pending=None):
        self.calls: list[tuple[str, dict]] = []
        self._pending_choice = dict(pending) if pending else None

    def execute(self, action=None, **kwargs):
        self.calls.append((action, dict(kwargs)))
        if action == "remove_stop":
            if kwargs.get("remember") is False:
                self._pending_choice = None
                return {"success": False, "output": "No matching stop.", "data": None}
            self._pending_choice = dict(SCOPE_REQUEST)
            return {
                "success": True,
                "output": (
                    "Removed 1 stop(s): Cici's Pizza. I won't suggest it "
                    "again on this trip.\n\n"
                    f"{SCOPE_REQUEST['question']}"
                ),
                "data": {"removed": ["Cici's Pizza"], "scope": "trip"},
                "needs_choice": dict(SCOPE_REQUEST),
            }
        if action == "choose_scope":
            self._pending_choice = None
            return {
                "success": True,
                "output": "Understood — not on any trip.",
                "data": {"scope": kwargs.get("choice")},
            }
        if action == "choose_stay":
            self._pending_choice = None
            return {"success": True, "output": "Added.", "data": None}
        if action == "suggest_meal_venues":
            self._pending_choice = dict(MEAL_REQUEST)
            return {
                "success": True, "output": MEAL_REQUEST["question"],
                "data": dict(MEAL_REQUEST), "needs_choice": dict(MEAL_REQUEST),
            }
        if action == "choose_meal_venue":
            self._pending_choice = None
            return {"success": True, "output": "Changed dinner to Burger King.", "data": {}}
        if action == "remember_meal_dislike":
            return {"success": True, "output": "I'll avoid Clean Juice for dinner on future trips.", "data": {}}
        return {"success": True, "output": "ok", "data": {}}

    def actions(self):
        return [a for a, _ in self.calls]


class _Registry:
    def __init__(self, skill):
        self._skill = skill

    def get(self, name):
        return self._skill if name == "road_trip_planner" else None


def _trip() -> Trip:
    trip = Trip(
        trip_id="t-1", name="Miami drive",
        destination="Miami", start_date="2027-01-10",
    )
    trip.trip_type = TripType.ROAD_TRIP
    trip.travel_party = TravelParty.FAMILY
    trip.model_extra["home_city"] = "Washington"
    trip.model_extra["road_trip_plan"] = {
        "origin": "Washington",
        "destination": "Miami",
        "travel_date": "2027-01-10",
        "days": [{"day": 1}, {"day": 2}],
    }
    return trip


def _planner(skill):
    store = TripStore(":memory:")
    the_trip = _trip()
    store.save_trip(the_trip)
    planner = VacationPlannerOrchestrator(trip_store=store)
    planner._trip = the_trip
    the_trip.model_extra["itinerary_confirmed"] = True
    the_trip.model_extra["bookings_complete"] = True
    return planner


def _call(planner, message, skill):
    from src.clock import now_iso

    return planner.handle_message(
        message, [],
        llm_call=lambda *a, **k: "{}",
        rag_search=lambda *a, **k: [],
        skill_registry=_Registry(skill),
        now_iso=now_iso(),
    )


class TestRejectingAPlaceReachesTheSkill:

    @pytest.mark.parametrize("said", [
        "not cici's",
        "not Cici's Pizza",
        "skip cici's",
        "don't suggest Cici's",
        "no cici's for me",
        "i don't want cici's",
    ])
    def test_a_rejection_reaches_remove_stop(self, said):
        skill = FakeRoadTripSkill()
        _call(_planner(skill), said, skill)
        assert "remove_stop" in skill.actions(), (
            f"{said!r} never reached the planner — the traveller's rejection "
            "silently vanished into the default menu"
        )

    def test_the_venue_name_is_extracted(self):
        skill = FakeRoadTripSkill()
        _call(_planner(skill), "not cici's", skill)
        kwargs = dict(skill.calls)["remove_stop"]
        assert "cici" in str(kwargs.get("name", "")).lower(), kwargs

    def test_the_reason_is_carried_so_a_closure_needs_no_question(self):
        # ⚠️ Without the reason, the traveller who SAID it was closed would be
        # asked how long to remember it — a question their sentence answered.
        skill = FakeRoadTripSkill()
        _call(_planner(skill), "not cici's, it's closed", skill)
        kwargs = dict(skill.calls)["remove_stop"]
        assert kwargs.get("reason"), (
            "the reason was dropped, so a stated closure cannot be inferred"
        )

    def test_the_reply_comes_from_the_skill(self):
        skill = FakeRoadTripSkill()
        reply = _call(_planner(skill), "not cici's", skill)
        assert "Cici's Pizza" in reply.message, reply.message

    def test_the_scope_question_is_attached_for_the_picker(self):
        skill = FakeRoadTripSkill()
        reply = _call(_planner(skill), "not cici's", skill)
        assert reply.needs_choice is not None, (
            "the scope question was dropped, so the traveller can only answer "
            "by typing"
        )
        assert reply.needs_choice["kind"] == "rejection_scope"


class TestAnsweringTheScopeQuestion:

    def _asked(self):
        skill = FakeRoadTripSkill(pending=SCOPE_REQUEST)
        planner = _planner(skill)
        planner._pending_choice = dict(SCOPE_REQUEST)
        return planner, skill

    @pytest.mark.parametrize("answer", [
        "all trips", "forever", "just today", "this trip", "trip", "today",
    ])
    def test_the_answer_reaches_choose_scope(self, answer):
        # ⚠️ The load-bearing test. "all trips" contains none of the preparation
        # keywords, so without a pending-choice check FIRST it falls through to
        # the default menu and the question is stranded.
        planner, skill = self._asked()
        _call(planner, answer, skill)
        assert "choose_scope" in skill.actions(), (
            f"{answer!r} did not answer the outstanding question — it fell "
            "through to the keyword dispatch"
        )

    def test_the_answer_text_is_forwarded_verbatim(self):
        planner, skill = self._asked()
        _call(planner, "all trips", skill)
        kwargs = dict(skill.calls)["choose_scope"]
        assert "all trips" in str(kwargs.get("choice", "")).lower(), kwargs

    def test_the_question_is_cleared_once_answered(self):
        planner, skill = self._asked()
        _call(planner, "all trips", skill)
        assert planner.pending_choice is None, (
            "the question is still outstanding after being answered — the "
            "picker would keep showing it"
        )

    def test_the_reply_comes_from_the_skill(self):
        planner, skill = self._asked()
        reply = _call(planner, "all trips", skill)
        assert "any trip" in reply.message, reply.message

    def test_it_does_not_re_plan_the_trip(self):
        planner, skill = self._asked()
        _call(planner, "all trips", skill)
        assert "plan" not in skill.actions(), (
            "answering the scope question re-planned the whole trip"
        )


class TestTheScopeQuestionIsNotMistakenForAnOvernight:

    def test_a_scope_answer_is_not_read_as_a_hotel_choice(self):
        # Both use the same skill-level pending slot. An overnight arriving
        # while a scope question is out must not swallow the answer.
        skill = FakeRoadTripSkill(pending=SCOPE_REQUEST)
        planner = _planner(skill)
        planner._pending_choice = dict(SCOPE_REQUEST)
        _call(planner, "all trips", skill)
        assert "choose_stay" not in skill.actions(), (
            "a scope answer was routed to the hotel-booking action"
        )


class TestNothingElseIsStolen:

    @pytest.mark.parametrize("message", [
        "what should I pack?",
        "what's left on the checklist?",
        "check my documents",
        "where should we stay?",
    ])
    def test_other_preparation_intents_still_dispatch_normally(self, message):
        skill = FakeRoadTripSkill()
        _call(_planner(skill), message, skill)
        assert "choose_scope" not in skill.actions(), (
            f"{message!r} was captured as a scope answer"
        )

    @pytest.mark.parametrize("message", [
        "can you plan the drive from DC to Miami",
        "where should we stay the night",
        "what should I pack?",
        "ok thanks",
        "no, not the second night, the first is fine",
    ])
    def test_a_rejection_cue_in_a_sentence_is_not_a_rejection(self, message):
        # "no" inside a longer sentence is not someone turning a venue down.
        assert VacationPlannerOrchestrator._looks_like_rejection(message) is False

    @pytest.mark.parametrize("answer", [
        "all trips", "just today", "this trip", "forever", "never",
    ])
    def test_a_scope_answer_never_reads_as_a_rejection(self, answer):
        # ⚠️ The scope question is answered BEFORE rejection routing. If an
        # answer also looked like a rejection, "all trips" would remove a venue
        # instead of answering — the worst possible reading of a reply.
        assert VacationPlannerOrchestrator._looks_like_rejection(answer) is False


class TestTheVenueNameIsExtractedCleanly:
    """The name handed to ``remove_stop`` should be a place, not a stop word.

    The first version grabbed the first non-cue word, which turned
    "i don't want cici's" into the venue "i" — and removing a stop called "i"
    is worse than doing nothing at all.
    """

    @pytest.mark.parametrize("said,expected", [
        ("not cici's", "cici's"),
        ("no cici's for me", "cici's"),
        ("i don't want cici's", "cici's"),
        ("skip cici's", "cici's"),
        ("don't suggest Cici's", "Cici's"),
        ("rather taco bell", "taco bell"),
        ("avoid the Hampton Inn", "Hampton Inn"),
        ("no Knights Inn hotels", "Knights Inn"),
    ])
    def test_the_name_is_the_place(self, said, expected):
        got = VacationPlannerOrchestrator._rejected_venue(said)
        assert got == expected, (said, got)

    @pytest.mark.parametrize("said", [
        "ok thanks", "where should we stay the night",
    ])
    def test_a_message_with_no_venue_yields_nothing(self, said):
        assert VacationPlannerOrchestrator._rejected_venue(said) == ""

    def test_a_trailing_reason_is_not_part_of_the_name(self):
        got = VacationPlannerOrchestrator._rejected_venue(
            "not cici's, it's closed"
        )
        assert got == "cici's", got

    def test_a_multi_word_brand_is_not_truncated(self):
        # A truncated name matches nothing; the skill does substring matching,
        # so "taco" alone would miss "Taco Bell".
        got = VacationPlannerOrchestrator._rejected_venue("not taco bell")
        assert got == "taco bell", got

    def test_a_long_sentence_yields_nothing_rather_than_a_guess(self):
        assert VacationPlannerOrchestrator._rejected_venue(
            "no, not the second night, the first one is fine"
        ) == ""


class TestMealVenueRouting:

    def test_meal_dislike_is_not_swallowed_by_pending_calendar_choice(self):
        skill = FakeRoadTripSkill(pending={"kind": "calendar_add"})
        skill._current_trip_plan = object()
        planner = _planner(skill)
        planner._trip.model_extra["itinerary_confirmed"] = False
        _call(planner, "I don't like Clean Juice for dinner", skill)

        assert "remember_meal_dislike" in skill.actions()
        assert "choose_calendar" not in skill.actions()
        assert dict(skill.calls)["remember_meal_dislike"] == {
            "name": "Clean Juice", "meal": "dinner",
        }

    def test_alternative_request_selects_meal_and_ordinal_day(self):
        parsed = VacationPlannerOrchestrator._meal_alternative_request(
            "What else is around for dinner on the first day?"
        )
        assert parsed == {"meal": "dinner", "day": 1}

    def test_alternative_request_recognizes_month_day(self):
        parsed = VacationPlannerOrchestrator._meal_alternative_request(
            "Let's find something else for lunch on Nov 7."
        )
        assert parsed == {"meal": "lunch", "day_date_month_day": (11, 7)}

    def test_alternative_request_reaches_suggest_action(self):
        skill = FakeRoadTripSkill()
        reply = _call(
            _planner(skill), "What else is around for dinner on the first day?", skill
        )
        assert "suggest_meal_venues" in skill.actions()
        assert dict(skill.calls)["suggest_meal_venues"] == {"meal": "dinner", "day": 1}
        assert reply.needs_choice["kind"] == "meal_venue"

    def test_typed_answer_reaches_meal_choice_action(self):
        skill = FakeRoadTripSkill(pending=MEAL_REQUEST)
        planner = _planner(skill)
        planner._pending_choice = dict(MEAL_REQUEST)
        _call(planner, "the second one", skill)
        assert "choose_meal_venue" in skill.actions()

    def test_generic_alternatives_followup_reuses_pending_meal(self):
        skill = FakeRoadTripSkill(pending={**MEAL_REQUEST, "meal": "dinner", "day_index": 1})
        _call(_planner(skill), "What else is around?", skill)
        assert "suggest_meal_venues" in skill.actions()
        assert dict(skill.calls)["suggest_meal_venues"] == {"meal": "dinner", "day": 2}

    def test_meal_dislike_is_remembered_without_global_removal(self):
        skill = FakeRoadTripSkill()
        _call(_planner(skill), "I don't like Clean Juice for dinner", skill)
        assert "remember_meal_dislike" in skill.actions()
        assert "remove_stop" not in skill.actions()
        assert dict(skill.calls)["remember_meal_dislike"] == {
            "name": "Clean Juice", "meal": "dinner",
        }

    def test_explicit_never_again_persists_a_global_preference(self):
        skill = FakeRoadTripSkill()
        _call(_planner(skill), "Don't suggest Clean Juice again ever", skill)
        assert "remember_meal_dislike" in skill.actions()
        assert dict(skill.calls)["remember_meal_dislike"] == {"name": "Clean Juice"}
        assert dict(skill.calls)["remove_stop"]["remember"] is False

    def test_nameless_never_again_followup_uses_recent_venue(self):
        skill = FakeRoadTripSkill()
        planner = _planner(skill)
        _call(planner, "I don't like Clean Juice for dinner", skill)
        _call(planner, "Don't suggest this again ever", skill)

        assert skill.calls[-2] == ("remember_meal_dislike", {"name": "Clean Juice"})
        assert skill.calls[-1] == (
            "remove_stop", {"name": "Clean Juice", "remember": False}
        )

    def test_unrelated_turn_expires_recent_venue_reference(self):
        skill = FakeRoadTripSkill()
        planner = _planner(skill)
        _call(planner, "I don't like Clean Juice for dinner", skill)
        _call(planner, "Okay, thanks", skill)
        _call(planner, "Don't suggest this again ever", skill)

        assert [action for action, _ in skill.calls].count("remember_meal_dislike") == 1
