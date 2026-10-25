"""The orchestrator must offer a hotel, then honour the answer.

Two failure modes matter here, and both are quiet:

1. **The offer is lost.** ``suggest_stay`` returns a structured ``needs_choice``
   block; the orchestrator returns prose. If the structured block is dropped,
   the traveller gets a list they can only answer by typing a fragile ordinal.

2. **The answer lands on the wrong night.** The skill scans *forward* for the
   first day it can answer, so it may offer day 2. Recomputing "day 1" when the
   reply arrives files the hotel against the wrong day — a booking at an exit
   the traveller never planned to stop at.

So these tests pin two things: the offer survives the trip through
``OrchestratorResponse.needs_choice``, and the answer is routed to the skill
rather than re-derived.
"""

from __future__ import annotations

import pytest

from src.plugins.orchestrators.vacation.models import Trip, TravelParty, TripType
from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator
from src.plugins.orchestrators.vacation.store import TripStore


REQUEST = {
    "kind": "overnight",
    "question": "Where do you want to stay the night of 2027-01-10?",
    "allow_free_text": True,
    "day_index": 0,
    "exit_ref": "I-95 exit 129",
    "state": "Florida",
    "options": [
        {"ref": "o1", "name": "Fairfield Inn", "distance_mi": 0.4,
         "age_note": "listed 2 months ago"},
        {"ref": "o2", "name": "Hampton Inn", "distance_mi": 0.8,
         "age_note": ""},
    ],
}


class FakeRoadTripSkill:
    """Records what the orchestrator asked for and answers predictably.

    A stub, not the real skill: these tests are about the orchestrator's
    routing and bookkeeping, and the real skill's proposal logic is already
    covered in ``test_stay_wiring.py``.
    """

    def __init__(self, *, offer=True):
        self.calls: list[tuple[str, dict]] = []
        self._offer = offer
        self._pending_choice = None

    def execute(self, action=None, **kwargs):
        self.calls.append((action, dict(kwargs)))
        if action == "suggest_stay":
            self._pending_choice = dict(REQUEST) if self._offer else None
            if self._offer:
                # ⚠️ The prose must stand on its own: a host that cannot render
                # controls (email, the plain web API) reads only ``output``.
                # This mirrors what the real skill returns.
                listed = "\n".join(
                    f"{opt['ref']}. {opt['name']}"
                    for opt in REQUEST["options"]
                )
                return {
                    "success": True,
                    "output": (
                        "Here are some hotels near where day 1 ends:\n"
                        f"{listed}\n\nOr name a hotel you have booked."
                    ),
                    "data": None,
                    "needs_choice": dict(REQUEST),
                }
            return {
                "success": True,
                "output": "Nothing to suggest for that night.",
                "data": None,
            }
        if action == "choose_stay":
            self._pending_choice = None
            return {
                "success": True,
                "output": f"Added overnight {kwargs.get('choice')!r}.",
                "data": None,
            }
        if action == "create_todos":
            return {"success": True, "output": "", "data": None}
        return {"success": True, "output": "planned", "data": {}}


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
        "total_driving_hours": 20.0,
        "total_miles": 1100.0,
    }
    return trip


def _planner(trip=None, skill=None):
    store = TripStore(":memory:")
    the_trip = trip if trip is not None else _trip()
    store.save_trip(the_trip)
    planner = VacationPlannerOrchestrator(trip_store=store)
    planner._trip = the_trip
    # These tests are about the *preparation* phase, so drive the trip into it
    # rather than trusting ``_trip.phase`` — the orchestrator recomputes it.
    the_trip.model_extra["itinerary_confirmed"] = True
    the_trip.model_extra["bookings_complete"] = True
    return planner, the_trip, skill or FakeRoadTripSkill()


def _call(planner, message, skill):
    """Send a message through the **real** entry point.

    ⚠️ This used to call ``_handle_road_trip`` directly, which is why 41 tests
    passed while the feature was unreachable: the overnight check lives in
    ``_handle_preparation``, and the phase dispatcher only routes to the
    road-trip handler for messages containing "drive"/"road trip"/"driving"/
    "route". "Where should I stay?" has none of them. Calling the handler
    under test directly skipped the very routing that decides who runs, so the
    suite agreed with itself and with nothing else.

    Tests that bypass the dispatcher are tests of a code path no user reaches.
    """
    from src.clock import now_iso

    return planner.handle_message(
        message,
        [],
        llm_call=lambda *a, **k: "{}",
        rag_search=lambda *a, **k: [],
        skill_registry=_Registry(skill),
        now_iso=now_iso(),
    )


class TestTheRouteFromChatActuallyReachesThePicker:

    """The bug a live browser test found and 41 unit tests missed.

    The overnight check originally lived inside ``_handle_road_trip``. The
    preparation-phase dispatcher only calls that handler when the message
    contains "drive"/"road trip"/"driving"/"route" — and the one sentence a
    traveller actually types, "where should I stay?", contains none of them.
    It fell through to the default menu, so the picker was unreachable in the
    running app while the whole suite passed.

    The lesson is structural: those 41 tests called ``_handle_road_trip``
    directly. They agreed with each other and with nothing else. Everything
    below therefore goes through ``handle_message``.
    """

    def test_asking_where_to_stay_is_not_a_road_trip_keyword(self):
        # The precondition of the whole bug, pinned so the fix cannot be
        # reverted by someone adding those words to a list elsewhere.
        for word in ("drive", "road trip", "driving", "route"):
            assert word not in "where should i stay?"

    def test_a_plain_stay_question_reaches_the_skill(self):
        planner, _trip_, skill = _planner()
        response = _call(planner, "where should I stay?", skill)
        assert any(a == "suggest_stay" for a, _ in skill.calls), skill.calls
        assert response.needs_choice is not None

    def test_hyphenated_overnight_edit_is_recognized(self):
        assert VacationPlannerOrchestrator._is_overnight_boundary_edit(
            "Move the fifth-overnight to Findlay, Ohio."
        )

    def test_day_driving_increase_requires_ordinal_or_date_selector(self):
        assert VacationPlannerOrchestrator._is_day_driving_increase_edit(
            "Let's drive a little farther on the third day."
        )
        assert VacationPlannerOrchestrator._is_day_driving_increase_edit(
            "Let's drive farther on day three."
        )
        assert VacationPlannerOrchestrator._is_day_driving_increase_edit(
            "Drive one hour longer on November 6."
        )
        assert not VacationPlannerOrchestrator._is_day_driving_increase_edit(
            "Let's drive farther on Tuesday."
        )

    def test_pending_drive_amount_reaches_active_road_trip_skill(self):
        planner, _trip_, skill = _planner()
        skill.has_pending_drive_increase = lambda: True
        received = []

        def execute_from_query(message):
            received.append(message)
            return {"success": False, "output": "How much longer?", "data": None}

        skill.execute_from_query = execute_from_query

        _call(planner, "one hour", skill)

        assert received == ["one hour"]

    def test_break_time_request_reaches_active_plan_before_rejection_routing(self):
        planner, _trip_, skill = _planner()
        skill._current_trip_plan = object()
        received = []
        skill.execute_from_query = lambda message: received.append(message) or {
            "success": False,
            "output": "stop edit reached",
            "data": None,
        }

        response = _call(
            planner,
            "I don't want to stop in downtown Atlanta, push on for 30 minutes.",
            skill,
        )

        assert received == [
            "I don't want to stop in downtown Atlanta, push on for 30 minutes."
        ]
        assert response.message == "stop edit reached"

    def test_stop_time_edit_detector_covers_meals_and_named_breaks(self):
        assert VacationPlannerOrchestrator._is_stop_time_edit(
            "Move lunch 30 minutes later."
        )
        assert VacationPlannerOrchestrator._is_stop_time_edit(
            "There's a Love 10 miles down the road, stop there."
        )
        assert not VacationPlannerOrchestrator._is_stop_time_edit(
            "Where should I stay tonight?"
        )

    def test_a_stay_question_is_not_eaten_by_the_default_menu(self):
        # The exact symptom: the menu text, not an offer.
        planner, _trip_, skill = _planner()
        response = _call(planner, "where should we stay the first night?", skill)
        assert "What would you like to do?" not in response.message
        assert "Fairfield Inn" in response.message

    def test_a_stay_question_on_a_driving_trip_does_not_replan(self):
        # "where should we stay on the drive?" is a hotel question. It must
        # not be read as a request to plan the drive again.
        planner, _trip_, skill = _planner()
        _call(planner, "where should we stay on the drive?", skill)
        assert not any(a == "plan" for a, _ in skill.calls)

    def test_the_other_preparation_branches_still_work(self):
        # The stay check runs first now, so it must not steal the others.
        planner, _trip_, skill = _planner()
        response = _call(planner, "what's left to do?", skill)
        assert "What would you like to do?" not in response.message
        assert not any(a == "suggest_stay" for a, _ in skill.calls)

    def test_an_unrelated_message_does_not_offer_a_hotel(self):
        planner, _trip_, skill = _planner()
        _call(planner, "can you check my passport is valid?", skill)
        assert planner.pending_choice is None
        assert not any(a == "suggest_stay" for a, _ in skill.calls)


class TestTheOfferSurvivesTheTrip:

    def test_asking_where_to_stay_returns_a_structured_choice(self):
        # ⚠️ The whole point. Without this the traveller can only answer by
        # typing an ordinal, which is what the ref exists to avoid.
        planner, _trip_, skill = _planner()
        response = _call(planner, "where should I stay the first night?", skill)
        assert response.needs_choice is not None
        assert response.needs_choice["options"][0]["name"] == "Fairfield Inn"

    def test_the_prose_still_lists_the_options(self):
        # A host that cannot render controls (email, the plain web API) reads
        # only ``message``, so it must stand on its own.
        planner, _trip_, skill = _planner()
        response = _call(planner, "where should I stay?", skill)
        assert "Fairfield Inn" in response.message

    def test_the_pending_choice_is_exposed_on_the_orchestrator(self):
        # This is what the Gradio host reads; if it is not set here the picker
        # never appears no matter what the response says.
        planner, _trip_, skill = _planner()
        _call(planner, "where should I stay?", skill)
        assert planner.pending_choice is not None
        assert planner.pending_choice["question"] == REQUEST["question"]

    def test_no_choice_is_offered_when_there_is_nothing_near(self):
        # The honest outcome: say so, offer nothing, invent nothing.
        planner, _trip_, skill = _planner(skill=FakeRoadTripSkill(offer=False))
        response = _call(planner, "where should I stay?", skill)
        assert response.needs_choice is None
        assert planner.pending_choice is None
        assert "nothing to suggest" in response.message.lower()

    def test_a_question_about_something_else_is_not_our_business(self):
        planner, _trip_, skill = _planner()
        response = _call(planner, "plan the drive from Washington to Miami", skill)
        assert response.needs_choice is None
        assert not any(a == "suggest_stay" for a, _ in skill.calls)


class TestTheAnswerIsRoutedToTheSkill:

    def test_answering_calls_choose_stay_with_the_users_words(self):
        planner, _trip_, skill = _planner()
        _call(planner, "where should I stay?", skill)
        response = _call(planner, "the Fairfield Inn", skill)
        actions = dict(skill.calls)["choose_stay"]["choice"]
        assert actions == "the Fairfield Inn"
        assert "Added overnight" in response.message

    def test_answering_does_not_replan_the_trip(self):
        # Replanning would discard the hotel the traveller just picked.
        planner, _trip_, skill = _planner()
        _call(planner, "where should I stay?", skill)
        _call(planner, "the Fairfield Inn", skill)
        assert not any(a == "plan" for a, _ in skill.calls)

    def test_the_offer_is_cleared_once_answered(self):
        planner, _trip_, skill = _planner()
        _call(planner, "where should I stay?", skill)
        _call(planner, "the Fairfield Inn", skill)
        assert planner.pending_choice is None

    def test_an_unusable_answer_puts_the_question_back(self):
        # Losing the list because the first attempt failed would force the
        # traveller to ask again from scratch.
        class Stubborn(FakeRoadTripSkill):
            def execute(self, action=None, **kwargs):
                if action == "choose_stay":
                    self.calls.append((action, dict(kwargs)))
                    self._pending_choice = None
                    return {"success": False,
                            "output": "I didn't catch that.",
                            "data": None}
                return super().execute(action=action, **kwargs)

        planner, _trip_, skill = _planner(skill=Stubborn())
        _call(planner, "where should I stay?", skill)
        response = _call(planner, "hmm", skill)
        assert planner.pending_choice is not None
        assert response.needs_choice is not None

    def test_a_bare_acknowledgement_is_not_taken_as_a_choice(self):
        # ⚠️ "ok" after a long message is almost certainly not a hotel
        # selection. Treating it as one would book a night nobody picked.
        planner, _trip_, skill = _planner()
        _call(planner, "where should I stay?", skill)
        _call(planner, "ok thanks", skill)
        assert not any(a == "choose_stay" for a, _ in skill.calls)
        # The question survives so the traveller can still answer it.
        assert planner.pending_choice is not None

    def test_ordered_day_and_overnight_edits_reach_the_active_plan(self):
        class FollowupSkill(FakeRoadTripSkill):
            def __init__(self):
                super().__init__(offer=False)
                self.followups = []

            def execute_from_query(self, message):
                self.followups.append(message)
                return {
                    "success": True,
                    "output": "Updated the active route plan.",
                    "data": {"days": [{"day": 1}, {"day": 2}]},
                }

        planner, _trip, skill = _planner(skill=FollowupSkill())
        planner._trip.model_extra.pop("itinerary_confirmed", None)
        planner._trip.model_extra.pop("bookings_complete", None)
        planner._resolve_route_request = lambda *args: pytest.fail(
            "an active schedule edit must not be reclassified from conversation history"
        )

        planner.handle_message(
            "Reduce driving by 3 hours on November 6.",
            [{"role": "user", "content": "I can leave at 08:00 on November 5."}],
            llm_call=lambda *args, **kwargs: "{}",
            rag_search=lambda *args, **kwargs: [],
            skill_registry=_Registry(skill),
            now_iso="2026-10-19T12:00:00",
        )
        response = _call(
            planner, "Move the first night to Findlay, Ohio.", skill
        )

        assert skill.followups == [
            "Reduce driving by 3 hours on November 6.",
            "Move the first night to Findlay, Ohio.",
        ]
        assert "Updated the active route plan" in response.message
        assert not any(action == "suggest_stay" for action, _ in skill.calls)
        assert not any(action == "plan" for action, _ in skill.calls)


class TestPendingChoiceOutlivesASingleTurn:

    def test_the_offer_survives_an_unrelated_question(self):
        # A pending choice is offered on turn N and answered on turn N+1, so
        # it cannot be scoped to a single call.
        planner, _trip_, skill = _planner()
        _call(planner, "where should I stay?", skill)
        _call(planner, "what's the weather in Miami?", skill)
        assert planner.pending_choice is not None

    def test_a_second_offer_replaces_the_first(self):
        # "actually" marks a fresh question, so the old list is replaced
        # rather than treated as the answer to it.
        planner, _trip_, skill = _planner()
        _call(planner, "where should I stay?", skill)
        first = planner.pending_choice
        _call(planner, "actually, where should we stay?", skill)
        assert planner.pending_choice is not None
        assert planner.pending_choice is not first


class TestAnsweringIsNotConfusedWithAskingAgain:

    def test_naming_a_hotel_is_an_answer_even_though_it_says_inn(self):
        # ⚠️ The precedence bug. "The Fairfield Inn" contains a stay word, so
        # testing "is this a question?" first routed the answer back into a
        # fresh proposal — the choice was silently dropped and the picker
        # never closed.
        assert not VacationPlannerOrchestrator._is_fresh_stay_question(
            "the Fairfield Inn")
        assert not VacationPlannerOrchestrator._is_fresh_stay_question("2")

    @pytest.mark.parametrize("message", [
        "actually, where should we stay?",
        "instead, what about a different hotel?",
        "how about the second night instead?",
        "which hotel for day 3?",
    ])
    def test_an_explicit_new_question_is_not_an_answer(self, message):
        assert VacationPlannerOrchestrator._is_fresh_stay_question(message)

    def test_a_bare_acknowledgement_is_not_read_as_a_new_question(self):
        assert not VacationPlannerOrchestrator._is_fresh_stay_question("ok")
        assert not VacationPlannerOrchestrator._looks_like_an_answer("ok")


class TestAskingAndAnsweringAreDistinguished:

    @pytest.mark.parametrize("message", [
        "where should we stay?", "what hotel should I book?",
        "any idea where to sleep?", "do you have a hotel for the night?",
        "suggest a place to stop for the night",
    ])
    def test_ordinary_phrasings_are_recognised_as_a_stay_question(self, message):
        assert VacationPlannerOrchestrator._asks_about_stay(message)

    @pytest.mark.parametrize("message", [
        "plan the drive from Washington to Miami",
        "how long is the drive?",
        "add a stop at Cici's Pizza",
    ])
    def test_unrelated_messages_are_not_mistaken_for_one(self, message):
        assert not VacationPlannerOrchestrator._asks_about_stay(message)

    @pytest.mark.parametrize("message", [
        # ⚠️ The substring trap. "inn" is inside "Miami"; "night" is inside
        # "tonight" and "midnight". A substring match opened the hotel picker
        # over the top of an ordinary question.
        "what's the weather in Miami?",
        "is there anything happening tonight?",
        "what time do we arrive tomorrow?",
        "remind me about the diner stop",
        "what's the mileage for the whole trip?",
    ])
    def test_a_stay_word_inside_another_word_is_not_a_stay_question(self, message):
        assert not VacationPlannerOrchestrator._asks_about_stay(message)

    @pytest.mark.parametrize("message", [
        "the Fairfield Inn", "2", "Hampton Inn please", "1",
    ])
    def test_a_selection_is_recognised_as_an_answer(self, message):
        assert VacationPlannerOrchestrator._looks_like_an_answer(message)

    @pytest.mark.parametrize("message", [
        "ok", "thanks!", "sure.", "sounds good", "yep", "no problem",
    ])
    def test_an_acknowledgement_is_not_a_selection(self, message):
        # Booking the first hotel on screen because the user said "ok" would
        # be the worst possible reading of a polite reply.
        assert not VacationPlannerOrchestrator._looks_like_an_answer(message)