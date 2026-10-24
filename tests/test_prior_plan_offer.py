"""A saved plan for the same route must be **offered**, never silently reused.

``_trip_id_for`` hashes the normalised endpoints and ``latest_for_trip``
reads the newest document for them — together, the store's answer to *"the
trip we took in June 2025"*. Both were written for that question and neither
had a caller: planning a route twice rebuilt it from scratch both times, with
no mention of the plan already sitting in the database.

Offered, not auto-loaded. A saved itinerary may be a year old or the thing the
traveller is trying to get away from, so loading it is their call.

No network: routing and geocoding are the same stubs the wiring suite uses.
"""

from __future__ import annotations

import pytest

from src.llm.trip_plan import TripPlanStore
from src.plugins.skills.road_trip_planner import (
    PRIOR_FRESH,
    PRIOR_LOAD,
    PRIOR_PLAN_KIND,
    RoadTripPlannerSkill,
    _trip_id_for,
    prior_plan_answer,
)
from tests.test_planner_config import _StubGeo, _StubRouting
from tests.test_road_trip_wiring import _plan, _skill

_ROUTE = {"origin": "Scranton", "destination": "Philadelphia"}


def _store() -> TripPlanStore:
    return TripPlanStore(":memory:")


def _with_prior_plan(**kwargs):
    """A skill whose store already holds a plan for the test route."""
    store = kwargs.pop("plan_store", None) or _store()
    first = _skill(plan_store=store, llm_call=lambda p, system="": "{}", **kwargs)
    _plan(first, travel_date="2027-01-10")
    saved = first._current_trip_plan.plan_id
    second = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
    return second, saved


class TestTheOffer:
    def test_a_repeated_route_is_offered_not_rebuilt(self):
        skill, saved = _with_prior_plan()

        offer = skill.execute(action="plan", **_ROUTE)

        assert offer["success"] is True, offer.get("output")
        request = offer["needs_choice"]
        assert request["kind"] == PRIOR_PLAN_KIND
        assert request["plan_id"] == saved
        assert request["trip_id"] == _trip_id_for("Scranton", "Philadelphia")

    def test_the_offer_does_not_load_anything(self):
        """The whole point: a question, not a substitution."""
        skill, _ = _with_prior_plan()

        skill.execute(action="plan", **_ROUTE)

        assert skill._current_trip_plan is None, "the saved plan was auto-loaded"
        assert skill._current_plan == {}

    def test_the_offer_names_the_route_it_found(self):
        skill, _ = _with_prior_plan()

        offer = skill.execute(action="plan", **_ROUTE)

        assert "Scranton" in offer["output"]
        assert "Philadelphia" in offer["output"]
        assert "Save" in offer["output"] or "saved" in offer["output"]

    def test_the_offer_says_when_it_was_last_touched(self):
        skill, _ = _with_prior_plan()

        offer = skill.execute(action="plan", **_ROUTE)

        assert "last updated" in offer["output"]

    def test_a_route_with_no_history_plans_normally(self):
        skill = _skill(plan_store=_store(), llm_call=lambda p, system="": "{}")

        result = skill.execute(action="plan", **_ROUTE)

        assert "needs_choice" not in result
        assert skill._current_trip_plan is not None

    def test_a_different_route_is_not_held_up_by_this_ones_history(self):
        skill, _ = _with_prior_plan()

        result = skill.execute(
            action="plan", origin="Scranton", destination="Pittsburgh"
        )

        assert "needs_choice" not in result
        assert skill._current_trip_plan is not None
        assert skill._current_trip_plan.route_destination != "Philadelphia"

    def test_planning_the_same_route_twice_in_one_session_does_not_ask(self):
        """The plan just built is on screen; offering it back is silly."""
        skill = _skill(plan_store=_store(), llm_call=lambda p, system="": "{}")
        _plan(skill, travel_date="2027-01-10")

        again = skill.execute(action="plan", **_ROUTE)

        assert "needs_choice" not in again
        assert skill._current_trip_plan is not None

    def test_a_store_that_cannot_be_read_still_plans(self):
        """A lookup miss must not become a planning failure."""

        class _Unreadable:
            def latest_for_trip(self, trip_id):
                raise RuntimeError("database is locked")

            def save_plan(self, plan, *, bump_revision=False):
                return plan

            def get_plan(self, plan_id):
                return None

            def list_plans(self, **_kwargs):
                return []

        skill = _skill(
            plan_store=_Unreadable(),
            llm_call=lambda p, system="": "{}",
        )

        result = skill.execute(action="plan", **_ROUTE)

        assert result["success"] is True, result.get("output")
        assert "needs_choice" not in result
        assert skill._current_trip_plan is not None

    def test_the_offer_is_not_stacked_when_it_is_asked_twice(self):
        """One question, one slot: asking again re-renders, never stacks."""
        skill, saved = _with_prior_plan()

        first = skill.execute(action="plan", **_ROUTE)
        second = skill.execute(action="plan", **_ROUTE)

        assert second["output"] == first["output"]
        assert second["needs_choice"]["plan_id"] == saved
        assert skill._pending_choice is second["needs_choice"]


class TestAnsweringTheOffer:
    def test_saying_load_restores_the_saved_plan(self):
        skill, saved = _with_prior_plan()
        skill.execute(action="plan", **_ROUTE)

        skill.execute_from_query("load it")

        assert skill._current_trip_plan is not None
        assert skill._current_trip_plan.plan_id == saved

    def test_saying_fresh_builds_a_new_one(self):
        skill, saved = _with_prior_plan()
        skill.execute(action="plan", **_ROUTE)

        skill.execute_from_query("plan fresh")

        assert skill._current_trip_plan is not None
        assert skill._current_trip_plan.plan_id != saved
        assert skill._pending_choice is None, "the question came back"

    def test_declining_does_not_ask_again_for_that_route(self):
        skill, _ = _with_prior_plan()
        skill.execute(action="plan", **_ROUTE)
        skill.execute_from_query("fresh")

        again = skill.execute(action="plan", **_ROUTE)

        assert "needs_choice" not in again

    def test_an_unreadable_answer_keeps_the_question(self):
        skill, _ = _with_prior_plan()
        skill.execute(action="plan", **_ROUTE)

        result = skill.execute_from_query("purple monkey dishwasher")

        # Falls through to normal handling rather than being swallowed; the
        # question must still be answerable afterwards.
        assert skill._pending_choice is not None
        assert skill._pending_choice["kind"] == PRIOR_PLAN_KIND

    def test_answering_without_a_question_says_so(self):
        skill = _skill(plan_store=_store(), llm_call=lambda p, system="": "{}")

        result = skill._choose_prior_plan(choice="load it")

        assert result["success"] is False
        assert "saved-plan question" in result["output"]


class TestEditsAreNotInterrupted:
    """Editing the trip on screen must never be met with "load your plan?"."""

    @staticmethod
    def _recorder(extracted):
        class _Recorder(RoadTripPlannerSkill):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.calls: list[dict] = []

            def _extract_from_query(self, query):
                return dict(extracted)

            def execute(self, **kwargs):
                self.calls.append(kwargs)
                return {"success": True, "output": "planned", "data": {}}

        skill = _Recorder(
            routing_service=_StubRouting(),
            geocoding_service=_StubGeo(),
            plan_store=_store(),
        )
        skill._current_plan = {
            "origin": "Baltimore",
            "destination": "Raleigh",
            "days": [{"day": 1, "date": "2026-10-15", "driving_hours": 6.0},
                     {"day": 2, "date": "2026-10-16", "driving_hours": 0.21}],
        }
        return skill

    def test_an_edit_does_not_open_the_offer(self):
        skill = self._recorder({"max_drive_hours_per_day": 6.5})
        skill.execute_from_query("can we change that to max 6.5 hours per day")

        assert skill.calls
        assert skill.calls[0]["_allow_prior_offer"] is False

    def test_restatement_of_the_route_does_open_it(self):
        skill = self._recorder(
            {"origin": "Baltimore", "destination": "Raleigh"}
        )
        skill.execute_from_query("plan a trip from Baltimore to Raleigh")

        assert skill.calls
        assert skill.calls[0]["_allow_prior_offer"] is True

    def test_a_message_with_no_change_cue_opens_it_too(self):
        """The extractor may return nothing to distinguish it by.

        ⚠️ The phrase avoids any substring ``_mentions_a_change`` matches
        loosely — it is deliberately broad, and a false positive there only
        ever *suppresses* an offer, which is the safe direction.
        """
        skill = self._recorder({"action": "plan"})
        skill.execute_from_query("plan a trip from Scranton to Philadelphia")

        assert skill.calls
        assert skill.calls[0]["_allow_prior_offer"] is True


class TestTheRecordedTripPage:
    """``read_trip_page`` had zero callers; this is its consumer.

    The trip page is the only record of the detail written when a trip was
    planned — the hotel the narrative picked and the places ranking offered,
    neither of which live on ``TripPlan`` — so a store-only offer can name a
    saved trip but cannot show what it was.
    """

    @staticmethod
    def _write(plan_id: str, body: str, wiki) -> None:
        from src.plugins.skills.trip_memory import write_trip_page

        write_trip_page(wiki, plan_id, title="Recorded", body=body)

    def test_the_recorded_trip_is_quoted_in_the_offer(self):
        skill, saved = _with_prior_plan()
        # A value that exists nowhere but the page: proof the read happened.
        self._write(
            saved,
            "# Scranton → Philadelphia\n\n- Staying: the lighthouse inn\n",
            skill._wiki(),
        )

        offer = skill.execute(action="plan", **_ROUTE)

        assert "What that trip recorded:" in offer["output"]
        assert "the lighthouse inn" in offer["output"]

    def test_the_page_title_is_not_repeated(self):
        """The offer already names the route; the H1 says it again."""
        skill, saved = _with_prior_plan()
        self._write(saved, "# Scranton → Philadelphia\n\n- Distance: 300 mi\n",
                    skill._wiki())

        offer = skill.execute(action="plan", **_ROUTE)

        assert offer["output"].count("Scranton → Philadelphia") == 1

    def test_a_long_record_is_trimmed(self):
        """An offer is a question, not a wall of text."""
        skill, saved = _with_prior_plan()
        self._write(
            saved,
            "# T\n" + "\n".join(f"- line {i}" for i in range(40)),
            skill._wiki(),
        )

        offer = skill.execute(action="plan", **_ROUTE)

        assert "more lines" in offer["output"]
        assert "line 20" not in offer["output"]

    def test_an_unknown_plan_has_no_record(self):
        skill, _ = _with_prior_plan()

        assert skill._recorded_trip_digest("no-such-plan") == ""
        assert skill._recorded_trip_digest("") == ""

    def test_an_absent_record_leaves_no_empty_heading(self):
        request = {"kind": PRIOR_PLAN_KIND, "question": "Load it?"}
        rendered = RoadTripPlannerSkill._prior_plan_offer_result(
            request, detail="Saved plan for A → B.", digest=""
        )["output"]

        assert rendered == "Saved plan for A → B.\n\nLoad it?"


def _stop_labels(trip_plan) -> list[list[str]]:
    return [[stop.label for stop in day.stops] for day in trip_plan.days]


class TestLoadingReDates:
    """Loading reuses the **stops**, never the calendar they were built on.

    "Plan a trip from A to B starting next week" must not be answerable with
    an itinerary dated two years ago. The two buttons have to agree too: for
    the same request, Load and Plan fresh must land on the same dates.
    """

    @staticmethod
    def _store_with_plan(travel_date: str):
        store = TripPlanStore(":memory:")
        first = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
        _plan(first, travel_date=travel_date)
        return store, first

    @staticmethod
    def _skill_over(store):
        return _skill(plan_store=store, llm_call=lambda p, system="": "{}")

    def test_loading_moving_the_date_keeps_the_plan_and_its_stops(self):
        store, first = self._store_with_plan("2027-01-10")
        saved = first._current_trip_plan.plan_id
        stops_before = _stop_labels(first._current_trip_plan)
        dates_before = [day.date for day in first._current_trip_plan.days]

        skill = self._skill_over(store)
        skill.execute(action="plan", travel_date="2028-03-01", **_ROUTE)
        skill.execute_from_query("load it")

        plan = skill._current_trip_plan
        assert plan.plan_id == saved, "loading must not rebuild the trip"
        assert _stop_labels(plan) == stops_before, "the stops must survive"
        assert [day.date for day in plan.days] != dates_before
        assert plan.days[0].date == "2028-03-01"

    def test_every_day_moves_and_the_dates_stay_consecutive(self):
        from datetime import date, timedelta

        store, _ = self._store_with_plan("2027-01-10")
        skill = self._skill_over(store)
        skill.execute(action="plan", travel_date="2028-03-01", **_ROUTE)
        skill.execute_from_query("load it")

        dates = [day.date for day in skill._current_trip_plan.days]
        expected = [
            (date(2028, 3, 1) + timedelta(days=i)).isoformat()
            for i in range(len(dates))
        ]
        assert dates == expected

    def test_no_day_carries_a_clock_on_the_wrong_date(self):
        """The whole point: no part of the answer may still read 2027."""
        store, _ = self._store_with_plan("2027-01-10")
        skill = self._skill_over(store)
        skill.execute(action="plan", travel_date="2028-03-01", **_ROUTE)
        skill.execute_from_query("load it")

        for day in skill._current_trip_plan.days:
            if day.depart_at:
                assert day.depart_at[:10] == day.date, day.depart_at
            if day.arrive_at:
                assert day.arrive_at[:10] == day.date, day.arrive_at

    def test_no_date_requested_keeps_the_original_calendar(self):
        store, first = self._store_with_plan("2027-01-10")
        dates_before = [day.date for day in first._current_trip_plan.days]

        skill = self._skill_over(store)
        offer = skill.execute(action="plan", **_ROUTE)
        assert "keeps its dates from 2027-01-10" in offer["output"]

        skill.execute_from_query("load it")
        assert [day.date for day in skill._current_trip_plan.days] == dates_before

    def test_the_offer_states_the_date_it_will_use(self):
        store, _ = self._store_with_plan("2027-01-10")

        skill = self._skill_over(store)
        offer = skill.execute(action="plan", travel_date="2028-03-01", **_ROUTE)

        assert "re-dates the stops to 2028-03-01" in offer["output"]

    def test_an_unusable_date_is_not_promised_and_not_applied(self):
        """"next week" is a request, not a date — nothing may be cleared."""
        store, first = self._store_with_plan("2027-01-10")
        dates_before = [day.date for day in first._current_trip_plan.days]

        skill = self._skill_over(store)
        offer = skill.execute(action="plan", travel_date="next week", **_ROUTE)
        assert "re-dates the stops" not in offer["output"]

        skill.execute_from_query("load it")
        assert [day.date for day in skill._current_trip_plan.days] == dates_before

    def test_the_confirmation_reports_the_new_date(self):
        store, _ = self._store_with_plan("2027-01-10")
        skill = self._skill_over(store)
        skill.execute(action="plan", travel_date="2028-03-01", **_ROUTE)

        result = skill.execute_from_query("load it")

        assert "Dated from 2028-03-01" in result["output"]

    def test_the_load_plan_action_honours_a_date_too(self):
        store, first = self._store_with_plan("2027-01-10")

        skill = self._skill_over(store)
        skill.execute(
            action="load_plan",
            plan_id=first._current_trip_plan.plan_id,
            travel_date="2029-06-15",
        )

        assert skill._current_trip_plan.days[0].date == "2029-06-15"


class TestTheAnswerResolver:
    @pytest.mark.parametrize("text", [
        "prior:load",
        "Load saved plan",
        "load it",
        "restore the old one",
        "yes",
        "use my saved plan",
    ])
    def test_load_is_recognised(self, text):
        pending = {"kind": PRIOR_PLAN_KIND, "options": [
            {"id": PRIOR_LOAD, "label": "Load saved plan"},
            {"id": PRIOR_FRESH, "label": "Plan fresh"},
        ]}
        assert prior_plan_answer(text, pending) == PRIOR_LOAD

    @pytest.mark.parametrize("text", [
        "prior:fresh",
        "Plan fresh",
        "start fresh",
        "no",
        "build a new one",
        "skip it",
    ])
    def test_fresh_is_recognised(self, text):
        pending = {"kind": PRIOR_PLAN_KIND, "options": [
            {"id": PRIOR_LOAD, "label": "Load saved plan"},
            {"id": PRIOR_FRESH, "label": "Plan fresh"},
        ]}
        assert prior_plan_answer(text, pending) == PRIOR_FRESH

    def test_refusal_beats_assent(self):
        """"no, load it" must not be read as agreement to load."""
        pending = {"kind": PRIOR_PLAN_KIND, "options": [
            {"id": PRIOR_LOAD, "label": "Load saved plan"},
            {"id": PRIOR_FRESH, "label": "Plan fresh"},
        ]}
        assert prior_plan_answer("no, don't load it", pending) == PRIOR_FRESH

    @pytest.mark.parametrize("text", ["", "hmm", "what time is it", "2"])
    def test_unrelated_text_does_not_answer(self, text):
        assert prior_plan_answer(text, {}) is None

    def test_the_button_label_is_not_confused_with_the_id(self):
        """The label must map back to its own id, not to the other button."""
        pending = {"kind": PRIOR_PLAN_KIND, "options": [
            {"id": PRIOR_LOAD, "label": "Load saved plan"},
            {"id": PRIOR_FRESH, "label": "Plan fresh"},
        ]}
        assert prior_plan_answer("Load saved plan", pending) == PRIOR_LOAD
        assert prior_plan_answer("Plan fresh", pending) == PRIOR_FRESH
