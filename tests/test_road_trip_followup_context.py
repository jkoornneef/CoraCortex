"""A follow-up must be resolved against the plan it refers to.

Observed live, 2026-10-04. With a Baltimore→Raleigh plan on screen the user
asked::

    can we change that to max 6.5 hours driving per day

and the log showed::

    extracted params: {'action': 'plan', 'origin': 'Baltimore MD',
                       'destination': 'Raleigh NC',
                       'travel_date': '2026-10-15',
                       'max_drive_hours_per_day': 6}

**Six.** The schema default, not the 6.5 the user typed. The planner then
re-cut the route at 6h and returned a confident two-day plan — a correct answer
to a question nobody asked, which is the worst kind of wrong: it looks right.

The cause is structural. ``SkillPlugin.execute_from_query`` sends **one
message** to the extractor. "That" resolves to nothing in isolation, so origin,
destination and date were invented from context the extractor could not see,
and the unmentioned cap fell back to its default.

## The invariant

A follow-up inherits the active plan. A parameter the user did not mention keeps
the value the trip was built with — it never reverts to a default. And when
nothing in the message maps to a change, the code **asks** instead of replanning.

No network, no LLM: extraction is stubbed.
"""

from __future__ import annotations

import json

import pytest

from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill


class _Recorder(RoadTripPlannerSkill):
    """Captures ``execute`` arguments instead of planning a real route."""

    def __init__(self, extracted=None, **kwargs):
        super().__init__(**kwargs)
        self._extracted = extracted or {}
        self.calls: list[dict] = []

    def _extract_from_query(self, query):
        return dict(self._extracted)

    def execute(self, **kwargs):
        self.calls.append(kwargs)
        return {"success": True, "output": "planned", "data": {}}


def _skill_with_active_plan(extracted=None, **kwargs):
    skill = _Recorder(extracted=extracted, **kwargs)
    skill._current_plan = {
        "origin": "Baltimore",
        "destination": "Raleigh",
        "total_distance_miles": 300.2,
        "total_driving_hours": 6.21,
        "days": [
            {"day": 1, "date": "2026-10-15", "driving_hours": 6.0},
            {"day": 2, "date": "2026-10-16", "driving_hours": 0.21},
        ],
    }
    return skill


class TestTheSixPointFiveReachesThePlanner:
    def test_the_cap_is_not_reset_to_the_default(self):
        """The exact live failure: 6.5 typed, 6 planned."""
        skill = _skill_with_active_plan(
            extracted={"max_drive_hours_per_day": 6.5})
        skill.execute_from_query("can we change that to max 6.5 hours per day")

        assert skill.calls, "the planner was never called"
        assert skill.calls[0]["max_drive_hours_per_day"] == 6.5

    def test_the_endpoints_come_from_the_active_plan(self):
        skill = _skill_with_active_plan(
            extracted={"max_drive_hours_per_day": 6.5})
        skill.execute_from_query("can we change that to max 6.5 hours per day")

        call = skill.calls[0]
        assert call["origin"] == "Baltimore"
        assert call["destination"] == "Raleigh"
        assert call["travel_date"] == "2026-10-15"

    def test_explicit_route_point_reaches_the_planner(self):
        skill = _skill_with_active_plan(
            extracted={"via_points": ["Sarnia, ON"]})
        skill.execute_from_query("I'd rather go through Sarnia, ON")

        assert skill.calls[0]["via_points"] == ["Sarnia, ON"]

    def test_existing_route_point_is_inherited_on_another_replan(self):
        skill = _skill_with_active_plan(extracted={})
        skill._current_plan["via_points"] = ["Sarnia, ON"]
        skill.execute_from_query("adjust the drive to 4 hours max")

        assert skill.calls[0]["via_points"] == ["Sarnia, ON"]

    def test_an_unmentioned_cap_keeps_the_plans_own(self):
        """Not the default — the cap the trip was actually built with."""
        skill = _skill_with_active_plan(extracted={})
        skill.execute_from_query("let's add a stop at the top of the pass")

        assert skill.calls[0]["max_drive_hours_per_day"] == pytest.approx(6.0)

    def test_a_multi_day_trip_carries_both_dates(self):
        skill = _skill_with_active_plan(extracted={})
        skill.execute_from_query("make it a bit slower each day")

        call = skill.calls[0]
        assert call["travel_date"] == "2026-10-15"
        assert call["return_date"] == "2026-10-16"

    def test_a_single_day_plan_does_not_fabricate_a_cap(self):
        """One day fits under any limit, so it is not evidence of one.

        Returning the total would claim a 6.21-hour cap the user never set.
        """
        skill = _skill_with_active_plan(extracted={})
        skill._current_plan = {
            "origin": "Baltimore", "destination": "Washington",
            "days": [{"day": 1, "date": "2026-10-15", "driving_hours": 1.01}],
        }
        skill.execute_from_query("make it 2 hours a day")
        assert "max_drive_hours_per_day" not in skill.calls[0] or \
            skill.calls[0]["max_drive_hours_per_day"] == 2


class TestAmbiguityAsksRatherThanReplans:
    def test_a_message_with_no_change_is_answered_with_a_question(self):
        skill = _skill_with_active_plan(extracted={})
        result = skill.execute_from_query("what is the weather like")

        assert result["success"] is False
        assert "could not tell what to change" in result["output"]
        assert not skill.calls, "it must not replan a trip nobody asked to change"

    def test_a_hesitation_is_ambiguous_not_a_change(self):
        """``"hmm"`` was briefly in the cue list and it replanned.

        The tell: the user made no request, and the code produced a fresh
        itinerary anyway. Hedging is not an instruction, and treating it as one
        is indistinguishable, to the user, from the app inventing a trip.
        """
        skill = _skill_with_active_plan(extracted={})
        result = skill.execute_from_query("hmm")
        assert result["success"] is False
        assert not skill.calls

    def test_the_question_names_the_active_trip(self):
        skill = _skill_with_active_plan(extracted={})
        result = skill.execute_from_query("hmm")
        assert "Baltimore" in result["output"]
        assert "Raleigh" in result["output"]

    def test_it_states_the_cap_the_trip_was_built_with(self):
        """So the user can see what "that" referred to."""
        skill = _skill_with_active_plan(extracted={})
        result = skill.execute_from_query("hmm")
        assert "6" in result["output"]

    def test_it_offers_examples_so_the_user_can_recover(self):
        skill = _skill_with_active_plan(extracted={})
        result = skill.execute_from_query("hmm")
        assert "hours a day" in result["output"]

    def test_a_change_request_is_not_treated_as_ambiguous(self):
        skill = _skill_with_active_plan(extracted={})
        skill.execute_from_query("can we change that to 5 hours per day")
        assert skill.calls, "a clear change request must reach the planner"


class TestNoActivePlanFallsBackSafely:
    def test_with_no_plan_the_base_behaviour_is_used(self):
        skill = _Recorder(extracted={})
        skill._current_plan = {}
        skill._current_trip_plan = None
        skill._restore_current_plan = lambda: None

        # No active plan: there is nothing to inherit, so the base class path
        # runs rather than an invented one.
        result = skill.execute_from_query("plan a trip to Miami")
        assert isinstance(result, dict)


class TestActionSelection:
    def test_a_replan_is_the_default_followup(self):
        skill = _skill_with_active_plan(extracted={})
        skill.execute_from_query("can we change that to 5 hours a day")
        assert skill.calls[0]["action"] == "plan"

    def test_an_explicit_edit_action_is_honoured(self):
        skill = _skill_with_active_plan(extracted={"action": "add_stop"})
        skill.execute_from_query("add a stop called Cici's Pizza for 45 minutes")
        assert skill.calls[0]["action"] == "add_stop"

    def test_an_unknown_action_is_not_trusted(self):
        skill = _skill_with_active_plan(extracted={"action": "delete_everything"})
        skill.execute_from_query("change that to 5 hours a day")
        assert skill.calls[0]["action"] == "plan"


class TestChangeDetection:
    @pytest.mark.parametrize("phrase", [
        "can we change that to 6.5 hours",
        "make it 3 days instead",
        "let's cap it at 5 hours a day",
        "adjust the drive to 4 hours max",
        "reduce the daily driving",
        "actually, let's go 7 hours a day",
        "add a stop in Wilmington",
        "remove the first break",
        "start over with 8 hours a day",
        "I'd rather go through Sarnia, ON",
    ])
    def test_recognised_as_a_change(self, phrase):
        assert RoadTripPlannerSkill._mentions_a_change(phrase) is True

    @pytest.mark.parametrize("phrase", [
        "what is the weather",
        "who is my dentist",
        "when did we visit Aruba",
    ])
    def test_recognised_as_not_a_change(self, phrase):
        assert RoadTripPlannerSkill._mentions_a_change(phrase) is False

    def test_via_is_not_matched_inside_an_unrelated_word(self):
        assert RoadTripPlannerSkill._mentions_a_change(
            "that is a trivial question"
        ) is False

    def test_empty_input_is_not_a_change(self):
        assert RoadTripPlannerSkill._mentions_a_change("") is False


class TestStartingATripIsNotAnEdit:
    """With a plan active, asking for a *different* trip must reach the planner.

    ``_mentions_a_change`` answers "is this an edit?" and nothing else, so the
    follow-up path treated every message as one. *"plan a trip from Scranton to
    Philadelphia"* was answered with *"I could not tell what to change"* — while
    the same sentence through Baltimore worked, because *"Balti**more to**"*
    trips the ``"more "`` cue. The offer of a saved plan for that route could
    never fire on a route that did not happen to contain a change cue.
    """

    @pytest.mark.parametrize("phrase", [
        "plan a trip from Scranton to Philadelphia",
        "plan a trip to Miami",
        "plan us a trip to the coast",
        "start a trip to Savannah",
        "we need a new trip",
    ])
    def test_recognised_as_starting_a_trip(self, phrase):
        assert RoadTripPlannerSkill._starts_a_trip(phrase) is True

    @pytest.mark.parametrize("phrase", [
        "hmm",
        "what is the weather like",
        "make it 3 days",
        "when did we visit Aruba",
        # A re-cut is an edit. "plan the trip" must not be read as creation.
        "plan the trip again",
    ])
    def test_not_recognised_as_starting_a_trip(self, phrase):
        assert RoadTripPlannerSkill._starts_a_trip(phrase) is False

    def test_empty_input_is_not_a_new_trip(self):
        assert RoadTripPlannerSkill._starts_a_trip("") is False

    def test_a_named_route_reaches_the_planner(self):
        skill = _skill_with_active_plan(
            extracted={"origin": "Scranton", "destination": "Philadelphia"})
        skill.execute_from_query("plan a trip from Scranton to Philadelphia")

        assert skill.calls, "a clear trip request must reach the planner"

    def test_a_route_without_a_change_cue_reaches_the_planner(self):
        """The exact live failure: no "more " hiding in the city name."""
        skill = _skill_with_active_plan(
            extracted={"origin": "Scranton", "destination": "Philadelphia"})
        skill.execute_from_query("plan a trip to Philadelphia")

        assert skill.calls

    def test_a_trip_we_cannot_route_asks_rather_than_recutting(self):
        """Extraction found nothing, so there is no route to build.

        Falling through would re-cut the trip already on screen with values
        the traveller never gave — a confident answer to a question they did
        not ask.
        """
        skill = _skill_with_active_plan(extracted={})
        result = skill.execute_from_query("plan a trip to Miami")

        assert result["success"] is False
        assert "start and end" in result["output"]
        assert not skill.calls


class TestExtractionFailureFallsBackToThePlan:
    def test_a_broken_extractor_does_not_replan_from_defaults(self):
        """The base class falls back to ``action='list'``.

        That replaces a trip request with a listing — no error, and completely
        the wrong answer. Here it must instead keep the active plan.
        """
        class _Broken(_Recorder):
            def _extract_from_query(self, query):
                raise RuntimeError("ollama down")

        skill = _Broken(extracted={})
        skill._current_plan = {
            "origin": "Baltimore", "destination": "Raleigh",
            "days": [{"day": 1, "date": "2026-10-15", "driving_hours": 6.0},
                     {"day": 2, "date": "2026-10-16", "driving_hours": 0.21}],
        }

        def _capture(**kwargs):
            return {"success": True, "output": "x", "data": kwargs}

        skill.execute = _capture
        result = skill.execute_from_query("can we change that to 6.5 hours")

        # Even with extraction dead, the endpoints are inherited rather than
        # invented. The cap is left alone because nothing stated a new one --
        # which is the safe direction: an unchanged trip beats a wrong one.
        assert result["data"]["origin"] == "Baltimore"
        assert result["data"]["destination"] == "Raleigh"
        assert result["data"]["travel_date"] == "2026-10-15"
        assert result["data"]["max_drive_hours_per_day"] == pytest.approx(6.0)
        assert result["data"]["action"] == "plan"