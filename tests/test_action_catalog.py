"""The action catalog is the single source of truth for action intent.

Before the catalog, three lists described the road-trip skill's actions and
each drifted independently: the tool-schema enum, the follow-up allowlist
(``_FOLLOWUP_ACTIONS``), and the dispatch table.  ``suggest_stay`` was
dispatchable and visible to the model but *absent from the follow-up
allowlist*, so "find a hotel for the second night near Scranton" was
extracted correctly and then silently clamped back to a full replan.  The
allowlist also contained phantom names (``set_hotel``, ``remove_suggestion``)
that no handler ever accepted.

The catalog fixes the class of bug, not just the instance: enum,
descriptions, example phrasings, and follow-up eligibility are declared once
as :class:`ActionCatalogEntry` values and everything else derives from them.
These tests enforce the derivation invariants so the lists cannot drift
apart again.
"""

from __future__ import annotations

import pytest

from src.core.contracts import ActionCatalogEntry
from src.plugins.skills.base import SkillPlugin
from src.plugins.skills.flight_planner import (
    ACTION_CATALOG as FLIGHT_CATALOG,
    FlightPlannerSkill,
)
from src.plugins.skills.road_trip_planner import (
    ACTION_CATALOG as ROAD_TRIP_CATALOG,
    _FOLLOWUP_ACTIONS,
    RoadTripPlannerSkill,
)


def _road_trip_skill() -> RoadTripPlannerSkill:
    from src.llm.trip_plan import TripPlanStore

    return RoadTripPlannerSkill(
        routing_service=object(),
        geocoding_service=object(),
        plan_store=TripPlanStore(":memory:"),
    )


class _Recorder(RoadTripPlannerSkill):
    """Captures the extraction prompt and ``execute`` arguments."""

    def __init__(self, extracted=None, **kwargs):
        super().__init__(**kwargs)
        self._extracted = extracted or {}
        self.prompts: list[str] = []
        self.calls: list[dict] = []

    def _extract_params_via_analysis(self, prompt):
        self.prompts.append(prompt)
        return dict(self._extracted)

    def execute(self, **kwargs):
        self.calls.append(kwargs)
        return {"success": True, "output": "ok", "data": {}}


def _recorder_with_plan(extracted=None) -> _Recorder:
    skill = _Recorder(extracted=extracted)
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


class TestCatalogMatchesReality:
    """A catalog entry with no handler is a promise the extractor will keep
    and the skill will break; a handler with no entry is invisible to the
    extraction prompt."""

    def test_road_trip_catalog_matches_dispatch_and_enum(self):
        skill = _road_trip_skill()
        catalog = {entry.name for entry in ROAD_TRIP_CATALOG}
        dispatch = set(skill._action_handlers())
        enum = set(
            skill.get_tool_schema().parameters["properties"]["action"]["enum"]
        )
        assert catalog == dispatch == enum

    def test_flight_catalog_matches_dispatch_and_enum(self):
        skill = FlightPlannerSkill()
        catalog = {entry.name for entry in FLIGHT_CATALOG}
        enum = set(
            skill.get_tool_schema().parameters["properties"]["action"]["enum"]
        )
        # The dispatch dict lives inside execute; mirror its keys from the
        # catalog order the schema already proves matches.
        assert catalog == enum == {
            "search", "compare", "build_itinerary",
            "add_flight", "get_itinerary", "create_todos",
        }

    def test_every_entry_has_a_description(self):
        for catalog in (ROAD_TRIP_CATALOG, FLIGHT_CATALOG):
            for entry in catalog:
                assert entry.description, entry.name


class TestFollowupEligibility:
    """The clamp must be derived from the catalog, not hand-written."""

    def test_suggest_stay_is_followup_eligible(self):
        """The exact live bug: hotel requests were clamped to a full replan."""
        assert "suggest_stay" in _FOLLOWUP_ACTIONS
        assert "suggest_stay" in _road_trip_skill().followup_action_names()

    def test_the_derived_set_has_no_phantom_actions(self):
        """set_hotel and remove_suggestion had no handlers — a clamp that
        admitted them produced "Unknown action" instead of a safe fallback."""
        skill = _road_trip_skill()
        assert _FOLLOWUP_ACTIONS <= set(skill._action_handlers())

    def test_the_followup_set_is_derived_from_the_catalog(self):
        expected = frozenset(
            entry.name for entry in ROAD_TRIP_CATALOG if entry.followup_eligible
        )
        assert _FOLLOWUP_ACTIONS == expected

    def test_core_edits_stay_eligible(self):
        for action in ("plan", "add_stop", "remove_stop",
                       "choose_stay", "choose_scope"):
            assert action in _FOLLOWUP_ACTIONS, action

    def test_view_and_archive_actions_are_not_followup_eligible(self):
        for action in ("get_plan", "get_table", "list_plans", "load_plan",
                       "archive_plan", "revisions", "create_todos",
                       "active_plan"):
            assert action not in _FOLLOWUP_ACTIONS, action


class TestTheHotelRequestIsNoLongerClamped:
    """End-to-end through the follow-up path with a stubbed extractor."""

    def test_suggest_stay_survives_the_clamp(self):
        skill = _recorder_with_plan(extracted={"action": "suggest_stay"})
        skill.execute_from_query(
            "find a hotel for the second night near Scranton")

        assert skill.calls, "the planner was never called"
        assert skill.calls[0]["action"] == "suggest_stay"

    def test_a_phantom_action_falls_back_to_plan(self):
        """A name the extractor invents must not reach execute."""
        skill = _recorder_with_plan(extracted={"action": "set_hotel"})
        skill.execute_from_query("book us the Marriott")
        assert skill.calls[0]["action"] == "plan"

    def test_an_unknown_action_still_falls_back_to_plan(self):
        skill = _recorder_with_plan(extracted={"action": "delete_everything"})
        skill.execute_from_query("change that to 5 hours a day")
        assert skill.calls[0]["action"] == "plan"


class TestTheFollowupPromptOffersTheCatalog:
    """The follow-up extractor must see intent-shaped actions with examples,
    and must NOT see actions the clamp would discard."""

    def test_the_prompt_names_followup_actions_with_examples(self):
        skill = _recorder_with_plan(extracted={})
        skill.execute_from_query("find a hotel for the second night")

        assert skill.prompts, "extraction never ran"
        prompt = skill.prompts[0]
        assert "suggest_stay" in prompt
        assert "find a hotel for the second night near Scranton" in prompt
        assert "add_stop" in prompt

    def test_the_prompt_excludes_ineligible_actions(self):
        skill = _recorder_with_plan(extracted={})
        skill.execute_from_query("extend the driving day on day 2")

        prompt = skill.prompts[0]
        # get_table is real, dispatchable, and meaningless as a follow-up
        # edit — offering it invites the extractor to pick a name the clamp
        # will discard.
        assert "get_table" not in prompt
        assert "archive_plan" not in prompt

    def test_the_prompt_still_carries_the_non_action_parameters(self):
        skill = _recorder_with_plan(extracted={})
        skill.execute_from_query("make it 6.5 hours a day")
        assert "max_drive_hours_per_day" in skill.prompts[0]

    def test_extend_day_two_maps_to_the_replan(self):
        """'Extend the driving day on day 2' has no dedicated action — it is
        a re-cut, and the catalog's plan entry says so with an example."""
        plan_entry = next(e for e in ROAD_TRIP_CATALOG if e.name == "plan")
        assert any("extend" in ex for ex in plan_entry.examples)


class TestBaseExtractionUsesTheCatalog:
    """The base ``execute_from_query`` path (no active plan / first message)
    must render the catalog too."""

    def test_a_catalogued_skill_gets_action_shaped_extraction(self):
        skill = _Recorder(extracted={"action": "plan"})
        # No active plan: base execute_from_query runs.
        skill._current_plan = {}
        skill._current_trip_plan = None
        skill._restore_current_plan = lambda: None
        skill.execute_from_query("plan a trip to Miami")

        assert skill.prompts
        prompt = skill.prompts[0]
        assert "Available actions" in prompt
        assert "plan a trip from Baltimore to Raleigh" in prompt
        # The action property must not be double-listed under parameters.
        assert "  - action:" not in prompt

    def test_a_skill_without_a_catalog_keeps_the_old_prompt(self):
        class _Bare(SkillPlugin):
            name = "bare"
            description = "bare skill"

            def get_tool_schema(self):
                from src.core.contracts import SkillSchema

                return SkillSchema(
                    name=self.name,
                    description=self.description,
                    parameters={
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "enum": ["create"],
                                "description": "create a thing",
                            },
                        },
                        "required": ["action"],
                    },
                )

            def execute(self, **kwargs):
                return {"success": True, "output": "ok", "data": None}

        prompts: list[str] = []

        class _RecorderBare(_Bare):
            def _extract_params_via_analysis(self, prompt):
                prompts.append(prompt)
                return {"action": "create"}

        _RecorderBare().execute_from_query("do the thing")
        assert prompts
        assert "Available parameters" in prompts[0]
        assert "  - action: create a thing" in prompts[0]


class TestCatalogFormatting:

    def test_examples_are_rendered_inline(self):
        entry = ActionCatalogEntry(
            "suggest_stay",
            "offer hotels near where a day ends",
            examples=("find a hotel near Scranton",),
        )
        block = SkillPlugin._format_action_catalog([entry])
        assert "suggest_stay" in block
        assert '"find a hotel near Scranton"' in block

    def test_an_entry_without_examples_has_no_empty_parens(self):
        entry = ActionCatalogEntry("plan", "make a plan")
        block = SkillPlugin._format_action_catalog([entry])
        assert "(e.g." not in block


class TestSchemaDescriptionIsCatalogShaped:

    def test_road_trip_schema_description_mentions_suggest_stay_intent(self):
        schema = _road_trip_skill().get_tool_schema()
        description = schema.parameters["properties"]["action"]["description"]
        assert "suggest_stay" in description
        assert "hotels near where a day ends" in description

    def test_flight_schema_description_comes_from_the_catalog(self):
        schema = FlightPlannerSkill().get_tool_schema()
        description = schema.parameters["properties"]["action"]["description"]
        for entry in FLIGHT_CATALOG:
            assert entry.name in description
            assert entry.description in description
