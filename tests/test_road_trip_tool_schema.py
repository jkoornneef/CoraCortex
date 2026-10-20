"""The tool schema and the dispatch table must not drift apart.

The road-trip skill grew actions for months while its **tool declaration**
stayed frozen at the original ten. `dispatch` accepted ``suggest_stay``,
``choose_stay``, ``choose_scope``, ``active_plan``, ``load_plan`` — and the LLM
could call **none** of them, because they were absent from the ``enum`` the
model is shown. Every keyword-routed path still worked, so all the wiring tests
passed and the capability was unreachable for the one caller that matters most:
a user typing "where should we stay?" on a trip the orchestrator had not yet
advanced to PREPARATION, which routes through tool-calling instead.

A tool's schema is its public API. Two lists describing the same set of actions
will drift unless a test compares them, so this compares them.

The parameters are checked the same way: ``execute`` forwards ``**kwargs`` to
the handler, so a parameter that exists on the handler but not in the schema is
a parameter the model cannot fill.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill


def _skill():
    from src.llm.trip_plan import TripPlanStore

    return RoadTripPlannerSkill(
        routing_service=object(),
        geocoding_service=object(),
        plan_store=TripPlanStore(":memory:"),
    )


def _declared_actions(skill) -> set[str]:
    # ``SkillSchema`` is a dataclass, not a dict — subscripting it raises
    # TypeError. The parameter dict lives on ``.parameters``.
    properties = skill.get_tool_schema().parameters.get("properties", {})
    return set(properties["action"]["enum"])


def _declared_params(skill) -> set[str]:
    return set(skill.get_tool_schema().parameters.get("properties", {}))


class TestActionsMatchTheDispatchTable:

    def test_every_dispatchable_action_is_declared(self):
        # The gap this file exists for. An action in ``dispatch`` but missing
        # from the enum is callable by internal code and invisible to the model.
        skill = _skill()
        # Read the table without executing: ``execute`` requires a live plan.
        dispatchable = set(skill._action_handlers())
        missing = dispatchable - _declared_actions(skill)
        assert not missing, (
            f"{sorted(missing)} are callable but absent from the tool schema — "
            "the model can never select them"
        )

    def test_nothing_is_declared_that_cannot_be_dispatched(self):
        # The reverse direction: an enum entry with no handler is a promise the
        # model will keep and the skill will break.
        skill = _skill()
        orphan = _declared_actions(skill) - set(skill._action_handlers())
        assert not orphan, (
            f"{sorted(orphan)} are offered to the model but have no handler"
        )

    def test_the_new_actions_are_reachable_from_the_schema(self):
        skill = _skill()
        declared = _declared_actions(skill)
        for action in ("suggest_stay", "choose_stay", "choose_scope",
                       "active_plan", "load_plan", "estimate_eta",
                       "increase_day_driving"):
            assert action in declared, (
                f"{action} works when routed by keyword but the model cannot "
                "see it"
            )

    def test_increase_amount_is_a_declared_tool_parameter(self):
        assert "hours_more" in _declared_params(_skill())


class TestTheNewActionsAreDispatchable:

    def test_choose_scope_is_dispatchable(self):
        assert "choose_scope" in _skill()._action_handlers()

    def test_estimate_eta_measures_without_persisting_a_plan(self):
        class RoutingStub:
            def __init__(self):
                self.calls = []

            def route(self, origin, destination):
                self.calls.append((origin, destination))
                return SimpleNamespace(total_duration_s=2700)

        routing = RoutingStub()
        skill = RoadTripPlannerSkill(
            routing_service=routing,
            geocoding_service=object(),
        )
        skill._resolve_endpoint = lambda name: SimpleNamespace(
            lat=43.0 if name == "Whitby" else 44.0,
            lon=-79.0,
            display_name=name,
        )

        result = skill.execute(
            action="estimate_eta", origin="Whitby", destination="airport"
        )

        assert result["success"] is True
        assert result["data"]["duration_minutes"] == 45
        assert routing.calls == [((43.0, -79.0), (44.0, -79.0))]
        assert skill._current_plan == {}
        assert skill._current_trip_plan is None

    def test_remove_stop_accepts_a_reason(self):
        # The reason is what lets a stated closure be inferred, so a stated
        # closure does not also get asked about.
        skill = _skill()
        params = inspect.signature(skill._remove_stop).parameters
        assert "reason" in params, params.keys()

    def test_remove_stop_accepts_a_scope(self):
        skill = _skill()
        params = inspect.signature(skill._remove_stop).parameters
        assert "scope" in params, params.keys()


class TestTheSchemaParamsReachTheHandlers:
    """A declared parameter the handler does not accept is silently dropped."""

    @pytest.mark.parametrize("param", ["reason", "scope", "remember"])
    def test_remove_stop_params_are_declared(self, param):
        assert param in _declared_params(_skill())

    def test_choice_is_declared_for_the_choose_actions(self):
        # choose_stay / choose_scope are both driven by a free-text answer.
        assert "choice" in _declared_params(_skill())

    def test_ordered_route_points_are_declared(self):
        schema = _skill().get_tool_schema().parameters["properties"]
        assert schema["via_points"]["type"] == "array"
        assert schema["via_points"]["items"]["type"] == "string"

    def test_max_driving_days_is_declared(self):
        schema = _skill().get_tool_schema().parameters["properties"]
        assert schema["max_driving_days"]["type"] == "integer"
        assert schema["max_driving_days"]["minimum"] == 1

    def test_the_scope_enum_matches_the_ids_the_picker_sends(self):
        # The picker sends "scope:day|trip|all"; the schema says "day|trip|all".
        # If those drift, a model filling the schema produces an answer the
        # skill cannot resolve.
        from src.plugins.skills.road_trip_planner import (
            SCOPE_ALL,
            SCOPE_DAY,
            SCOPE_TRIP,
        )

        enum = (
            _skill().get_tool_schema().parameters["properties"]["scope"]["enum"]
        )
        assert set(enum) == {
            SCOPE_DAY.split(":")[1],
            SCOPE_TRIP.split(":")[1],
            SCOPE_ALL.split(":")[1],
        }, (enum, [SCOPE_DAY, SCOPE_TRIP, SCOPE_ALL])
