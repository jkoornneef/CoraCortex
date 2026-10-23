"""Detour activation — plan §5 cost ladder + plumbing (rollout step 4).

The dormant ``PlanStop.detour_s`` / venue-offer detour numbers go live here:
reachability first, route projection second, exit distance last, ``None``
never becoming 0.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm.route_places import _SURFACE_SPEED_M_S, estimate_detour_s  # noqa: E402


# -- the ladder -------------------------------------------------------------

def test_rung1_reachability_wins_over_every_guess():
    place = SimpleNamespace(
        reachability_s=120, distance_m=99999, lat=40.0, lon=-75.0,
    )
    assert estimate_detour_s(place) == 120


def test_rung2_route_projection_uses_surface_speed():
    class Route:
        def _project_onto_route(self, lat, lon):
            return (600.0, 6000.0, 100.0)  # offset_s, dist_along, detour_m

    place = SimpleNamespace(reachability_s=None, lat=40.0, lon=-75.0,
                            distance_m=99999)
    expected = round(100.0 * 2.0 / _SURFACE_SPEED_M_S)
    assert estimate_detour_s(place, route=Route()) == expected


def test_rung3_distance_from_exit_in_metres_then_miles():
    metres = SimpleNamespace(reachability_s=None, lat=None, lon=None,
                             distance_m=278.0, distance_mi=None)
    assert estimate_detour_s(metres) == round(278.0 * 2.0 / _SURFACE_SPEED_M_S)
    miles = SimpleNamespace(reachability_s=None, lat=None, lon=None,
                            distance_m=None, distance_mi=0.5)
    assert estimate_detour_s(miles) == round(0.5 * 1609.344 * 2.0
                                             / _SURFACE_SPEED_M_S)


def test_not_costed_is_none_never_zero():
    place = SimpleNamespace(reachability_s=None, lat=None, lon=None,
                            distance_m=None, distance_mi=None)
    assert estimate_detour_s(place) is None


def test_projection_failure_falls_through_to_distance_run():
    class BrokenRoute:
        def _project_onto_route(self, lat, lon):
            raise RuntimeError("no positions")

    place = SimpleNamespace(reachability_s=None, lat=40.0, lon=-75.0,
                            distance_m=500.0, distance_mi=None)
    assert estimate_detour_s(place, route=BrokenRoute()) == round(
        500.0 * 2.0 / _SURFACE_SPEED_M_S
    )


# -- stop lattice plumbing --------------------------------------------------

def test_lattice_proposal_carries_detour_s():
    from src.llm import stop_lattice

    def finder(request):
        return {
            "name": "Test Grill",
            "offset_s": (request.earliest_offset_s + request.latest_offset_s) / 2,
            "exit_ref": "27",
            "detour_s": 42,
        }

    proposals = stop_lattice.plan_day(
        depart_s=8 * 3600.0,
        drive_s=8 * 3600.0,
        interval_s=5400.0,
        break_dwell_s=900.0,
        meal_dwell={"lunch": 2700.0, "dinner": 3600.0},
        find_venue=finder,
    )
    meals = [p for p in proposals if p.kind == "meal" and p.found]
    assert meals, "the fixture finder should produce at least one meal"
    assert all(m.detour_s == 42 for m in meals)


def test_lattice_proposal_detour_defaults_to_none():
    from src.llm import stop_lattice

    def finder(request):
        return {
            "name": "No Data Diner",
            "offset_s": (request.earliest_offset_s + request.latest_offset_s) / 2,
            # no detour_s key: must read as not-costed, not 0
        }

    proposals = stop_lattice.plan_day(
        depart_s=8 * 3600.0,
        drive_s=8 * 3600.0,
        interval_s=5400.0,
        break_dwell_s=900.0,
        meal_dwell={"lunch": 2700.0, "dinner": 3600.0},
        find_venue=finder,
    )
    meals = [p for p in proposals if p.kind == "meal" and p.found]
    assert meals and all(m.detour_s is None for m in meals)


# -- stay offers ------------------------------------------------------------

def test_option_from_carries_detour():
    from src.llm.exits import Exit, ExitPlace
    from src.llm.stay_proposals import _option_from

    exit_ = Exit(highway="i-95", state="Virginia", exit_number="133")
    scored = ExitPlace(name="Hampton", category="lodging",
                       distance_mi=0.4, reachability_s=95)
    option = _option_from(scored, "1", exit_)
    assert option["detour_s"] == 95

    guessed = ExitPlace(name="Budget Inn", category="lodging",
                        distance_mi=0.5, reachability_s=None)
    assert _option_from(guessed, "2", exit_)["detour_s"] == round(
        0.5 * 1609.344 * 2.0 / _SURFACE_SPEED_M_S
    )


# -- PlanStop roundtrip -----------------------------------------------------

def test_plan_stop_detour_roundtrip():
    from src.llm.trip_plan import PlanStop, StopKind

    stop = PlanStop(stop_id="m1", kind=StopKind.MEAL, offset_s=100.0,
                    label="Lunch", detour_s=140)
    assert stop.to_dict()["detour_s"] == 140
    again = PlanStop.from_dict(stop.to_dict())
    assert again.detour_s == 140
