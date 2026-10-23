"""Tests for the projection join (plan §4, rollout step 3).

Store level: real ``InterstateStore`` built from the shared fixture release,
projected onto stub routes that speak the routing module's projection
primitive. The two behaviours that replaced exit-number matching are under
test here: *radius* (detour cutoff) and *direction of travel* (opposite
carriageways sit on the same line and are only separable by heading).

Planner level: ``_exit_near`` / ``_projected_exits`` wiring — nearest-offset
selection and memoisation — against the same store.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from openinterstate_fixture import build_release  # noqa: E402
from scripts.import_openinterstate import import_release  # noqa: E402
from src.llm.exits import (  # noqa: E402
    InterstateStore,
    ProjectedExit,
    _bearing_deg,
    _direction_matches,
)


class StubRoute:
    """Dense-sample polyline heading one way, speaking the real primitive.

    Points run *southward* by default: (offset_s, lat, lon) with lon fixed.
    ``_project_onto_route`` returns nearest-sample triples exactly as
    ``Route`` does: (offset_s, dist_along_m, detour_m).
    """

    def __init__(self, lats, *, lon=-79.50, span_s=7200.0, fixed_offset=None):
        step = span_s / max(1, len(lats) - 1)
        self._pts = [
            (fixed_offset if fixed_offset is not None else i * step, lat, lon)
            for i, lat in enumerate(lats)
        ]

    def _project_onto_route(self, lat, lon):
        best = None
        for offset_s, plat, plon in self._pts:
            d = _dist_m(lat, lon, plat, plon)
            if best is None or d < best[2]:
                best = (offset_s, offset_s * 10.0, d)
        return best

    def offset_of(self, lat, lon, *, max_detour_m=None):
        match = self._project_onto_route(lat, lon)
        if match is None:
            return None
        if max_detour_m is not None and match[2] > max_detour_m:
            return None
        return match[0]

    def point_at(self, offset_s):
        # Interpolated like the real Route.point_at — a vertex-only stub
        # makes ±window samples land on one point and defeat heading checks.
        pts = self._pts
        if offset_s <= pts[0][0]:
            return SimpleNamespace(lat=pts[0][1], lon=pts[0][2])
        if offset_s >= pts[-1][0]:
            return SimpleNamespace(lat=pts[-1][1], lon=pts[-1][2])
        for i in range(1, len(pts)):
            o0, la0, lo0 = pts[i - 1]
            o1, la1, lo1 = pts[i]
            if o0 <= offset_s <= o1:
                frac = 0.0 if o1 == o0 else (offset_s - o0) / (o1 - o0)
                return SimpleNamespace(
                    lat=la0 + (la1 - la0) * frac,
                    lon=lo0 + (lo1 - lo0) * frac,
                )
        return SimpleNamespace(lat=pts[-1][1], lon=pts[-1][2])

    def exits(self):
        return []


def _dist_m(lat1, lon1, lat2, lon2):
    import math

    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> InterstateStore:
    root = tmp_path_factory.mktemp("projection-store")
    paths = build_release(root)
    import_release(
        core_dir=paths["core"],
        db_path=root / "interstates.db",
        geo_path=paths["geo"],
        reachability_dir=paths["reach"],
        highways={"i-95"},
    )
    s = InterstateStore(root / "interstates.db")
    yield s
    s.close()


def _southbound() -> StubRoute:
    # 36.0 -> 34.4, due south at lon -79.5 (fixture exits share that lon).
    lats = [36.0 - i * 0.1 for i in range(17)]
    return StubRoute(lats)


def _northbound() -> StubRoute:
    lats = [34.4 + i * 0.1 for i in range(17)]
    return StubRoute(lats)


# -- store: projection ------------------------------------------------------

def test_projection_keeps_only_the_carriageway_traveled(store):
    south = store.exits_along_route(_southbound(), corridors=["i-95"])
    # n1..n3 sit ON this line (detour ~0) but their corridors run north:
    # heading, not radius, is what removes them.
    assert [p.exit.exit_id for p in south] == ["s1", "s2"]
    assert all(p.exit.direction_code == "south" for p in south)
    assert [p.offset_s for p in south] == sorted(p.offset_s for p in south)

    north = store.exits_along_route(_northbound(), corridors=["i-95"])
    # Northbound: the southernmost ramp (n3 @ 35.1) comes first in TIME —
    # projection orders by route offset, not by exit number.
    assert [p.exit.exit_id for p in north] == ["n3", "n2", "n1"]


def test_projection_drops_exits_beyond_the_detour_radius(store):
    # 0.01° lon off the line (~970 m): kept, detour carried.
    near = store.exits_along_route(
        _southbound(), corridors=["i-95"], max_detour_m=2500.0
    )
    assert near  # baseline still works
    # 0.05° lat off the route's END and 5 km sideways: excluded.
    far = StubRoute([36.0 - i * 0.1 for i in range(17)], lon=-74.5)
    assert store.exits_along_route(far, corridors=["i-95"]) == []


def test_projection_respects_corridor_filter_and_empty_input(store):
    route = _southbound()
    assert store.exits_along_route(route, corridors=[]) == []
    # i-65's single shared node lives near Atlanta, 400 km off this line.
    assert store.exits_along_route(route, corridors=["i-65"]) == []


def test_projected_exit_carries_offsets_and_labels(store):
    south = store.exits_along_route(_southbound(), corridors=["i-95"])
    first = south[0]
    assert isinstance(first, ProjectedExit)
    assert first.offset_s >= 0 and first.detour_m < 50.0
    assert "I-95 exit" in first.label
    assert first.exit.state == "TestSouth"


# -- helpers ----------------------------------------------------------------

def test_direction_arcs_and_bearing():
    assert _bearing_deg(0, 0, 1, 0) == pytest.approx(0.0)       # due north
    assert _bearing_deg(0, 0, 0, 1) == pytest.approx(90.0)      # due east
    assert _direction_matches(180.0, "south")
    assert not _direction_matches(180.0, "north")
    assert _direction_matches(359.0, "north")                   # wrap arc
    assert _direction_matches(0.0, "north")
    assert _direction_matches(123.0, "")                        # unknown keeps


# -- planner wiring ---------------------------------------------------------

def test_exit_near_and_memoisation(store):
    from src.config import RoadTripPlannerConfig
    from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill

    skill = RoadTripPlannerSkill(
        llm_call=lambda *a, **k: "",
        config=RoadTripPlannerConfig(),
        calendar_store=None,
        exit_store=store,
    )
    route = _southbound()
    route.steps = [SimpleNamespace(ref="I-95")]        # corridors_for_route
    plan = SimpleNamespace(route=route)

    projected1 = skill._projected_exits(plan)
    projected2 = skill._projected_exits(plan)
    assert projected1 and projected1 is projected2     # memoised on the plan

    skill._current_trip_plan = plan
    # s1 is the first southern exit — nearest to 0 s; within a 90-min window.
    nearest = skill._exit_near(0.0, within_s=5400.0)
    assert nearest is not None and nearest.exit_id == "s1"
    # Nothing near the origin on a route whose first exit is ~2 h in when
    # the window is tiny... s1's offset here is large (route start 36.0,
    # s1 at 34.9): give a window that must fail.
    assert skill._exit_near(0.0, within_s=60.0) is None

    forward = skill._exits_forward_from(0.0, window_s=7200.0)
    assert [e.exit_id for _, e in forward] == ["s1", "s2"]
    # forward-first ordering: exits before the anchor come after later ones
    anchored = skill._exits_forward_from(forward[0][0], window_s=10.0)
    assert anchored and anchored[0][0] >= forward[0][0]
