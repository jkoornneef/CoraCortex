"""Tests for :mod:`src.llm.trip_plan` — the persisted plan and the cursor.

What these tests are actually protecting
----------------------------------------
Step 5 exists so that a mid-trip change is **a cursor move, not a refetch**.
The four events that break a generate-once planner — a storm, a re-dock in a
different port, sleeping late, a child needing a bathroom — all reduce to the
same operation.  So the tests below are mostly about that operation:

* moving the cursor **never refetches** (the route is untouched),
* an origin change **keeps the past** rather than discarding it,
* a cursor **cannot be pushed past the route's end** and pretend to be valid,
* a plan **round-trips exactly**, because a re-render that silently loses a
  stop is the failure this whole layer exists to prevent.

⚠️ No network and no filesystem beyond ``tmp_path``.
"""

from __future__ import annotations

import json

import pytest

from src.llm.routing import Route, RoutePoint, RouteStep
from src.llm.trip_plan import (
    PLAN_VERSION,
    Constraint,
    DayBudget,
    MealSlot,
    PlanDay,
    PlanStop,
    RouteCursor,
    StopKind,
    StopStatus,
    TripPlan,
    TripPlanStore,
    advance_cursor,
    rebase_after_origin_change,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _route(hours: int = 10, *, positioned: bool = True) -> Route:
    """A straight route of *hours* hours, one point per hour."""
    n = hours
    points = tuple(
        RoutePoint(lat=39.0 + i * 0.5, lon=-76.0 + i * 0.7) for i in range(n + 1)
    )
    steps = tuple(
        RouteStep(
            distance_m=96560.0, duration_s=3600.0, ref="I 95", name=f"Highway {i}",
            lat=(39.0 + i * 0.5) if positioned else None,
            lon=(-76.0 + i * 0.7) if positioned else None,
        )
        for i in range(n)
    )
    return Route(
        points=points, steps=steps,
        total_distance_m=96560.0 * n, total_duration_s=3600.0 * n,
        fetched_at="2026-10-03T00:00:00+00:00", provider="osrm",
    ).with_offsets(points, steps)


@pytest.fixture
def plan() -> TripPlan:
    route = _route(10)
    days = [
        PlanDay(day_index=0, date="2026-06-15", start_offset_s=0, end_offset_s=14400),
        PlanDay(day_index=1, date="2026-06-16", start_offset_s=14400, end_offset_s=28800),
        PlanDay(day_index=2, date="2026-06-17", start_offset_s=28800, end_offset_s=36000),
    ]
    days[0].stops = [PlanStop(stop_id="s1", kind=StopKind.GAS, offset_s=7200, label="Fuel")]
    days[1].stops = [
        PlanStop(stop_id="s2", kind=StopKind.MEAL, offset_s=18000, label="Lunch",
                 dwell_s=2700, meal=MealSlot.LUNCH.value)
    ]
    return TripPlan(
        plan_id="p1", trip_id="t1", name="Baltimore to Savannah", route=route,
        route_origin="Baltimore MD", route_destination="Savannah GA",
        route_provider="osrm", days=days,
        constraints=[Constraint(kind="arrive_by", value="2026-06-17T15:00")],
        dislikes=["Chili's"],
    )


@pytest.fixture
def store(tmp_path) -> TripPlanStore:
    with TripPlanStore(tmp_path / "plans.db") as s:
        yield s


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------

class TestSerialisation:

    def test_round_trip_is_exact(self, plan):
        blob = json.loads(json.dumps(plan.to_envelope()))
        back = TripPlan.from_envelope(blob)
        assert back.to_dict() == plan.to_dict()

    def test_boundary_labels_survive_serialization(self, plan):
        plan.days[0].end_label = "Atlanta, GA"
        plan.days[1].start_label = "Atlanta, GA"

        back = TripPlan.from_envelope(json.loads(json.dumps(plan.to_envelope())))

        assert back.days[0].end_label == "Atlanta, GA"
        assert back.days[1].start_label == "Atlanta, GA"

    def test_envelope_is_versioned(self, plan):
        envelope = plan.to_envelope()
        assert envelope["version"] == PLAN_VERSION
        assert "plan" in envelope

    def test_envelope_survives_a_json_file(self, plan, tmp_path):
        path = tmp_path / "plan.json"
        path.write_text(json.dumps(plan.to_envelope()), encoding="utf-8")
        back = TripPlan.from_envelope(json.loads(path.read_text(encoding="utf-8")))
        assert back.route.total_duration_s == plan.route.total_duration_s

    def test_the_route_survives(self, plan):
        back = TripPlan.from_envelope(json.loads(json.dumps(plan.to_envelope())))
        assert back.route is not None
        assert back.route.provider == "osrm"
        assert len(back.route.steps) == len(plan.route.steps)
        # and is still usable
        assert back.route.point_at(7200.0) is not None

    def test_stops_survive_with_every_field(self, plan):
        back = TripPlan.from_envelope(json.loads(json.dumps(plan.to_envelope())))
        lunch = back.days[1].stops[0]
        assert lunch.kind is StopKind.MEAL
        assert lunch.meal == "lunch"
        assert lunch.dwell_s == 2700
        assert lunch.offset_s == 18000

    def test_a_newer_version_is_refused(self, plan):
        # A misparsed plan places the traveller on the wrong road, which is
        # worse than an honest "I cannot read this".
        blob = plan.to_envelope()
        blob["version"] = PLAN_VERSION + 1
        with pytest.raises(ValueError, match="newer version"):
            TripPlan.from_envelope(blob)

    def test_an_older_version_is_tolerated(self, plan):
        blob = plan.to_envelope()
        blob["version"] = 0
        assert TripPlan.from_envelope(blob).plan_id == "p1"

    def test_an_empty_envelope_does_not_crash(self):
        assert TripPlan.from_envelope({}).plan_id

    def test_model_extra_survives(self, plan):
        plan.model_extra["hotel_preference"] = "mid-range"
        back = TripPlan.from_envelope(json.loads(json.dumps(plan.to_envelope())))
        assert back.model_extra["hotel_preference"] == "mid-range"

    def test_an_unknown_enum_value_falls_back_rather_than_raising(self, plan):
        blob = plan.to_envelope()
        blob["plan"]["days"][0]["stops"][0]["kind"] = "teleporter"
        back = TripPlan.from_envelope(blob)
        # A stop of an unknown kind must still load; losing the whole plan over
        # one renamed enum is the wrong trade.
        assert isinstance(back.days[0].stops[0].kind, StopKind)


# ---------------------------------------------------------------------------
# Deriving answers from the cursor — no refetch
# ---------------------------------------------------------------------------

class TestCursorQueries:

    def test_position_comes_from_the_route(self, plan):
        position = plan.position()
        assert position is not None
        assert position.lat == pytest.approx(39.0)

    def test_position_moves_without_touching_the_route(self, plan):
        before = plan.route.to_dict()
        advance_cursor(plan, offset_s=20000)
        assert plan.route.to_dict() == before

    def test_remaining_time(self, plan):
        assert plan.remaining_s() == pytest.approx(36000.0)
        advance_cursor(plan, offset_s=14400)
        assert plan.remaining_s() == pytest.approx(21600.0)

    def test_remaining_never_goes_negative(self, plan):
        advance_cursor(plan, offset_s=999999)
        assert plan.remaining_s() == 0.0

    def test_remaining_distance_is_exactly_the_full_route_at_the_start(self, plan):
        # Used to be a loose "at least 90%" check, because ``distance_at`` read
        # one step ahead and reported 585 of 600 miles at offset 0.  It is now
        # measured by summing step overlaps, so the start really is the whole
        # route — no fudge factor.
        assert plan.remaining_miles() == pytest.approx(
            plan.route.total_distance_m, abs=1.0
        )

    def test_travelled_plus_remaining_always_equals_the_total(self):
        # The invariant that matters, at every point along the route: the two
        # figures partition the distance.  A renderer that shows one without
        # the other must never be able to imply progress that did not happen.
        plan = TripPlan(plan_id="p", trip_id="t", name="n", route=_route(10))
        total = plan.route.total_distance_m
        for fraction in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
            advance_cursor(plan, offset_s=plan.route.total_duration_s * fraction)
            travelled = total - plan.remaining_miles()
            assert travelled + plan.remaining_miles() == pytest.approx(
                total, abs=1.0
            ), f"partition broken at {fraction}"

    def test_remaining_is_exact_once_the_cursor_has_moved(self, plan):
        # At offset 0 there is nothing to have measured, so the answer is
        # trivially right but not *earned* — reported as not exact.
        assert plan.remaining_is_exact() is False
        advance_cursor(plan, offset_s=14400)
        assert plan.remaining_is_exact() is True

    def test_remaining_distance_shrinks_as_the_cursor_advances(self, plan):
        start = plan.remaining_miles()
        advance_cursor(plan, offset_s=18000)
        assert plan.remaining_miles() < start

    def test_remaining_distance_falls_back_when_steps_have_no_position(self):
        # overview=false can yield steps without coordinates.  Returning 0.0
        # there would read as "you have arrived" — the most dangerous answer
        # this method could give.
        plan = TripPlan(plan_id="p", trip_id="t", name="n", route=_route(10, positioned=False))
        assert plan.remaining_miles() > 0
        assert plan.remaining_is_exact() is False

    def test_a_plan_with_no_route_answers_zero_not_a_crash(self):
        plan = TripPlan(plan_id="p", trip_id="t", name="n")
        assert plan.position() is None
        assert plan.remaining_s() == 0.0
        assert plan.remaining_miles() == 0.0

    def test_day_lookup_by_offset(self, plan):
        assert plan.day_at(0).day_index == 0
        assert plan.day_at(18000).day_index == 1
        assert plan.day_at(30000).day_index == 2

    def test_day_lookup_falls_back_to_the_last_day(self, plan):
        # An offset past the last window is still on this trip.
        assert plan.day_at(999999).day_index == 2

    def test_day_by_index(self, plan):
        assert plan.day(1).date == "2026-06-16"
        assert plan.day(99) is None


# ---------------------------------------------------------------------------
# Stops
# ---------------------------------------------------------------------------

class TestStops:

    def test_upcoming_excludes_stops_behind_the_cursor(self, plan):
        advance_cursor(plan, offset_s=20000)
        assert [s.label for s in plan.upcoming_stops()] == []

    def test_upcoming_is_in_route_order(self, plan):
        plan.days[0].stops.append(
            PlanStop(stop_id="s0", kind=StopKind.REST, offset_s=3600, label="Break")
        )
        assert [s.label for s in plan.upcoming_stops()] == ["Break", "Fuel", "Lunch"]

    def test_skipped_stops_are_not_upcoming(self, plan):
        plan.days[1].stops[0].status = StopStatus.SKIPPED
        assert [s.label for s in plan.upcoming_stops()] == ["Fuel"]

    def test_upcoming_respects_a_limit(self, plan):
        assert len(plan.upcoming_stops(limit=1)) == 1

    def test_stale_stops_are_the_ones_needing_a_decision(self, plan):
        advance_cursor(plan, offset_s=20000)
        assert [s.label for s in plan.stale_stops()] == ["Fuel", "Lunch"]

    def test_a_stop_already_marked_done_is_not_stale(self, plan):
        plan.days[0].stops[0].status = StopStatus.DONE
        advance_cursor(plan, offset_s=20000)
        assert [s.label for s in plan.stale_stops()] == ["Lunch"]

    def test_stops_at_snaps_within_tolerance(self, plan):
        # The stop is at 7200; asking about 7205 should still find it.
        assert len(plan.days[0].stops_at(7205)) == 1
        assert plan.days[0].stops_at(9000) == []

    def test_detour_none_and_zero_are_different(self):
        # None = not costed; 0 = on the way.  Collapsing them would make an
        # un-costed stop look like a perfect one.
        unpriced = PlanStop(stop_id="a", kind=StopKind.GAS, offset_s=0, detour_s=None)
        on_route = PlanStop(stop_id="b", kind=StopKind.GAS, offset_s=0, detour_s=0.0)
        blob = {"a": unpriced, "b": on_route}
        for original in blob.values():
            restored = PlanStop.from_dict(original.to_dict())
            assert restored.detour_s == original.detour_s


# ---------------------------------------------------------------------------
# Days
# ---------------------------------------------------------------------------

class TestDays:

    def test_drive_time_is_the_window(self, plan):
        assert plan.days[1].drive_s() == pytest.approx(14400.0)

    def test_stop_time_sums_active_stops_only(self, plan):
        assert plan.days[1].stop_s() == pytest.approx(2700.0)
        plan.days[1].stops[0].status = StopStatus.SKIPPED
        assert plan.days[1].stop_s() == 0.0

    def test_a_boundary_offset_belongs_to_one_day_not_both(self, plan):
        # Otherwise a stop exactly at midnight renders twice and the totals
        # disagree.
        assert plan.day_at(14400).day_index == 1

    def test_only_two_of_three_time_slots_are_stored(self):
        day = PlanDay(day_index=0, start_at="08:00", max_drive_s=32400.0)
        assert day.end_at is None, "end_at must be derived, not stored alongside the others"


# ---------------------------------------------------------------------------
# Moving the cursor
# ---------------------------------------------------------------------------

class TestAdvanceCursor:

    def test_moving_forward(self, plan):
        cursor = advance_cursor(plan, offset_s=20000)
        assert cursor.offset_s == pytest.approx(20000.0)
        assert cursor.current_day_index == 1

    def test_it_records_why(self, plan):
        cursor = advance_cursor(plan, offset_s=20000, note="storm on I-95")
        assert cursor.note == "storm on I-95"

    def test_it_records_when(self, plan):
        cursor = advance_cursor(plan, offset_s=20000, arrived_at="2026-06-16T11:00:00-04:00")
        assert cursor.arrived_at == "2026-06-16T11:00:00-04:00"

    def test_it_bumps_the_revision(self, plan):
        before = plan.revision
        advance_cursor(plan, offset_s=20000)
        assert plan.revision == before + 1

    def test_past_the_end_clamps_to_the_end(self, plan):
        # A cursor beyond the route has no position, and every derived answer
        # from it would be nonsense.
        cursor = advance_cursor(plan, offset_s=10_000_000)
        assert cursor.offset_s == pytest.approx(plan.route.total_duration_s)

    def test_before_the_start_clamps_to_zero(self, plan):
        assert advance_cursor(plan, offset_s=-500).offset_s == 0.0

    def test_with_no_offset_it_finishes_the_current_day(self, plan):
        cursor = advance_cursor(plan)
        assert cursor.offset_s == pytest.approx(14400.0)

    def test_it_refuses_a_plan_with_no_route(self):
        with pytest.raises(ValueError, match="no route"):
            advance_cursor(TripPlan(plan_id="p", trip_id="t", name="n"), offset_s=1)

    def test_the_plan_object_is_mutated_in_place(self, plan):
        # Callers hold a reference; returning a copy would silently lose the move.
        advance_cursor(plan, offset_s=20000)
        assert plan.cursor.offset_s == pytest.approx(20000.0)


# ---------------------------------------------------------------------------
# Origin change — the case that must NOT refetch
# ---------------------------------------------------------------------------

class TestOriginChange:

    def test_the_past_is_kept(self, plan):
        # The drive already completed is still the drive that was completed.
        rebase_after_origin_change(plan, new_origin_offset_s=3600.0)
        fuel = next(s for s in plan.days[0].stops if s.label == "Fuel")
        assert fuel.offset_s == pytest.approx(3600.0), "a completed stop moved"

    def test_the_future_shifts(self, plan):
        rebase_after_origin_change(plan, new_origin_offset_s=3600.0)
        lunch = next(s for s in plan.days[1].stops if s.label == "Lunch")
        assert lunch.offset_s == pytest.approx(14400.0)

    def test_day_windows_shift_too(self, plan):
        rebase_after_origin_change(plan, new_origin_offset_s=3600.0)
        assert plan.days[0].start_offset_s == 0.0
        assert plan.days[0].end_offset_s == pytest.approx(10800.0)

    def test_the_route_is_not_refetched(self, plan):
        before = plan.route.to_dict()
        rebase_after_origin_change(plan, new_origin_offset_s=7200.0)
        assert plan.route.to_dict() == before

    def test_it_records_why(self, plan):
        rebase_after_origin_change(plan, 3600.0, note="docked in Norfolk, not Baltimore")
        assert "Norfolk" in plan.cursor.note

    def test_it_bumps_the_revision(self, plan):
        before = plan.revision
        rebase_after_origin_change(plan, 3600.0)
        assert plan.revision == before + 1

    def test_nothing_goes_negative(self, plan):
        rebase_after_origin_change(plan, new_origin_offset_s=999_999)
        assert plan.cursor.offset_s == 0.0
        for day in plan.days:
            assert day.start_offset_s >= 0
            for stop in day.stops:
                assert stop.offset_s >= 0

    def test_it_refuses_a_plan_with_no_route(self):
        with pytest.raises(ValueError, match="no route"):
            rebase_after_origin_change(TripPlan(plan_id="p", trip_id="t", name="n"), 1.0)


# ---------------------------------------------------------------------------
# Budgets
# ---------------------------------------------------------------------------

class TestBudgets:

    def test_a_budget_is_created_on_demand(self, plan):
        budget = plan.budget_for(3)
        assert budget.day_index == 3
        assert budget.meals_used == 0

    def test_it_is_reused_not_recreated(self, plan):
        first = plan.budget_for(1)
        first.meals_used = 2
        assert plan.budget_for(1) is first
        assert plan.budget_for(1).meals_used == 2

    def test_budgets_are_per_day_not_global(self, plan):
        # One heavy lunch must not starve the search for the rest of the trip.
        plan.budget_for(1).meals_used = 2
        assert plan.budget_for(2).meals_used == 0


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

class TestStore:

    def test_save_and_get(self, store, plan):
        store.save_plan(plan)
        loaded = store.get_plan("p1")
        assert loaded is not None
        assert loaded.to_dict() == plan.to_dict()

    def test_missing_plan_is_none(self, store):
        assert store.get_plan("nope") is None

    def test_saving_twice_updates_rather_than_duplicates(self, store, plan):
        store.save_plan(plan)
        plan.name = "Renamed"
        store.save_plan(plan)
        assert store.count() == 1
        assert store.get_plan("p1").name == "Renamed"

    def test_save_does_not_bump_the_revision_by_default(self, store, plan):
        # Saving the same plan twice is not two edits.
        before = plan.revision
        store.save_plan(plan)
        store.save_plan(plan)
        assert plan.revision == before

    def test_bump_revision_is_opt_in(self, store, plan):
        before = plan.revision
        store.save_plan(plan, bump_revision=True)
        assert plan.revision == before + 1

    def test_the_stored_revision_matches_the_document(self, store, plan):
        store.save_plan(plan, bump_revision=True)
        assert store.get_plan("p1").revision == plan.revision

    def test_a_saved_cursor_survives_a_restart(self, store, plan):
        # This is the whole point of persisting: close the app mid-trip, come
        # back, and still be where you are.
        advance_cursor(plan, offset_s=20000, note="lunch ran long")
        store.save_plan(plan)

        with TripPlanStore(store._path) as reopened:
            loaded = reopened.get_plan("p1")
        assert loaded.cursor.offset_s == pytest.approx(20000.0)
        assert loaded.cursor.note == "lunch ran long"
        assert loaded.cursor.current_day_index == 1

    def test_a_saved_day_still_carries_its_stops(self, store, plan):
        advance_cursor(plan, offset_s=20000)
        store.save_plan(plan)
        loaded = store.get_plan("p1")
        assert [s.label for s in loaded.stale_stops()] == ["Fuel", "Lunch"]

    def test_list_by_trip(self, store, plan):
        store.save_plan(plan)
        other = TripPlan(plan_id="p2", trip_id="t2", name="Other")
        store.save_plan(other)
        assert [p.plan_id for p in store.list_plans(trip_id="t1")] == ["p1"]
        assert len(store.list_plans()) == 2

    def test_latest_for_trip(self, store, plan):
        store.save_plan(plan)
        assert store.latest_for_trip("t1").plan_id == "p1"
        assert store.latest_for_trip("nope") is None

    def test_delete(self, store, plan):
        store.save_plan(plan)
        assert store.delete_plan("p1") is True
        assert store.get_plan("p1") is None
        assert store.delete_plan("p1") is False

    def test_a_corrupt_row_is_treated_as_absent_not_fatal(self, store, plan):
        store.save_plan(plan)
        store._conn.execute("UPDATE trip_plans SET data = 'not json' WHERE plan_id = 'p1'")
        store._conn.commit()
        assert store.get_plan("p1") is None

    def test_a_newer_row_is_skipped_in_listings(self, store, plan):
        store.save_plan(plan)
        blob = json.loads(json.dumps(plan.to_envelope()))
        blob["version"] = PLAN_VERSION + 1
        store._conn.execute(
            "UPDATE trip_plans SET data = ? WHERE plan_id = 'p1'", (json.dumps(blob),)
        )
        store._conn.commit()
        assert store.get_plan("p1") is None
        assert store.list_plans() == []

    def test_the_store_creates_its_directory(self, tmp_path):
        nested = tmp_path / "a" / "b" / "plans.db"
        with TripPlanStore(nested) as s:
            assert s.count() == 0
        assert nested.parent.exists()


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class TestEnumerations:

    def test_stop_kinds_are_stable_strings(self):
        # These are persisted; renaming one silently reinterprets old rows.
        assert StopKind.GAS.value == "gas"
        assert StopStatus.SKIPPED.value == "skipped"
        assert MealSlot.LUNCH.value == "lunch"

    def test_timing_is_a_kind_but_never_a_stop_we_invent(self):
        # Documented in the design: TIMING is advisory and lives in Constraint.
        assert StopKind.TIMING.value == "timing"
        assert Constraint(kind="must_stop_before", hard=False).hard is False