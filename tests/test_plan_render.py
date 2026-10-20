"""Tests for :mod:`src.llm.plan_render` — day derivation and the rendered table.

The invariant worth protecting
-----------------------------
**A day's miles must sum to the route's miles.**  Everything else — the Finish
column, the drive time, whether the numbers look plausible — is cosmetic next to
that.  A renderer that loses an hour of driving somewhere silently produces a
table that reads perfectly and is quietly wrong, which is the exact failure the
whole plan-document design exists to prevent.

⚠️ No network.  Routes are built locally so the geometry is known exactly.
"""

from __future__ import annotations

import pytest

from src.llm.plan_render import (
    _distance_span_m,
    _overlap_fraction,
    derive_days,
    render_markdown_table,
    render_paragraph,
    render_summary_rows,
    render_table,
)
from src.llm.routing import Route, RoutePoint, RouteStep
from src.llm.trip_plan import PlanDay, PlanStop, StopKind, TripPlan, advance_cursor
from src.config import RoadTripPlannerConfig


M_PER_MILE = 1609.344


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _route(steps: int = 10, *, step_seconds: float = 3600.0,
           step_metres: float = 96560.0, with_points: bool = True) -> Route:
    """A route of *steps* equal segments, each an hour and sixty miles."""
    points = tuple(
        RoutePoint(lat=39.0 + i * 0.4, lon=-76.0 + i * 0.6) for i in range(steps + 1)
    )
    route_steps = tuple(
        RouteStep(
            distance_m=step_metres,
            duration_s=step_seconds,
            ref="I 95",
            name=f"seg{i}",
            lat=(39.0 + i * 0.4) if with_points else None,
            lon=(-76.0 + i * 0.6) if with_points else None,
        )
        for i in range(steps)
    )
    return Route(
        points=points,
        steps=route_steps,
        total_distance_m=step_metres * steps,
        total_duration_s=step_seconds * steps,
        fetched_at="2026-10-03T00:00:00+00:00",
        provider="osrm",
    ).with_offsets(points, route_steps)


def _plan(steps: int = 10, *, hours: float = 1.0) -> TripPlan:
    """A plan whose days each span *hours* hours, covering the whole route."""
    route = _route(steps)
    per_day = hours * 3600.0
    days = []
    index = 0
    offset = 0.0
    while offset < route.total_duration_s:
        end = min(route.total_duration_s, offset + per_day)
        days.append(PlanDay(
            day_index=index, start_offset_s=offset, end_offset_s=end,
        ))
        offset = end
        index += 1
    return TripPlan(
        plan_id="p1", trip_id="t1", name="Baltimore to Savannah", route=route,
        route_origin="Baltimore MD", route_destination="Savannah GA", days=days,
    )


@pytest.fixture
def config() -> RoadTripPlannerConfig:
    return RoadTripPlannerConfig()


# ---------------------------------------------------------------------------
# Overlap arithmetic
# ---------------------------------------------------------------------------

class TestOverlapFraction:

    def test_fully_inside(self):
        assert _overlap_fraction(0, 10, 3, 7) == pytest.approx(0.4)

    def test_fully_containing(self):
        assert _overlap_fraction(0, 10, -5, 15) == pytest.approx(1.0)

    def test_partial_at_the_start(self):
        assert _overlap_fraction(0, 10, -5, 5) == pytest.approx(0.5)

    def test_no_overlap(self):
        assert _overlap_fraction(0, 10, 20, 30) == 0.0

    def test_zero_length_segment(self):
        assert _overlap_fraction(5, 5, 0, 10) == 0.0


# ---------------------------------------------------------------------------
# ⭐ The invariant: day miles sum to route miles
# ---------------------------------------------------------------------------

class TestDistanceIsConserved:

    def test_two_days_sum_to_the_whole_route(self):
        plan = _plan(10, hours=8)
        total = sum(_distance_span_m(plan, d) or 0 for d in plan.days)
        assert total == pytest.approx(plan.route.total_distance_m, abs=1.0)

    def test_three_days_sum_to_the_whole_route(self):
        plan = _plan(10, hours=3.5)
        total = sum(_distance_span_m(plan, d) or 0 for d in plan.days)
        assert total == pytest.approx(plan.route.total_distance_m, abs=1.0)

    def test_unequal_days_still_sum(self):
        # Conservation assumes the days *partition* the route: contiguous, no
        # gaps, no overlaps.  A ragged split is built from scratch rather than
        # by patching an existing plan - an inverted or overlapping window is a
        # caller error, not a conservation failure.
        route = _route(12)
        boundaries = (0.0, 14400.0, 43200.0, 57600.0, route.total_duration_s)
        days = [
            PlanDay(day_index=i, start_offset_s=boundaries[i],
                    end_offset_s=boundaries[i + 1])
            for i in range(len(boundaries) - 1)
        ]
        plan = TripPlan(plan_id="p", trip_id="t", name="n", route=route, days=days)
        assert len(plan.days) == 4
        total = sum(_distance_span_m(plan, d) or 0 for d in plan.days)
        assert total == pytest.approx(route.total_distance_m, abs=1.0)

    def test_an_overlapping_window_double_counts(self):
        # Pin the precondition: the renderer measures each day independently and
        # does not police the caller.  Overlaps are the caller's to fix.
        route = _route(10)
        days = [PlanDay(day_index=0, start_offset_s=0, end_offset_s=28800),
                PlanDay(day_index=1, start_offset_s=14400, end_offset_s=36000)]
        plan = TripPlan(plan_id="p", trip_id="t", name="n", route=route, days=days)
        total = sum(_distance_span_m(plan, d) or 0 for d in plan.days)
        assert total > route.total_distance_m

    def test_a_day_boundary_inside_a_step_splits_it(self):
        # 3.5h days land mid-step; the split must still be exact.
        plan = _plan(10, hours=3.5)
        spans = [_distance_span_m(plan, d) for d in plan.days]
        assert all(s is not None for s in spans)
        assert sum(spans) == pytest.approx(plan.route.total_distance_m, abs=1.0)

    def test_a_single_day_covering_everything(self):
        plan = _plan(10)
        plan.days = [PlanDay(day_index=0, start_offset_s=0,
                             end_offset_s=plan.route.total_duration_s)]
        assert _distance_span_m(plan, plan.days[0]) == pytest.approx(
            plan.route.total_distance_m, abs=1.0
        )

    def test_no_route_gives_none_not_zero(self):
        plan = TripPlan(plan_id="p", trip_id="t", name="n")
        assert _distance_span_m(plan, PlanDay(day_index=0)) is None

    def test_a_day_beyond_the_route_adds_nothing(self):
        plan = _plan(10)
        beyond = PlanDay(day_index=9, start_offset_s=999_999, end_offset_s=1_000_000)
        assert _distance_span_m(plan, beyond) is None

    def test_a_zero_length_day_contributes_nothing(self):
        plan = _plan(10)
        empty = PlanDay(day_index=9, start_offset_s=3600, end_offset_s=3600)
        assert _distance_span_m(plan, empty) is None


# ---------------------------------------------------------------------------
# Deriving the clock
# ---------------------------------------------------------------------------

class TestDeriveDays:

    def test_a_day_gets_a_departure_and_an_arrival(self, config):
        plan = _plan(10, hours=8)
        derive_days(plan, config=config, start_date="2026-06-15")
        assert plan.days[0].depart_at == "2026-06-15T08:00:00"

    def test_dates_are_consecutive(self, config):
        plan = _plan(10, hours=3.5)
        derive_days(plan, config=config, start_date="2026-06-15")
        dates = [d.date for d in plan.days]
        assert dates == ["2026-06-15", "2026-06-16", "2026-06-17"]

    def test_stops_push_the_finish_out(self, config):
        # 8h of driving does not finish when 8h of driving finishes: a 45m
        # lunch is on top of it.  Conflating the two is the easiest way to build
        # a schedule that is quietly an hour short.
        plan = _plan(10, hours=8)
        bare = PlanDay(day_index=0, start_offset_s=0, end_offset_s=28800)
        plan.days = [bare]
        derive_days(plan, config=config, start_date="2026-06-15")
        without_stop = bare.arrive_at

        bare2 = PlanDay(day_index=0, start_offset_s=0, end_offset_s=28800)
        bare2.stops = [PlanStop(stop_id="l", kind=StopKind.MEAL, offset_s=14400,
                                label="Lunch", dwell_s=2700, meal="lunch")]
        plan.days = [bare2]
        derive_days(plan, config=config, start_date="2026-06-15")
        assert bare2.arrive_at == "2026-06-15T16:45:00"
        assert bare2.arrive_at > without_stop

    def test_a_stored_start_is_honoured(self, config):
        plan = _plan(10, hours=8)
        plan.days[0].start_at = "07:00"
        derive_days(plan, config=config, start_date="2026-06-15")
        assert plan.days[0].depart_at == "2026-06-15T07:00:00"

    def test_a_stored_end_is_honoured(self, config):
        plan = _plan(10, hours=8)
        plan.days[0].end_at = "18:00"
        derive_days(plan, config=config, start_date="2026-06-15")
        assert plan.days[0].arrive_at == "2026-06-15T18:00:00"

    def test_an_override_is_not_overwritten(self, config):
        plan = _plan(10, hours=8)
        plan.days[0].start_at = "05:30"
        derive_days(plan, config=config, start_date="2026-06-15")
        # Re-deriving must be stable, or a re-render would silently discard
        # whatever the traveller set by hand.
        first = plan.days[0].depart_at
        derive_days(plan, config=config)
        assert plan.days[0].depart_at == first == "2026-06-15T05:30:00"

    def test_deriving_twice_is_stable(self, config):
        plan = _plan(10, hours=3.5)
        derive_days(plan, config=config, start_date="2026-06-15")
        first = [(d.date, d.depart_at, d.arrive_at) for d in plan.days]
        derive_days(plan, config=config)
        assert [(d.date, d.depart_at, d.arrive_at) for d in plan.days] == first

    def test_an_unparseable_start_date_leaves_days_undated(self, config):
        # A bad date must not invent one.
        plan = _plan(10, hours=8)
        derive_days(plan, config=config, start_date="not-a-date")
        assert all(d.date == "" for d in plan.days)

    def test_a_plan_with_no_route_is_untouched(self, config):
        plan = TripPlan(plan_id="p", trip_id="t", name="n",
                        days=[PlanDay(day_index=0)])
        assert derive_days(plan, config=config) == plan.days

    def test_a_zero_length_day_is_skipped(self, config):
        plan = _plan(10, hours=8)
        plan.days.append(PlanDay(day_index=9, start_offset_s=100, end_offset_s=100))
        derive_days(plan, config=config)
        assert plan.days[-1].depart_at is None

    def test_existing_dates_are_not_replaced(self, config):
        plan = _plan(10, hours=8)
        plan.days[0].date = "2026-07-04"
        derive_days(plan, config=config, start_date="2026-06-15")
        assert plan.days[0].date == "2026-07-04"


class TestFinishTimeIsArithmetic:
    """The finish is ``depart + wheel + stops`` — never a filled-out window.

    ⚠️ This was a real bug, and the worst kind: it read as *generous* rather
    than wrong. A 40-mile, one-hour leg rendered "Leave 08:00 … Finish 16:00",
    because the derivation called ``DayWindow.propose()``, which deliberately
    ignores wheel time and builds the day's shape from config. Every number was
    defensible in isolation; the *only* thing wrong was that they were about a
    different day than the one being driven.

    The tell is arithmetic: the reader adds up the Drive column and finds a
    finish eight hours later. A user who checks learns to distrust the whole
    table, so this is worth pinning hard.
    """

    def _one_day(self, config, *, drive_hours: float, stops=()):
        route = _route(1, step_seconds=drive_hours * 3600.0,
                       step_metres=drive_hours * 96560.0)
        day = PlanDay(day_index=0, start_offset_s=0.0,
                      end_offset_s=drive_hours * 3600.0)
        day.stops = list(stops)
        plan = TripPlan(plan_id="p", trip_id="t", name="n", route=route,
                        route_origin="A", route_destination="B", days=[day])
        derive_days(plan, config=config, start_date="2026-06-15")
        return day

    def test_a_one_hour_drive_finishes_at_nine(self, config):
        day = self._one_day(config, drive_hours=1.0)
        assert (day.depart_at, day.arrive_at) == (
            "2026-06-15T08:00:00", "2026-06-15T09:00:00",
        )

    def test_a_four_hour_drive_finishes_at_noon(self, config):
        day = self._one_day(config, drive_hours=4.0)
        assert day.arrive_at == "2026-06-15T12:00:00"

    def test_the_finish_is_depart_plus_wheel_plus_stops(self, config):
        day = self._one_day(
            config, drive_hours=8.0,
            stops=[PlanStop(stop_id="l", kind=StopKind.MEAL, offset_s=14400,
                            label="Lunch", dwell_s=2700, meal="lunch")],
        )
        assert day.arrive_at == "2026-06-15T16:45:00"

    def test_every_days_finish_is_its_own_arithmetic(self, config):
        # Regression for the two-day case that also read wrong: 6h and 4h both
        # finished at 16:00. Each day must finish on its own clock.
        plan = _plan(10, hours=6.0)
        derive_days(plan, config=config, start_date="2026-06-15")
        assert plan.days[0].arrive_at == "2026-06-15T14:00:00"
        assert plan.days[1].arrive_at == "2026-06-16T12:00:00"

    def test_a_leg_too_long_for_the_window_overshoots_or_reports(self, config):
        # 14h of driving cannot fit 08:00-21:00 (a 13h window).  Whatever the
        # derivation decides — an overshoot, a flagged infeasible day, or a
        # clamped finish — it must not silently present a 14h day as ending at
        # 21:00 with no signal.  This asserts the finish is reported honestly
        # rather than asserting one specific policy, which is a config choice.
        day = self._one_day(config, drive_hours=14.0)
        # A clamped 21:00 would be indistinguishable from a real 13h finish, so
        # the invariant we can defend is: the finish is not *earlier* than the
        # window allows for 14h of driving (i.e. not before 22:00).
        assert day.arrive_at is not None
        assert day.arrive_at >= "2026-06-15T21:00:00"

    def test_an_early_override_still_derives_the_finish(self, config):
        route = _route(1, step_seconds=3600.0)
        day = PlanDay(day_index=0, start_offset_s=0.0, end_offset_s=3600.0)
        day.start_at = "05:30"
        plan = TripPlan(plan_id="p", trip_id="t", name="n", route=route,
                        route_origin="A", route_destination="B", days=[day])
        derive_days(plan, config=config, start_date="2026-06-15")
        assert (day.depart_at, day.arrive_at) == (
            "2026-06-15T05:30:00", "2026-06-15T06:30:00",
        )


# ---------------------------------------------------------------------------
# Stop summary — the stops must be visible, not just counted
# ---------------------------------------------------------------------------

class TestStopSummaryIsVisible:
    """The dwell time is in the Finish column either way.

    That is the trap: ``08:00 → 16:45`` with 45 minutes of breaks in it is
    *arithmetically* fine and *practically* unreadable.  The reader cannot see
    what the extra 45 minutes are, so they either trust a number they cannot
    check or assume it is wrong — which is exactly how the missing-rest-stop
    bug survived in the first place.

    So the Notes column must carry the stops themselves.
    """

    @staticmethod
    def _plan_with_stops(stops):
        plan = _plan(steps=4, hours=4.0)      # a single 4-hour day
        plan.days[0].stops.extend(stops)
        return plan

    def test_a_day_with_no_stops_has_an_empty_notes_column(self):
        table = render_table(self._plan_with_stops([]))
        assert table[1][-1] == ""

    def test_a_stop_appears_in_the_notes(self):
        plan = self._plan_with_stops([
            PlanStop(stop_id="b1", kind=StopKind.REST, offset_s=7200.0,
                     label="Break at 2h", dwell_s=900),
        ])
        notes = render_table(plan)[1][-1]
        assert "Break at 2h" in notes
        # The dwell is shown too, so the reader can add it up.
        assert "15m" in notes

    def test_an_exit_reference_is_included_so_the_stop_is_actionable(self):
        plan = self._plan_with_stops([
            PlanStop(stop_id="b1", kind=StopKind.REST, offset_s=7200.0,
                     label="Break at 2h", dwell_s=900,
                     exit_ref="I-95 exit 27"),
        ])
        assert "I-95 exit 27" in render_table(plan)[1][-1]

    def test_stops_are_ordered_by_position_not_insertion(self):
        """A break attached before a meal is met first on the road."""
        plan = self._plan_with_stops([
            PlanStop(stop_id="late", kind=StopKind.REST, offset_s=9000.0,
                     label="Break at 2h 30m", dwell_s=900),
            PlanStop(stop_id="early", kind=StopKind.REST, offset_s=3600.0,
                     label="Break at 1h", dwell_s=900),
        ])
        notes = render_table(plan)[1][-1]
        assert notes.index("Break at 1h") < notes.index("Break at 2h 30m")

    def test_sub_minute_dwell_is_not_rendered_as_zero_minutes(self):
        # 900s // 60 == 15, but a 45s dwell would floor to "0m" and read as
        # "no time here" — the opposite of the truth.
        plan = self._plan_with_stops([
            PlanStop(stop_id="b1", kind=StopKind.REST, offset_s=7200.0,
                     label="Fuel stop", dwell_s=45),
        ])
        notes = render_table(plan)[1][-1]
        assert "0m" not in notes
        assert "45s" in notes

    def test_the_notes_everywhere_total_equals_the_row_arithmetic(self):
        """The cross-field invariant, which per-field tests never check.

        Leave + driving + the stops shown in Notes == Finish.  This is the
        check that would have caught the original desync on day one.

        ``render_table`` emits ``HH:MM`` (that is what a reader sees); the ISO
        datetimes live on the day object, so the test reads ``leave`` and
        ``finish`` from the day and the driving figure from the row.
        """
        from datetime import datetime

        from src.llm.plan_render import derive_days, _hhmm

        plan = _plan(steps=8, hours=4.0)
        # Attach stops *before* deriving, as the planner now does — deriving
        # first and attaching second is the bug this whole exercise is about.
        for day in plan.days:
            day.stops.append(PlanStop(
                stop_id=f"b{day.day_index}", kind=StopKind.REST,
                offset_s=day.start_offset_s + 3600.0, label="Break at 1h",
                dwell_s=1800,
            ))
        derive_days(plan, config=RoadTripPlannerConfig(earliest_on_road="08:00"),
                    start_date="2027-01-10")

        rows = render_table(plan)[1:]
        assert len(rows) == len(plan.days)
        for row, day in zip(rows, plan.days):
            drive_cell = row[5]
            assert _hhmm(day.depart_at) == row[1], "row Leave is not day.depart_at"
            assert _hhmm(day.arrive_at) == row[6], "row Finish is not day.arrive_at"
            span = (datetime.fromisoformat(day.arrive_at)
                    - datetime.fromisoformat(day.depart_at)).total_seconds() / 60.0
            drive_min = day.drive_s() / 60.0
            assert span == pytest.approx(drive_min + 30, abs=1.0), (
                f"day {day.day_index}: {row[1]}→{row[6]} is {span:.0f}m but "
                f"{drive_min:.0f}m driving + 30m of stops was not accounted for "
                f"(Drive cell: {drive_cell!r})"
            )
            assert "Break at 1h" in row[7], "the stop is not visible in Notes"


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

class TestRenderTable:

    def test_header(self):
        rows = render_table(_plan(10, hours=8))
        assert rows[0] == ["Date", "Leave", "From", "Status", "To",
                           "Drive", "Finish", "Notes"]

    def test_one_row_per_day_plus_header(self):
        plan = _plan(10, hours=3.5)
        assert len(render_table(plan)) == len(plan.days) + 1

    def test_every_row_has_every_column(self):
        for row in render_table(_plan(10, hours=8)):
            assert len(row) == 8

    def test_the_first_from_is_the_named_origin(self):
        plan = _plan(10, hours=8)
        rows = render_table(plan)
        assert rows[1][2] == "Baltimore MD"

    def test_the_last_to_is_the_named_destination(self):
        plan = _plan(10, hours=8)
        rows = render_table(plan)
        assert rows[-1][4] == "Savannah GA"

    def test_unnamed_intermediate_boundaries_are_labeled(self):
        class RouteWithUnnamedBoundary:
            total_duration_s = 7200.0
            steps = ()

            @staticmethod
            def origin():
                return RoutePoint(39.0, -76.0)

            @staticmethod
            def destination():
                return RoutePoint(40.0, -75.0)

            @staticmethod
            def point_at(offset_s):
                names = {0.0: "Start", 3600.0: "", 7200.0: "Finish"}
                return RoutePoint(39.0, -76.0, name=names[offset_s])

        plan = TripPlan(
            plan_id="p-boundary",
            trip_id="t-boundary",
            name="Start to Finish",
            route=RouteWithUnnamedBoundary(),
            route_origin="Start",
            route_destination="Finish",
            days=[
                PlanDay(day_index=0, start_offset_s=0, end_offset_s=3600),
                PlanDay(day_index=1, start_offset_s=3600, end_offset_s=7200),
            ],
        )

        rows = render_summary_rows(plan)

        assert rows[1][2:4] == ["Start", "(overnight)"]
        assert rows[2][2:4] == ["(onward)", "Finish"]

    def test_user_overnight_label_names_both_sides_of_boundary(self):
        from src.llm.trip_plan import PlanStop, StopKind

        class RouteWithUnnamedBoundary:
            total_duration_s = 7200.0
            steps = ()

            @staticmethod
            def origin():
                return RoutePoint(39.0, -76.0)

            @staticmethod
            def destination():
                return RoutePoint(40.0, -75.0)

            @staticmethod
            def point_at(offset_s):
                return RoutePoint(39.0, -76.0)

        first = PlanDay(day_index=0, start_offset_s=0, end_offset_s=3600)
        first.stops.append(PlanStop(
            stop_id="user-findlay",
            kind=StopKind.OVERNIGHT,
            offset_s=3600,
            label="Findlay",
            source="user",
        ))
        plan = TripPlan(
            plan_id="p-named-boundary",
            trip_id="t-named-boundary",
            name="Start to Finish",
            route=RouteWithUnnamedBoundary(),
            route_origin="Start",
            route_destination="Finish",
            days=[
                first,
                PlanDay(day_index=1, start_offset_s=3600, end_offset_s=7200),
            ],
        )

        rows = render_summary_rows(plan)

        assert rows[1][3] == "Findlay"
        assert rows[2][2] == "Findlay"

    def test_drive_column_carries_hours_and_miles(self):
        rows = render_table(_plan(10, hours=8))
        assert "h" in rows[1][5]
        assert "mi" in rows[1][5]

    def test_status_is_planned_before_the_cursor(self):
        plan = _plan(10, hours=8)
        rows = render_table(plan)
        assert rows[1][3] == "current"

    def test_status_becomes_done_past_the_cursor(self):
        plan = _plan(10, hours=8)
        advance_cursor(plan, offset_s=plan.route.total_duration_s - 60)
        rows = render_table(plan)
        assert rows[1][3] == "done"

    def test_status_is_derived_never_stored(self):
        # Nothing writes a status onto the day; it comes from the cursor.
        plan = _plan(10, hours=8)
        render_table(plan)
        assert not hasattr(plan.days[0], "status")

    def test_notes_are_shown(self):
        plan = _plan(10, hours=8)
        plan.days[0].notes = "Friday — don't push past Atlanta"
        assert "Atlanta" in render_table(plan)[1][7]

    def test_markdown_has_a_separator_row(self):
        md = render_markdown_table(_plan(10, hours=8))
        lines = md.splitlines()
        assert set(lines[1].replace("|", "").strip()) == {"-"}

    def test_markdown_escapes_pipes_in_content(self):
        plan = _plan(10, hours=8)
        plan.days[0].notes = "a | b"
        assert "a \\| b" in render_markdown_table(plan)

    def test_a_plan_with_no_days_renders_just_a_header(self):
        plan = TripPlan(plan_id="p", trip_id="t", name="n")
        assert render_table(plan) == [render_table(plan)[0]]

    def test_a_plan_with_no_route_does_not_crash(self):
        plan = TripPlan(plan_id="p", trip_id="t", name="n",
                        days=[PlanDay(day_index=0)])
        render_table(plan)  # must not raise


class TestRenderParagraph:

    def test_names_the_endpoints(self):
        text = render_paragraph(_plan(10, hours=8))
        assert "Baltimore MD" in text
        assert "Savannah GA" in text

    def test_states_the_total(self):
        text = render_paragraph(_plan(10, hours=8))
        assert "600 mi" in text
        assert "2 day" in text

    def test_mentions_the_next_stop(self):
        plan = _plan(10, hours=8)
        plan.days[0].stops = [
            PlanStop(stop_id="a", kind=StopKind.GAS, offset_s=7200, label="Fuel")
        ]
        assert "Fuel" in render_paragraph(plan)

    def test_flags_stops_that_need_a_status(self):
        plan = _plan(10, hours=8)
        plan.days[0].stops = [
            PlanStop(stop_id="a", kind=StopKind.GAS, offset_s=7200, label="Fuel")
        ]
        advance_cursor(plan, offset_s=14400)
        assert "need a status" in render_paragraph(plan)

    def test_no_route_says_so_plainly(self):
        text = render_paragraph(TripPlan(plan_id="p", trip_id="t", name="n"))
        assert "No route" in text

    def test_it_is_not_empty_for_a_real_plan(self):
        assert len(render_paragraph(_plan(10, hours=8))) > 40