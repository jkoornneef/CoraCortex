"""Stops on a drive: meals at real clock times, breaks filling what's left.

The behaviour under test
------------------------
Breaks used to be placed on a pure interval lattice, and **meals were never
placed at all** — :class:`~src.llm.trip_plan.MealSlot` and
:class:`~src.config.MealTimes` existed with six configured durations, and
nothing read them.  A six-hour drive from 08:00 got breaks at 10:30 and 13:00
and no lunch.

The corrections being pinned here, all from the traveller:

1. *"A 6 hour drive, leaving at 8:00am, is 4 hours in at 12:00 — lunch time.
   You'll plan a lunch at 12:00 regardless of whether it's a 1 day or a 12 day
   drive."*  So a one-day trip gets a meal, and it is placed on the clock.

2. *"You need to find a venue and then plan the stops — a venue might be at
   12:10 or 12:30 and that may change your other morning (and afternoon) break
   times. If you have to have a 1:00 lunch, then you may only need 1 rest
   before dinner. If you have a 12:00 lunch I may need 2."*  So it is
   **venue-first**: the meal's position comes from the corpus, and the breaks
   are computed around it.  This is the load-bearing property.

3. *"1.5 hours driving time before break, any less is distracting."*  So a gap
   under 1.5 hours earns nothing.

4. *"a driving break should closely coincide with a lunch break and the two of
   them merge (a lunch break IS a rest stop)"*  So no five-minute stop twenty
   minutes after lunch.

5. Lunch slides between 12:00 and 13:00, dinner between 17:00 and 19:00 — the
   window, not a point.

## The test that caught a real regression

:class:`TestParityWithTheRouter` compares this against
``routing.suggest_breaks``.  The first draft used ``round`` where the router
uses ``floor``, so a 4.74 hour drive got two breaks here and one there — and
the day's arrival was fifteen minutes wrong for a stop that does not exist.
Nothing else in the suite noticed, because the arrival is only visible in a
rendered table.
"""

from __future__ import annotations

import pytest

from src.llm.stop_lattice import (
    DINNER_WINDOW_S,
    LUNCH_WINDOW_S,
    MIN_DRIVE_BEFORE_BREAK_S,
    MealRequest,
    _breaks_in,
    plan_day,
    plan_breaks_in_gaps,
)

DEPART_8AM = 8 * 3600
INTERVAL_2H5 = int(2.5 * 3600)


def _clock(depart_s: float, offset_s: float) -> str:
    total = int(depart_s + offset_s) % 86400
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}"


def _venue_at(hours: float, name: str = "The Place"):
    """A finder that answers every meal at *hours* past departure."""
    def finder(request: MealRequest):
        return {"name": name, "offset_s": hours * 3600}
    return finder


def _no_venue(request: MealRequest):
    return None


def _plan(drive_h: float, finder=_no_venue, depart_s: int = DEPART_8AM):
    return plan_day(
        depart_s=depart_s,
        drive_s=int(drive_h * 3600),
        interval_s=INTERVAL_2H5,
        break_dwell_s=15 * 60,
        meal_dwell={"lunch": 45 * 60, "dinner": 60 * 60},
        find_venue=finder,
    )


def _times(stops, depart_s: int = DEPART_8AM) -> list[str]:
    return [_clock(depart_s, s.offset_s) for s in stops]


# ---------------------------------------------------------------------------
# Correction 1 — a meal exists, on the clock
# ---------------------------------------------------------------------------

class TestAMealIsPlaced:
    def test_a_six_hour_drive_gets_lunch(self):
        """The headline defect: 6.2 hours from 08:00, and no lunch at all."""
        stops = _plan(6.21, _venue_at(4.0))

        meals = [s for s in stops if s.kind == "meal"]
        assert len(meals) == 1, "no meal was placed on a long drive"
        assert meals[0].meal == "lunch"
        assert _clock(DEPART_8AM, meals[0].offset_s) == "12:00"

    def test_lunch_lands_where_the_venue_is_not_at_an_ideal_time(self):
        """A venue at 12:30 puts lunch at 12:30.

        The window is 12:00-13:00 and the venue decides where inside it the
        meal falls, because the place is the thing that has to exist.
        """
        stops = _plan(6.21, _venue_at(4.5))
        lunch = next(s for s in stops if s.kind == "meal")

        assert _clock(DEPART_8AM, lunch.offset_s) == "12:30"
        assert lunch.name == "The Place"

    def test_a_later_lunch_is_respected_too(self):
        stops = _plan(6.21, _venue_at(5.0))
        lunch = next(s for s in stops if s.kind == "meal")
        assert _clock(DEPART_8AM, lunch.offset_s) == "13:00"

    def test_a_short_drive_gets_no_lunch(self):
        """A one-hour hop finishes before the window opens."""
        stops = _plan(1.0, _venue_at(4.0))
        assert not [s for s in stops if s.kind == "meal"]

    def test_a_meal_outside_the_driving_window_is_not_scheduled(self):
        """Dinner at 17:30 on a drive that ends at 17:00 is not scheduled."""
        stops = _plan(9.0, _venue_at(4.0))
        assert not [s for s in stops if s.meal == "dinner"]

    def test_the_windows_are_the_users(self):
        assert LUNCH_WINDOW_S == (12 * 3600, 13 * 3600)
        assert DINNER_WINDOW_S == (17 * 3600, 19 * 3600)


class TestNoBreakfast:
    def test_breakfast_is_never_scheduled(self):
        """"We assume they had breakfast before they started."

        A fifteen-minute stop at 07:15 for a meal already eaten is a stop that
        exists only to satisfy the planner.
        """
        stops = _plan(6.21, _venue_at(4.0))

        assert not [s for s in stops if s.meal == "breakfast"]
        assert not any("breakfast" in s.label().lower() for s in stops)

    def test_an_early_departure_reaches_no_meal_at_all(self):
        """A 06:00 start crosses no meal window before 12:00."""
        stops = _plan(6.0, _venue_at(4.0), depart_s=6 * 3600)
        assert not [s for s in stops if s.kind == "meal"]


# ---------------------------------------------------------------------------
# Correction 2 — venue first, breaks second
# ---------------------------------------------------------------------------

class TestTheVenueDecidesTheBreaks:
    def test_the_same_drive_plans_differently_for_a_different_lunch(self):
        """The load-bearing property, and the user's own example.

        *"If you have to have a 1:00 lunch, then you may only need 1 rest
        before dinner. If you have a 12:00 lunch I may need 2."*
        """
        early = [s for s in _plan(6.21, _venue_at(4.0)) if s.kind != "meal"]
        late = [s for s in _plan(6.21, _venue_at(5.0)) if s.kind != "meal"]

        assert len(late) > len(early), (
            "a later lunch must compress the afternoon, not leave it as it was"
        )

    def test_a_meal_with_no_venue_is_dropped_not_invented(self):
        """No reachable restaurant means no lunch stop.

        A lunch at 12:00 naming nowhere to eat is worse than no lunch stop: it
        occupies the clock without offering a choice.
        """
        stops = _plan(6.21, _no_venue)

        assert not [s for s in stops if s.kind == "meal"]
        assert stops, "the plain breaks should survive a dropped meal"

    def test_a_meal_without_a_name_is_dropped(self):
        """A venue with no name is not somewhere to eat."""
        def nameless(request: MealRequest):
            return {"name": "", "offset_s": 4.0 * 3600}

        stops = _plan(6.21, nameless)
        assert not [s for s in stops if s.kind == "meal"]

    def test_the_finder_is_asked_for_each_meal_separately(self):
        asked: list[str] = []

        def finder(request: MealRequest):
            asked.append(request.meal)
            return {"name": "X", "offset_s": request.earliest_offset_s}

        _plan(11.0, finder)
        assert asked == ["lunch", "dinner"]

    def test_the_request_carries_the_window_in_offsets(self):
        seen: list[tuple[float, float]] = []

        def finder(request: MealRequest):
            seen.append((request.earliest_offset_s, request.latest_offset_s))
            return {"name": "X", "offset_s": request.earliest_offset_s}

        _plan(6.21, finder)
        earliest, latest = seen[0]
        # 08:00 departure: 12:00 is 4h in, 13:00 is 5h in.
        assert earliest == 4 * 3600
        assert latest == 5 * 3600

    def test_the_meal_slide_allowance_is_an_hour_of_driving(self):
        """"There should be some sort of venue within a hour driving time." """
        from src.llm.stop_lattice import MEAL_SLIDE_S
        assert MEAL_SLIDE_S == 3600.0

    def test_break_reflow_uses_meals_and_user_breaks_as_fixed_anchors(self):
        breaks = plan_breaks_in_gaps(
            depart_s=DEPART_8AM,
            drive_s=8 * 3600,
            interval_s=INTERVAL_2H5,
            break_dwell_s=15 * 60,
            meal_anchors=[(3 * 3600, 45 * 60), (6 * 3600, 60 * 60)],
            fixed_breaks=[(1 * 3600, 15 * 60)],
        )

        assert [item.offset_s for item in breaks] == pytest.approx([
            2.125 * 3600, 4.875 * 3600,
        ])


# ---------------------------------------------------------------------------
# Correction 3 — 1.5 hours before a break is worth anything
# ---------------------------------------------------------------------------

class TestTheMinimumUsefulDrive:
    def test_the_threshold_is_the_users_figure(self):
        assert MIN_DRIVE_BEFORE_BREAK_S == 1.5 * 3600

    @pytest.mark.parametrize("gap_h,expected", [
        (1.0, 0), (1.4, 0),          # under it: distracting
        (1.5, 1), (2.0, 1), (2.5, 1),
        (4.74, 1),                    # matches the router; see parity test
        (5.0, 2), (5.5, 2), (7.0, 2),
    ])
    def test_gap_to_break_count(self, gap_h, expected):
        assert _breaks_in(
            gap_h * 3600, INTERVAL_2H5, MIN_DRIVE_BEFORE_BREAK_S) == expected

    def test_a_short_drive_gets_no_break_at_all(self):
        assert _plan(1.2, _no_venue) == []


# ---------------------------------------------------------------------------
# Correction 4 — a meal IS a rest stop
# ---------------------------------------------------------------------------

class TestTheMealIsTheBreak:
    def test_no_plain_break_lands_beside_a_meal(self):
        """A break twenty minutes after lunch is a rendering bug, not a stop."""
        stops = _plan(6.21, _venue_at(4.0))

        for meal in (s for s in stops if s.kind == "meal"):
            for rest in (s for s in stops if s.kind != "meal"):
                assert abs(rest.offset_s - meal.offset_s) > 20 * 60, (
                    f"break at {rest.clock} sits beside a meal at {meal.clock}"
                )

    def test_a_meal_serves_the_break_obligation(self):
        stops = _plan(6.21, _venue_at(4.0))
        assert all(s.serves_break for s in stops)

    def test_no_phantom_break_immediately_after_eating(self):
        """The gap after a meal is measured from its end, not its start.

        Counting from the start made a 12:30 lunch on a 6.2 hour drive produce
        a "break" at 13:21 — ninety minutes after eating, for fifteen minutes
        of pause.
        """
        stops = _plan(6.21, _venue_at(4.5))
        lunch = next(s for s in stops if s.kind == "meal")

        for stop in stops:
            if stop.offset_s > lunch.offset_s:
                assert stop.offset_s >= lunch.offset_s + lunch.dwell_s, (
                    f"{stop.clock} is inside the lunch at {lunch.clock}"
                )

    def test_no_stop_falls_inside_a_meals_dwell(self):
        stops = _plan(11.0, _venue_at(4.0))
        for meal in (s for s in stops if s.kind == "meal"):
            end = meal.offset_s + meal.dwell_s
            for other in stops:
                if other is meal:
                    continue
                assert not (meal.offset_s < other.offset_s < end), (
                    f"{other.clock} lands inside the {meal.meal} at {meal.clock}"
                )


# ---------------------------------------------------------------------------
# Parity — the test that caught the regression
# ---------------------------------------------------------------------------

class TestParityWithTheRouter:
    """This module must not disagree with ``routing.suggest_breaks``.

    Not a style concern.  The first draft rounded where the router floors, so
    a 4.74 hour drive got two breaks here and one there, and the day's arrival
    was fifteen minutes wrong for a stop that does not exist.  Nothing noticed:
    the arrival is only visible in a rendered table, and the one test asserting
    a time was the thing that broke.
    """

    @pytest.mark.parametrize("drive_h", [1.5, 2.4, 4.74, 6.0, 7.4, 9.9])
    def test_break_count_matches_the_routers_own_rule(self, drive_h):
        """The router places breaks at ``interval, 2*interval, ...`` while
        ``boundary < finish`` — so the count is ``floor(drive / interval)``."""
        expected = int((drive_h * 3600) // INTERVAL_2H5)
        if drive_h * 3600 >= MIN_DRIVE_BEFORE_BREAK_S and expected == 0:
            expected = 1  # the minimum-useful-drive rule, which the router lacks

        stops = _plan(drive_h, _no_venue)
        assert len(stops) == expected, (
            f"{drive_h}h: got {len(stops)} breaks, the router's rule gives "
            f"{expected}"
        )

    def test_a_break_at_the_destination_is_not_a_break(self):
        """Exactly on the interval boundary, the break is past the end."""
        stops = _plan(5.0, _no_venue)
        assert max(s.offset_s for s in stops) < 5.0 * 3600


# ---------------------------------------------------------------------------
# Clock handling
# ---------------------------------------------------------------------------

class TestTheClock:
    def test_a_late_departure_reaches_a_small_hour_number(self):
        """Leaving at 22:00 and driving past midnight gives 01:30, not 25:30."""
        stops = _plan(5.0, _no_venue, depart_s=22 * 3600)
        for stop in stops:
            assert 0 <= int(stop.clock[:2]) <= 23, stop.clock

    def test_the_clock_advances_with_the_offset(self):
        stops = _plan(6.0, _no_venue)
        assert _times(stops) == sorted(_times(stops))

    def test_a_lunch_before_noon_is_still_reported(self):
        """A 09:00 departure reaches a 12:00 lunch at three hours in."""
        stops = _plan(6.0, _venue_at(3.0), depart_s=9 * 3600)
        lunch = next(s for s in stops if s.kind == "meal")
        assert lunch.clock == "12:00"


# ---------------------------------------------------------------------------
# Labels — never invent a place
# ---------------------------------------------------------------------------

class TestLabels:
    def test_a_plain_break_names_no_place(self):
        stops = _plan(4.74, _no_venue)
        assert all(s.label().startswith("Break at ") for s in stops)

    def test_a_meal_names_its_venue_and_exit(self):
        def finder(request):
            return {"name": "Waffle House", "offset_s": 4.0 * 3600,
                    "exit_ref": "33"}

        lunch = next(s for s in _plan(6.21, finder) if s.kind == "meal")
        assert "Waffle House" in lunch.label()
        assert "exit 33" in lunch.label()

    def test_the_slide_is_recorded_not_hidden(self):
        """The user asked for the slide to be visible: 'close enough'."""
        def finder(request):
            return {"name": "Late Diner", "offset_s": 4.9 * 3600,
                    "slide_s": 0.4 * 3600}

        lunch = next(s for s in _plan(6.21, finder) if s.kind == "meal")
        assert lunch.slide_s > 0
        assert lunch.found

    def test_a_venue_with_no_exit_still_reads(self):
        def finder(request):
            return {"name": "Roadside Diner", "offset_s": 4.0 * 3600}

        lunch = next(s for s in _plan(6.21, finder) if s.kind == "meal")
        assert lunch.label() == "Roadside Diner"


# ---------------------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------------------

class TestAFailingFinderIsNotAFailure:
    def test_an_exception_becomes_a_dropped_meal(self):
        def broken(request):
            raise RuntimeError("corpus unavailable")

        stops = _plan(6.21, broken)
        assert not [s for s in stops if s.kind == "meal"]
        assert stops, "the breaks must still be planned"

    def test_a_zero_length_drive_plans_nothing(self):
        assert _plan(0.0, _venue_at(4.0)) == []

    def test_a_zero_interval_disables_breaks_but_not_meals(self):
        """``break_every_hours: 0`` means no *suggestions*, not no lunch."""
        stops = plan_day(
            depart_s=DEPART_8AM, drive_s=6 * 3600, interval_s=0,
            break_dwell_s=15 * 60, meal_dwell={"lunch": 45 * 60},
            find_venue=_venue_at(4.0),
        )
        assert [s.kind for s in stops] == ["meal"]

    def test_no_finder_means_no_meals_but_still_breaks(self):
        stops = plan_day(
            depart_s=DEPART_8AM, drive_s=6 * 3600, interval_s=INTERVAL_2H5,
            break_dwell_s=15 * 60, find_venue=None,
        )
        assert stops and all(s.kind == "rest" for s in stops)

    def test_a_venue_offset_past_arrival_is_clamped(self):
        """A finder that overshoots must not place a lunch past the destination."""
        def finder(request):
            return {"name": "Too Far", "offset_s": 99 * 3600}

        stops = _plan(6.0, finder)
        for stop in stops:
            assert stop.offset_s <= 6.0 * 3600 + 1