"""Tests for :mod:`src.llm.day_window`.

Pure arithmetic — no network, no clock, no LLM.  Every test here is a
statement about a decision the planner makes, so they double as the
specification for what "it doesn't fit" means.
"""

from __future__ import annotations

from datetime import time

import pytest

from src.config import MealTimes, RoadTripPlannerConfig
from src.llm.day_window import (
    DayWindow,
    Effort,
    StopCost,
    TimeFormatError,
    assess_effort,
    format_hhmm,
    parse_hhmm,
)


def cfg(**overrides) -> RoadTripPlannerConfig:
    """A config with test-friendly, easily-predicted values."""
    base = dict(
        earliest_on_road="08:00",
        latest_end_drive="17:00",
        end_time_tolerance_min=30,
        max_drive_hours_per_day=8.0,
        drive_time_inflation_pct=100.0,
        break_duration_min=15.0,
        meals=MealTimes(),
    )
    base.update(overrides)
    return RoadTripPlannerConfig(**base)


# ---------------------------------------------------------------------------
# parse / format
# ---------------------------------------------------------------------------


class TestParsing:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("08:00", time(8, 0)),
            ("8:00", time(8, 0)),
            ("17:30", time(17, 30)),
            ("00:05", time(0, 5)),
            ("23:59", time(23, 59)),
            ("730", time(7, 30)),
            ("1930", time(19, 30)),
        ],
    )
    def test_accepted_forms(self, raw, expected):
        assert parse_hhmm(raw) == expected

    @pytest.mark.parametrize("raw", [None, "", "   "])
    def test_blank_means_unconstrained(self, raw):
        """An unset guideline is valid config, not an error."""
        assert parse_hhmm(raw) is None

    @pytest.mark.parametrize("raw", ["half past six", "25:00", "abc", "8"])
    def test_bad_input_raises_specifically(self, raw):
        with pytest.raises(TimeFormatError):
            parse_hhmm(raw)

    def test_time_format_error_is_a_value_error(self):
        """Callers catch ValueError; it must not escape as TypeError."""
        assert issubclass(TimeFormatError, ValueError)

    def test_format_round_trips(self):
        assert format_hhmm(time(8, 5)) == "08:05"
        assert format_hhmm(None) == ""


# ---------------------------------------------------------------------------
# The three-parameter derivation
# ---------------------------------------------------------------------------


class TestTwoOfThree:
    def test_start_plus_wheel_derives_end(self):
        day = DayWindow.derive(config=cfg(), start_at="08:00", wheel_s=4 * 3600)
        assert day.start_at == time(8, 0)
        assert day.end_at == time(12, 0)
        assert day.fits is True

    def test_start_plus_end_derives_wheel(self):
        day = DayWindow.derive(config=cfg(), start_at="08:00", end_at="17:00")
        assert day.wheel_s == 9 * 3600
        assert day.drive_hours == 9.0

    def test_wheel_plus_end_derives_start(self):
        day = DayWindow.derive(config=cfg(), wheel_s=4 * 3600, end_at="17:00")
        assert day.start_at == time(13, 0)
        assert day.end_at == time(17, 0)

    def test_needs_at_least_two_parameters(self):
        with pytest.raises(ValueError, match="at least two"):
            DayWindow.derive(config=cfg(), start_at="08:00")

    def test_omitted_start_is_derived_not_taken_from_config(self):
        """⭐ wheel + end with no start means "work out the departure".

        It must NOT silently fall back to ``earliest_on_road``: that would
        answer "leave at 07:30" to a question the user never asked.  With two
        of the three parameters given, the third is *computed*.
        """
        day = DayWindow.derive(
            config=cfg(earliest_on_road="07:30"),
            wheel_s=3600,
            end_at="17:00",
        )
        assert day.start_at == time(16, 0)   # 17:00 - 1h
        assert day.end_at == time(17, 0)

    def test_propose_is_where_the_config_default_applies(self):
        """earliest_on_road is a *proposal* default, not a derive() fallback."""
        day = DayWindow.propose(config=cfg(earliest_on_road="07:30"))
        assert day.start_at == time(7, 30)


class TestWheelTimeIsNotElapsedTime:
    """⭐ The distinction the whole module exists to get right."""

    def test_stops_push_the_end_out(self):
        day = DayWindow.derive(
            config=cfg(),
            start_at="08:00",
            wheel_s=9.5 * 3600,
            stops=[StopCost("break", 15 * 60), StopCost("lunch", 45 * 60)],
        )
        # 9.5h driving + 15m break + 45m lunch = 10.5h -> 18:30.
        assert day.end_at == time(18, 30)
        assert day.wheel_s == 9.5 * 3600
        assert day.stop_s == 3600
        assert day.elapsed_s == 10.5 * 3600

    def test_start_plus_end_subtracts_stops_from_wheel(self):
        day = DayWindow.derive(
            config=cfg(),
            start_at="08:00",
            end_at="17:00",
            stops=[StopCost("lunch", 60 * 60)],
        )
        # Nine hours of day, one of which is lunch.
        assert day.wheel_s == 8 * 3600
        assert day.end_at == time(17, 0)

    def test_propose_uses_config_defaults(self):
        day = DayWindow.propose(config=cfg(max_drive_hours_per_day=6.0))
        assert day.start_at == time(8, 0)
        assert day.wheel_s == 6 * 3600
        assert day.end_at == time(14, 0)
        assert day.fits is True


class TestOvernight:
    def test_day_ending_after_midnight_wraps(self):
        day = DayWindow.derive(config=cfg(), start_at="23:00", wheel_s=2 * 3600)
        assert day.end_at == time(1, 0)
        assert day.elapsed_s == 2 * 3600

    def test_span_across_midnight_is_positive(self):
        day = DayWindow.derive(config=cfg(), start_at="23:00", end_at="01:00")
        assert day.wheel_s == 2 * 3600


# ---------------------------------------------------------------------------
# ⭐ Soft guidelines
# ---------------------------------------------------------------------------


class TestGuidelinesAreSoft:
    def test_small_overshoot_is_accepted(self):
        """17:15 against a 17:00 guideline is FINE.

        This is the behaviour the user asked for explicitly: every input is an
        estimate, so a few minutes over must not be reported as a problem.
        """
        day = DayWindow.derive(
            config=cfg(latest_end_drive="17:00", end_time_tolerance_min=30),
            start_at="08:00",
            wheel_s=9.25 * 3600,
        )
        assert day.end_at == time(17, 15)
        assert day.overshoot_min == 15.0
        assert day.within_guideline is True
        assert day.fits is True
        assert "doesn't fit" not in day.explain()

    def test_overshoot_within_tolerance_has_no_options(self):
        day = DayWindow.derive(
            config=cfg(latest_end_drive="17:00", end_time_tolerance_min=30),
            start_at="08:00",
            wheel_s=9.4 * 3600,
        )
        assert day.fits is True
        assert day.options == []

    def test_overshoot_beyond_tolerance_is_flagged(self):
        day = DayWindow.derive(
            config=cfg(latest_end_drive="17:00", end_time_tolerance_min=30),
            start_at="08:00",
            wheel_s=10 * 3600,
        )
        assert day.end_at == time(18, 0)
        assert day.overshoot_min == 60.0
        assert day.fits is False
        assert day.options

    def test_zero_tolerance_is_still_not_pedantic_about_rounding(self):
        """Exactly on the guideline must fit."""
        day = DayWindow.derive(
            config=cfg(latest_end_drive="17:00", end_time_tolerance_min=0),
            start_at="08:00",
            wheel_s=9 * 3600,
        )
        assert day.end_at == time(17, 0)
        assert day.fits is True

    def test_no_guideline_means_anything_goes(self):
        day = DayWindow.derive(
            config=cfg(latest_end_drive=""), start_at="08:00", wheel_s=20 * 3600
        )
        assert day.fits is True
        assert day.within_guideline is True
        assert day.overshoot_min == 0.0

    def test_finishing_early_is_never_a_problem(self):
        day = DayWindow.derive(
            config=cfg(latest_end_drive="17:00"), start_at="08:00", wheel_s=2 * 3600
        )
        assert day.end_at == time(10, 0)
        assert day.fits is True
        assert day.overshoot_min == 0.0


# ---------------------------------------------------------------------------
# Conflicting statements
# ---------------------------------------------------------------------------


class TestConflictingInputs:
    def test_all_three_inconsistent_is_reported_not_hidden(self):
        """08:00 + 9.5h cannot also end at 17:00 — say so."""
        day = DayWindow.derive(
            config=cfg(latest_end_drive="23:00"),
            start_at="08:00",
            wheel_s=9.5 * 3600,
            end_at="17:00",
        )
        # The arithmetic wins for the end time...
        assert day.end_at == time(17, 30)
        # ...but the conflict is visible.
        assert any("not 17:00" in n for n in day.notes)

    def test_consistent_three_way_has_no_complaint(self):
        day = DayWindow.derive(
            config=cfg(latest_end_drive="23:00"),
            start_at="08:00",
            wheel_s=9 * 3600,
            end_at="17:00",
        )
        assert day.end_at == time(17, 0)
        assert not any("minutes from what" in n for n in day.notes)

    def test_rounding_difference_is_not_reported_as_a_conflict(self):
        """A minute of float drift must not read as a contradiction."""
        day = DayWindow.derive(
            config=cfg(latest_end_drive="23:00"),
            start_at="08:00",
            wheel_s=9 * 3600 - 30,
            end_at="17:00",
        )
        assert not any("minutes from what" in n for n in day.notes)


# ---------------------------------------------------------------------------
# Inflation
# ---------------------------------------------------------------------------


class TestInflation:
    def test_inflation_reduces_reachable_route(self):
        """⭐ 9.5h of real driving at 150% covers 6h20m of map time."""
        day = DayWindow.derive(
            config=cfg(drive_time_inflation_pct=150.0),
            start_at="08:00",
            wheel_s=9.5 * 3600,
        )
        assert day.wheel_s == 9.5 * 3600          # wheel time unchanged
        assert day.route_reachable_s == pytest.approx(6.333 * 3600, rel=1e-3)
        assert day.end_at == time(17, 30)         # still ends 9.5h later

    def test_inflation_never_extends_the_day(self):
        slow = DayWindow.derive(
            config=cfg(drive_time_inflation_pct=200.0),
            start_at="08:00", wheel_s=4 * 3600,
        )
        fast = DayWindow.derive(
            config=cfg(drive_time_inflation_pct=50.0),
            start_at="08:00", wheel_s=4 * 3600,
        )
        # Same wheel time => same end time; only reach differs.  A driver at
        # 200% covers HALF the map time, so they reach less, not more.
        assert slow.end_at == fast.end_at
        assert slow.route_reachable_s < fast.route_reachable_s

    def test_default_inflation_is_neutral(self):
        day = DayWindow.derive(config=cfg(), start_at="08:00", wheel_s=3600)
        assert day.route_reachable_s == pytest.approx(3600)


# ---------------------------------------------------------------------------
# Named places
# ---------------------------------------------------------------------------


class TestFromPlaceStop:
    def test_geography_supplies_the_wheel_time(self):
        """'Stop at Disney World' needs no drive-time question at all."""
        day = DayWindow.from_place_stop(
            config=cfg(latest_end_drive="23:00"),
            start_at="08:00",
            place_offset_s=3 * 3600,       # 3h of map time away
        )
        assert day.wheel_s == 3 * 3600
        assert day.end_at == time(11, 0)

    def test_place_before_destination_leaves_the_rest_for_tomorrow(self):
        day = DayWindow.from_place_stop(
            config=cfg(latest_end_drive="23:00"),
            start_at="08:00",
            place_offset_s=3 * 3600,
            route_remaining_s=8 * 3600,
        )
        assert any("another day" in n for n in day.notes)

    def test_place_at_destination_says_nothing_about_tomorrow(self):
        day = DayWindow.from_place_stop(
            config=cfg(latest_end_drive="23:00"),
            start_at="08:00",
            place_offset_s=8 * 3600,
            route_remaining_s=8 * 3600,
        )
        assert not any("another day" in n for n in day.notes)

    def test_place_stop_honours_inflation(self):
        day = DayWindow.from_place_stop(
            config=cfg(drive_time_inflation_pct=150.0, latest_end_drive="23:00"),
            start_at="08:00",
            place_offset_s=2 * 3600,
        )
        assert day.wheel_s == 3 * 3600
        assert day.end_at == time(11, 0)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


class TestExplain:
    def test_fitting_day_states_the_plan(self):
        day = DayWindow.derive(config=cfg(), start_at="08:00", wheel_s=4 * 3600)
        text = day.explain()
        assert "08:00" in text and "12:00" in text and "4.0h" in text

    def test_infeasible_day_offers_options_not_a_refusal(self):
        day = DayWindow.derive(
            config=cfg(latest_end_drive="17:00", end_time_tolerance_min=0),
            start_at="08:00",
            wheel_s=11 * 3600,
            stops=[StopCost("lunch", 60 * 60)],
        )
        text = day.explain()
        assert "doesn't fit" in text
        # It must offer a way forward, not just refuse.
        assert "fast-food" in text or "Drive about" in text

    def test_lunch_mitigation_is_offered_before_driving_less(self):
        """Cheapest option first — a user can always drive less."""
        day = DayWindow.derive(
            config=cfg(latest_end_drive="17:00", end_time_tolerance_min=0),
            start_at="08:00",
            wheel_s=10 * 3600,
            stops=[StopCost("lunch", 45 * 60, label="lunch")],
        )
        assert day.fits is False
        assert "fast-food" in day.options[0]

    def test_break_shortening_appears_when_it_helps(self):
        day = DayWindow.derive(
            config=cfg(latest_end_drive="17:00", end_time_tolerance_min=0),
            start_at="08:00",
            wheel_s=9.5 * 3600,
            stops=[StopCost("break", 15 * 60, label="break")],
        )
        assert any("5 minutes" in o for o in day.options)

    def test_always_offers_something_when_infeasible(self):
        """Even a hopeless day must return actionable text."""
        day = DayWindow.derive(
            config=cfg(latest_end_drive="17:00", end_time_tolerance_min=0),
            start_at="23:00",
            wheel_s=20 * 3600,
        )
        assert day.fits is False
        assert day.options
        assert day.explain()

    def test_to_dict_is_json_safe(self):
        day = DayWindow.derive(
            config=cfg(), start_at="08:00", wheel_s=4 * 3600,
            stops=[StopCost("lunch", 45 * 60, label="lunch")],
        )
        data = day.to_dict()
        assert data["start_at"] == "08:00"
        # 4h driving + a 45m lunch stop.
        assert data["end_at"] == "12:45"
        assert data["stops"][0]["kind"] == "lunch"
        assert isinstance(data["notes"], list)
        assert isinstance(data["fits"], bool)


# ---------------------------------------------------------------------------
# StopCost
# ---------------------------------------------------------------------------


class TestStopCost:
    def test_negative_duration_is_clamped(self):
        assert StopCost("break", -500).duration_s == 0.0

    def test_kind_is_free_text(self):
        assert StopCost("whatever-nonsense", 60).kind == "whatever-nonsense"


# ---------------------------------------------------------------------------
# End-to-end sanity against the real shipped config
# ---------------------------------------------------------------------------


class TestWithRealDefaults:
    def test_shipped_defaults_produce_a_sane_day(self):
        day = DayWindow.propose(config=RoadTripPlannerConfig())
        assert day.start_at == time(8, 0)
        assert day.wheel_s == 8 * 3600
        assert day.end_at == time(16, 0)      # 08:00 + 8h, no stops
        assert day.fits is True

    def test_shipped_defaults_with_lunch_fit_the_guideline(self):
        day = DayWindow.propose(
            config=RoadTripPlannerConfig(),
            stops=[StopCost("lunch", 45 * 60)],
        )
        # 08:00 + 8h driving + 45m lunch = 16:45, inside the 21:00 guideline.
        assert day.end_at == time(16, 45)
        assert day.fits is True


# ---------------------------------------------------------------------------
# Effort bands — guidance, not permission
# ---------------------------------------------------------------------------


def effort_cfg(**overrides) -> RoadTripPlannerConfig:
    """Config matching the user's stated preferences, exactly."""
    base = dict(
        earliest_on_road="08:00",
        latest_end_drive="21:00",
        end_time_tolerance_min=30,
        max_drive_hours_per_day=8.0,      # comfortable
        drive_hours_hard_max=11.0,       # "11 no"
        extra_driver_hours=1.0,           # wife adds ~an hour
        min_slack_hours=1.5,
        drive_time_inflation_pct=100.0,
        break_duration_min=15.0,
        meals=MealTimes(),
    )
    base.update(overrides)
    return RoadTripPlannerConfig(**base)


class TestEffortBands:
    """⭐ 8 comfy / 9 OK / 10 doable-but-rarely / 11 the limit.

    The user's own ordering.  These are *reports*, not permissions: a 10-hour
    day is not invalid to someone who drives them, it is a long one.
    """

    def test_eight_hours_is_comfortable(self):
        a = assess_effort(config=effort_cfg(), wheel_s=8 * 3600, drivers=1)
        assert a.band is Effort.COMFORTABLE
        assert a.exceeds_guidance is False

    def test_nine_hours_is_long_not_very_long(self):
        """⭐ Regression: the LONG band used to be unreachable solo.

        Collapsing the middle bands made 9h report as "very long", which
        contradicts the stated 8/9/10/11 ordering.
        """
        a = assess_effort(config=effort_cfg(), wheel_s=9 * 3600, drivers=1)
        assert a.band is Effort.LONG

    def test_ten_hours_is_very_long_but_viable(self):
        a = assess_effort(config=effort_cfg(), wheel_s=10 * 3600, drivers=1)
        assert a.band is Effort.VERY_LONG
        assert a.is_viable is True, "10h was explicitly 'doable but not often'"

    def test_eleven_hours_is_the_limit_and_still_viable(self):
        """`hard_max: 11` means 11 IS the limit, not the first hour past it."""
        a = assess_effort(config=effort_cfg(), wheel_s=11 * 3600, drivers=1)
        assert a.band is Effort.VERY_LONG
        assert a.is_viable is True

    def test_twelve_hours_solo_is_beyond_the_limit(self):
        a = assess_effort(config=effort_cfg(), wheel_s=12 * 3600, drivers=1)
        assert a.band is Effort.BEYOND_LIMIT
        assert a.is_viable is False

    def test_beyond_limit_band_is_reachable_at_every_config(self):
        """⭐ Regression: the band was computed ABOVE the hard ceiling.

        An earlier formula produced very_long_ceiling=18h against an 11h
        ceiling, so nothing could ever be beyond_limit.
        """
        for hours in (11.5, 12, 14, 20):
            a = assess_effort(
                config=effort_cfg(), wheel_s=hours * 3600, drivers=1
            )
            assert a.band is Effort.BEYOND_LIMIT, f"{hours}h misclassified"


class TestDrivers:
    def test_second_driver_lifts_every_band(self):
        """⭐ 'my wife can take an hour or so of driving on a long day'."""
        solo = assess_effort(config=effort_cfg(), wheel_s=10 * 3600, drivers=1)
        pair = assess_effort(config=effort_cfg(), wheel_s=10 * 3600, drivers=2)
        assert solo.band is Effort.VERY_LONG
        assert pair.band is Effort.LONG, "a second driver should ease the band"

    def test_second_driver_raises_the_hard_ceiling(self):
        solo = assess_effort(config=effort_cfg(), wheel_s=12 * 3600, drivers=1)
        pair = assess_effort(config=effort_cfg(), wheel_s=12 * 3600, drivers=2)
        assert solo.is_viable is False
        assert pair.is_viable is True

    def test_beyond_limit_with_two_drivers_still_refuses(self):
        a = assess_effort(config=effort_cfg(), wheel_s=13 * 3600, drivers=2)
        assert a.is_viable is False

    def test_zero_drivers_does_not_crash(self):
        a = assess_effort(config=effort_cfg(), wheel_s=8 * 3600, drivers=0)
        assert a.band is Effort.COMFORTABLE

    def test_infeasible_day_names_the_split_option(self):
        a = assess_effort(config=effort_cfg(), wheel_s=14 * 3600, drivers=1)
        assert a.options
        assert any("Split the day" in o for o in a.options)

    def test_assessment_is_json_safe(self):
        a = assess_effort(config=effort_cfg(), wheel_s=10 * 3600, drivers=1)
        data = a.to_dict()
        assert data["band"] == "very_long"
        assert data["wheel_hours"] == 10.0
        assert data["is_viable"] is True

    def test_str_returns_the_human_note(self):
        a = assess_effort(config=effort_cfg(), wheel_s=10 * 3600, drivers=1)
        assert "10.0h" in str(a)


class TestDriverChangeStops:
    def test_one_driver_needs_no_change_stops(self):
        day = DayWindow.derive(config=effort_cfg(), start_at="08:00",
                               wheel_s=10 * 3600)
        assert day.driver_change_stops(config=effort_cfg(), drivers=1) == []

    def test_two_drivers_add_change_stops(self):
        """A second driver is only useful if they also get breaks."""
        day = DayWindow.derive(config=effort_cfg(), start_at="08:00",
                               wheel_s=10 * 3600)
        stops = day.driver_change_stops(config=effort_cfg(), drivers=2)
        assert len(stops) > 0
        assert all(s.kind == "driver_change" for s in stops)

    def test_short_day_needs_no_change_stops_even_with_two_drivers(self):
        day = DayWindow.derive(config=effort_cfg(), start_at="08:00",
                               wheel_s=2 * 3600)
        assert day.driver_change_stops(config=effort_cfg(), drivers=2) == []

    def test_change_stop_duration_uses_the_configured_break(self):
        c = effort_cfg(break_duration_min=20.0)
        day = DayWindow.derive(config=c, start_at="08:00", wheel_s=10 * 3600)
        stops = day.driver_change_stops(config=c, drivers=2)
        assert stops[0].duration_s == 20 * 60


# ---------------------------------------------------------------------------
# push / ease — the same window, redistributed
# ---------------------------------------------------------------------------


def base_day(config: RoadTripPlannerConfig) -> DayWindow:
    """08:00, 8h driving, 2h of stops -> 18:00."""
    return DayWindow.derive(
        config=config,
        start_at="08:00",
        wheel_s=8 * 3600,
        stops=[StopCost("break", 60 * 60), StopCost("lunch", 60 * 60)],
    )


class TestPush:
    def test_push_converts_stop_time_into_wheel_time(self):
        """⭐ The window is fixed, so pushing must come out of the stops."""
        c = effort_cfg(min_slack_hours=1.0)
        day = base_day(c)
        pushed = day.push(config=c, wheel_s=9 * 3600)
        assert pushed.wheel_s == 9 * 3600
        # 10h elapsed, 9h driving -> 1h of stops, not the original 2h.
        assert pushed.stop_s == 1 * 3600

    def test_push_keeps_the_end_time_fixed(self):
        c = effort_cfg(min_slack_hours=1.0)
        day = base_day(c)
        assert day.push(config=c, wheel_s=9 * 3600).end_at == day.end_at

    def test_push_respects_the_slack_floor(self):
        """⭐ You may not buy wheel time by removing all the breaks."""
        c = effort_cfg(min_slack_hours=1.5)
        day = base_day(c)
        pushed = day.push(config=c, wheel_s=11.5 * 3600)
        assert pushed.stop_s >= 1.5 * 3600 - 1
        assert pushed.wheel_s < 11.5 * 3600
        assert any("worse than stopping short" in n for n in pushed.notes)

    def test_shortfall_states_what_was_asked_for(self):
        """⭐ Regression: the note said "can only reach X" without saying what
        was requested, so a clamped push looked like it had been honoured."""
        c = effort_cfg(min_slack_hours=1.5)
        pushed = base_day(c).push(config=c, wheel_s=11.5 * 3600)
        shortfall = [n for n in pushed.notes if "Asked for" in n]
        assert shortfall, "a clamped push must say what was requested"
        assert "11.5h" in shortfall[0]

    def test_push_without_a_target_uses_the_slack_floor(self):
        c = effort_cfg(min_slack_hours=1.5)
        day = base_day(c)
        pushed = day.push(config=c)
        assert pushed.stop_s >= 1.5 * 3600 - 1
        assert pushed.wheel_s == 8.5 * 3600

    def test_push_reports_the_effort_band(self):
        c = effort_cfg(min_slack_hours=1.0)
        pushed = base_day(c).push(config=c, wheel_s=9 * 3600)
        assert any("long one" in n or "normal long day" in n for n in pushed.notes)

    def test_push_past_hard_max_is_refused_with_options(self):
        c = effort_cfg(min_slack_hours=0.5, drive_hours_hard_max=11.0)
        day = DayWindow.derive(
            config=c, start_at="08:00", wheel_s=11.5 * 3600,
            stops=[StopCost("break", 30 * 60)],
        )
        pushed = day.push(config=c, wheel_s=13 * 3600)
        assert pushed.fits is False
        assert pushed.options

    def test_push_preserves_start_time(self):
        c = effort_cfg(min_slack_hours=1.0)
        day = base_day(c)
        assert day.push(config=c, wheel_s=9 * 3600).start_at == time(8, 0)


class TestEase:
    def test_ease_absorbs_slack_without_driving_further(self):
        """⭐ '8h driving + 3h of breaks still fits the 13h window'."""
        c = effort_cfg()
        day = base_day(c)
        eased = day.ease(config=c, target_stop_s=3 * 3600)
        assert eased.wheel_s == day.wheel_s, "easing must not drive further"
        assert eased.stop_s == 3 * 3600

    def test_ease_with_a_target_stays_inside_the_guideline(self):
        c = effort_cfg()
        eased = base_day(c).ease(config=c, target_stop_s=3 * 3600)
        assert eased.end_at <= time(21, 0)
        assert eased.within_guideline is True

    def test_ease_without_a_target_fills_to_the_guideline(self):
        c = effort_cfg()
        eased = base_day(c).ease(config=c)
        assert eased.stop_s > 2 * 3600
        assert eased.end_at <= time(21, 0)

    def test_ease_never_exceeds_the_guideline(self):
        """Absorbing slack must not push the day past the window."""
        c = effort_cfg(latest_end_drive="18:00")
        day = base_day(c)
        eased = day.ease(config=c)
        assert eased.end_at <= time(18, 0)

    def test_ease_with_no_room_drives_less(self):
        """⭐ No slack available -> a short day, per the stated decision."""
        c = effort_cfg(latest_end_drive="17:00")
        day = DayWindow.derive(
            config=c, start_at="08:00", wheel_s=8 * 3600,
            stops=[StopCost("break", 60 * 60), StopCost("lunch", 60 * 60)],
        )
        assert day.end_at >= time(17, 0)     # no room
        eased = day.ease(config=c)
        assert eased.wheel_s < day.wheel_s
        assert eased.stop_s == day.stop_s, "breaks must not be squeezed"

    def test_ease_with_explicit_stops_just_adds_them(self):
        c = effort_cfg()
        day = base_day(c)
        eased = day.ease(config=c, extra_stops=[StopCost("rest", 60 * 60)])
        assert eased.stop_s == 3 * 3600
        assert eased.wheel_s == 8 * 3600

    def test_ease_preserves_start_time(self):
        c = effort_cfg()
        eased = base_day(c).ease(config=c, target_stop_s=3 * 3600)
        assert eased.start_at == time(8, 0)

    def test_ease_then_push_round_trips_within_the_window(self):
        """The two operations must not leak window time."""
        c = effort_cfg(min_slack_hours=1.0)
        day = base_day(c)
        eased = day.ease(config=c, target_stop_s=3 * 3600)
        assert eased.elapsed_s == 11 * 3600
        pushed = eased.push(config=c, wheel_s=10 * 3600)
        assert pushed.elapsed_s == 11 * 3600


class TestConfigDefaultsForEffort:
    def test_shipped_defaults_match_the_stated_preferences(self):
        c = RoadTripPlannerConfig()
        assert c.max_drive_hours_per_day == 8.0
        assert c.drive_hours_hard_max == 11.0
        assert c.extra_driver_hours == 1.0
        assert c.min_slack_hours == 1.5


# ---------------------------------------------------------------------------
# push_past — the FLOOR counterpart to from_place_stop's ceiling
# ---------------------------------------------------------------------------


class StubRoute:
    """Minimal route for push_past: just offset_of with a detour limit."""

    def __init__(self, offset: float | None, accepts: bool = True):
        self._offset = offset
        self._accepts = accepts
        self.calls: list[float | None] = []

    def offset_of(self, lat, lon, *, max_detour_m=None):
        self.calls.append(max_detour_m)
        if not self._accepts:
            return None
        return self._offset


class TestPushPast:
    """⭐ 'Push past Atlanta so we're not in morning rush hour'.

    Positional, not pace: a FLOOR on how far the day reaches, where
    from_place_stop is a CEILING.
    """

    def test_reaches_past_the_place(self):
        c = effort_cfg(min_slack_hours=1.0)
        day = base_day(c)          # 8h driving, 1.5h stops, 9.5h elapsed
        # Place at 7.5h needs 7.5 + 1.5 (stops) = 9.0h driving to end past it.
        pushed = day.push_past(config=c, route=StubRoute(7.5 * 3600),
                               lat=33.7, lon=-84.4, drivers=2)
        assert pushed is not None
        assert pushed.wheel_s + pushed.stop_s >= 7.5 * 3600

    def test_clearance_is_added_beyond_the_place(self):
        c = effort_cfg(min_slack_hours=1.0)
        day = base_day(c)
        pushed = day.push_past(config=c, route=StubRoute(6.0 * 3600),
                               lat=33.7, lon=-84.4, beyond_s=2700, drivers=2)
        assert pushed is not None
        assert pushed.wheel_s + pushed.stop_s >= (6.0 * 3600) + 2700

    def test_unlocatable_place_returns_none(self):
        """A wrong-place match must not snap to the route end and look valid."""
        c = effort_cfg()
        pushed = base_day(c).push_past(config=c, route=StubRoute(None),
                                       lat=45.0, lon=-77.0)
        assert pushed is None

    def test_detour_limit_is_passed_through(self):
        """⭐ The default limit is what makes rejection possible.

        Without max_detour_m a coordinate 500km off the route clamps to the
        nearest end and returns a confident, entirely wrong offset.
        """
        c = effort_cfg()
        route = StubRoute(7.5 * 3600, accepts=False)
        base_day(c).push_past(config=c, route=route, lat=45.0, lon=-77.0)
        assert route.calls and route.calls[0] is not None

    def test_note_records_the_mark(self):
        c = effort_cfg(min_slack_hours=1.0)
        pushed = base_day(c).push_past(config=c, route=StubRoute(7.5 * 3600),
                                       lat=33.7, lon=-84.4, drivers=2)
        assert any("7.5h mark" in n for n in pushed.notes)

    def test_clearance_note_mentions_the_extra_minutes(self):
        c = effort_cfg(min_slack_hours=1.0)
        pushed = base_day(c).push_past(config=c, route=StubRoute(7.5 * 3600),
                                       lat=33.7, lon=-84.4, beyond_s=2700,
                                       drivers=2)
        assert any("45 min further" in n for n in pushed.notes)

    def test_floor_and_ceiling_are_opposite_operations(self):
        """The pair that makes 'stop at X' and 'push past X' expressible."""
        c = effort_cfg(min_slack_hours=1.0)
        day = base_day(c)
        place_s = 7.5 * 3600
        floor = day.push_past(config=c, route=StubRoute(place_s),
                              lat=33.7, lon=-84.4, drivers=2)
        ceiling = day.from_place_stop(config=c, start_at="08:00",
                                      place_offset_s=place_s)
        # The floor goes AT LEAST as far; the ceiling goes exactly there.
        assert (floor.wheel_s + floor.stop_s) >= place_s
        assert ceiling.wheel_s == pytest.approx(place_s, rel=0.01)
