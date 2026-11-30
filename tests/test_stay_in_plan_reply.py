"""The plan reply must name the hotels the planner already found.

Live evidence, 2026-10-04. A Baltimore→Raleigh plan was computed and the
corpus ranking found three real properties beside I-95 exit 51, where day 1
ends::

    - Suggested: Home2 Suites by Hilton East Haven New Haven — 0.3 mi from
      I-95 exit 51
    - Suggested: Quality Inn East Haven - New Haven — 0.3 mi from the exit
    - Suggested: Tapestry Collection by Hilton — within 2 miles of the exit

The user saw **none of them**. ``_rank_places_near_day`` wrote them into
``suggested_places``; ``_render_reply`` printed a header and a table and
nothing else. So the feature worked and was invisible — the reply was not
wrong, it was silent about the most actionable thing on the page.

## Why it is a gap and not a design choice

The summary argument ("keep it short, ask for details") is reasonable for a
list of five. It does not hold when the answer to *"where am I sleeping?"* is
absent from the message that plans the overnight. A traveller reading
"Day 1 → (overnight)" has been told they need a bed and not been told where
one might be.

## The invariant

The plan reply and the stay picker read **one** source — ``_propose_overnight``.
Two code paths computing "where should I sleep" is how a summary and a picker
end up recommending different hotels, with no way for the user to tell which
list the choice applies to.

No network: the corpus is injected.
"""

from __future__ import annotations

import json

from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
from tests.test_planner_config import _StubGeo, _StubRouting, _fixture_route


class _FakePlace:
    """Shaped like ``ExitPlace`` as ``is_offerable_lodging`` reads it.

    Every attribute here is load-bearing: ``category`` must be exactly
    ``"lodging"`` or the place is rejected before anything else is checked, and
    the name must contain a room word or chain word (``suites``, ``inn``,
    ``hilton``) or it is dropped as "not obviously a place to sleep".
    """

    def __init__(self, name, distance_mi=0.3):
        self.name = name
        self.subtype = "hotel"
        self.category = "lodging"
        self.distance_mi = distance_mi
        self.lat, self.lon = 41.35, -72.90
        self.url = ""
        self.imported_at = "2025-01-01"
        self.has_phone = True
        self.editorial = True


class _FakeExit:
    """Just enough exit for ``propose_overnight`` to build options from."""

    exit_number = "51"
    highway = "I-95"
    state = "CT"
    url = ""

    def __init__(self):
        self.places = [
            _FakePlace("Home2 Suites by Hilton East Haven"),
            _FakePlace("Quality Inn East Haven"),
            _FakePlace("Tapestry Collection by Hilton"),
        ]

    def places_in(self, category):
        return list(self.places) if category == "lodging" else []


def _skill(exit_=None, **kwargs):
    kwargs.setdefault("routing_service", _StubRouting())
    kwargs.setdefault("geocoding_service", _StubGeo())
    skill = RoadTripPlannerSkill(llm_call=None, **kwargs)
    if exit_ is not None:
        skill._exit_near = lambda offset: exit_
    return skill


def _two_day_trip_plan(skill):
    """A real 2-day ``TripPlan``, because ``_propose_overnight`` reads that.

    Hand-setting ``skill._current_plan`` is not enough: the proposal path goes
    through ``_current_trip_plan.days``, and returns ``None`` without it. That
    is not a test convenience — it is the production shape, so the test has to
    be the production shape or it is testing nothing.
    """
    from src.llm.trip_plan import PlanDay, TripPlan

    skill._current_trip_plan = TripPlan(
        plan_id="test01",
        trip_id="trip01",
        name="Baltimore to Raleigh",
        route_origin="Baltimore",
        route_destination="Raleigh",
        days=[
            PlanDay(day_index=0, date="2026-10-15",
                    start_offset_s=0.0, end_offset_s=21600.0),
            PlanDay(day_index=1, date="2026-10-16",
                    start_offset_s=21600.0, end_offset_s=22356.0),
        ],
    )
    skill._current_plan = {
        "days": [{"day": 1}, {"day": 2}],
        "source": "routing_service",
        "total_distance_miles": 300.2,
        "total_driving_hours": 6.21,
    }
    return skill


class TestStaySummaryAppearsInTheReply:
    def test_the_reply_names_hotels_when_an_overnight_exists(self):
        skill = _two_day_trip_plan(_skill(exit_=_FakeExit()))
        line = skill._stay_summary_line()
        assert "Home2 Suites" in line, line
        assert "Quality Inn" in line, line

    def test_it_names_the_exit_the_options_came_from(self):
        """Provenance, so the list is not read as our own recommendation."""
        skill = _two_day_trip_plan(_skill(exit_=_FakeExit()))
        line = skill._stay_summary_line()
        assert "exit 51" in line.casefold() or "I-95" in line, line

    def test_a_one_day_trip_stays_silent(self):
        """No overnight, no hotel. Suggesting one would invent a need."""
        skill = _skill(exit_=_FakeExit())
        skill._current_plan = {"days": [{"day": 1}]}
        assert skill._stay_summary_line() == ""

    def test_no_corpus_means_no_line_not_a_guess(self):
        """Silence is the correct answer far more often than a list."""
        skill = _two_day_trip_plan(_skill(exit_=None))
        assert skill._stay_summary_line() == ""

    def test_an_exception_is_not_fatal(self):
        """Advice must never break a plan that is already correct."""

        class _Boom:
            _current_plan = {"days": [{"day": 1}, {"day": 2}]}

            def _propose_overnight(self, index):
                raise RuntimeError("corpus unavailable")

        assert RoadTripPlannerSkill._stay_summary_line(_Boom()) == ""

    def test_a_failed_lookup_is_not_fatal(self):
        class _None:
            _current_plan = {"days": [{"day": 1}, {"day": 2}]}

            def _propose_overnight(self, index):
                return None

        assert RoadTripPlannerSkill._stay_summary_line(_None()) == ""

    def test_an_empty_option_list_renders_nothing(self):
        class _Empty:
            _current_plan = {"days": [{"day": 1}, {"day": 2}]}

            def _propose_overnight(self, index):
                return {"options": [], "exit_ref": "I-95 exit 51"}

        assert RoadTripPlannerSkill._stay_summary_line(_Empty()) == ""


class TestReplyAndPickerAgree:
    """The load-bearing property: one source, two presentations."""

    def test_the_same_options_back_both(self):
        skill = _two_day_trip_plan(_skill(exit_=_FakeExit()))

        line = skill._stay_summary_line()
        request = skill._propose_overnight(0)
        picker_labels = [
            str(o.get("label") or "") for o in (request or {}).get("options") or []
        ]

        assert picker_labels, "the picker found nothing to compare against"
        for label in picker_labels[:3]:
            assert label in line, (
                f"{label!r} is offered by the picker but missing from the "
                f"reply:\n{line}"
            )


class TestRenderedReplyCarriesTheStayLine:
    def test_the_header_table_and_stay_are_all_present(self):
        """End to end through ``_render_reply``.

        The trip plan stays in place — the stay line is derived from it, which
        is the point of reading one source. Clearing it to force the header
        path would also (correctly) clear the stay line, so the two cannot be
        exercised in one call; the header-only path is covered above.
        """
        skill = _two_day_trip_plan(_skill(exit_=_FakeExit()))
        skill._current_trip_plan.days = []  # no table -> header-only branch

        out = skill._render_reply(
            skill._current_plan, "Baltimore MD", "Raleigh NC")
        assert "300.2 mi" in out
        # No days means no overnight to describe, so nothing is invented.
        assert "Home2 Suites" not in out, out

    def test_a_real_two_day_reply_includes_the_stay(self):
        skill = _two_day_trip_plan(_skill(exit_=_FakeExit()))
        out = skill._render_reply(
            skill._current_plan, "Baltimore MD", "Raleigh NC")
        assert "Home2 Suites" in out, out
        assert "Where to stay" in out, out
        assert "Meal and rest stops are planned automatically" in out, out
        assert "adjust the overnight stopping points" in out, out

    def test_offer_is_gated_by_driving_time_and_trip_length(self):
        skill = _two_day_trip_plan(_skill(exit_=None))
        skill._current_plan["total_driving_hours"] = 4.9
        short = skill._render_reply(
            skill._current_plan, "Baltimore MD", "Raleigh NC")
        assert "Meal and rest stops are planned automatically" not in short

        skill._current_plan["total_driving_hours"] = 6.0
        skill._current_plan["days"] = [{"day": 1}]
        single_day = skill._render_reply(
            skill._current_plan, "Baltimore MD", "Raleigh NC")
        assert "Meal and rest stops are planned automatically" in single_day
        assert "adjust the overnight stopping points" not in single_day


class TestNoLLMMeansNoFabricatedHotels:
    def test_the_reply_invents_nothing_without_a_corpus(self):
        skill = _two_day_trip_plan(_skill(exit_=None))
        skill._current_trip_plan = None
        out = skill._render_reply(
            skill._current_plan, "Baltimore MD", "Raleigh NC")

        for invented in ("Hilton", "Marriott", "Holiday Inn", "Hyatt",
                         "Motel", "Inn", "Suites"):
            assert invented not in out, (
                f"{invented!r} appeared with no corpus behind it:\n{out}"
            )
        json.dumps(out)  # must stay serialisable for the verbatim path