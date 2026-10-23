"""Wiring tests: the overnight offer is a *question*, and it must be answered
against the list it was asked with.

These are the failure modes the live run exposed, kept as tests so they cannot
come back:

1. **The reply was resolved against the wrong list.** ``_suggest_stay`` scans
   forward for the first day it can answer; ``_choose_stay`` recomputed "day 1".
   On a route whose first boundary has no exit nearby, the reply "2" was then
   taken as a *hotel name* and a stop called "2" was added.
2. **A wrong day.** The offer was for day 2; the stop landed on day 1.
3. **A 12-hour dwell.** An overnight summed into the arrival reported finishing
   at 04:00 the next morning.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any

import pytest

from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
from src.llm.trip_plan import StopKind, TripPlanStore
from tests.test_planner_config import _StubGeo, _StubRouting, _fixture_route

#: The captured fixture is a real **I-80 Pennsylvania** route: 4h44m / 227
#: miles, publishing two exits — **161** at 1.52h and **71B** at 4.71h.
#:
#: An overnight can only be offered on a day that is *not* the last one, so the
#: default 8h cap (which makes this a 1-day trip) would leave ``suggest_stay``
#: with nothing to say. Every test here therefore plans with
#: ``max_drive_hours_per_day=2.0``, splitting the route into three days
#: (2.0h / 4.0h / 4.74h). Day 1's boundary is then 29 minutes past exit **161**
#: at 1.52h — inside the planner's 90-minute window, so the real route/corpus
#: join fires on real captured data.
#:
#: ⚠️ Keyed to the highway the fixture *actually* drives. An earlier version
#: keyed it to i-95 and every test failed for a reason that had nothing to do
#: with the code under test: the lookup correctly found no i-95 exit on a route
#: that never joins one.
EXIT_NUMBER = "161"
EXIT_STATE = "Pennsylvania"
EXIT_HIGHWAY = "i-80"

#: Enough to force more than one day; see above.
DAILY_DRIVE_CAP = 2.0


# ---------------------------------------------------------------------------
# Fakes: an exit store and a route that publishes positioned exits
# ---------------------------------------------------------------------------

class FakePlace:
    def __init__(self, name, *, subtype="hotel", distance_mi=0.4,
                 at_exit=False, url="https://pit-stop-app.invalid/i-80-pa-161",
                 imported_at="2026-10-03T00:00:00+00:00"):
        self.name = name
        self.category = "lodging"
        self.subtype = subtype
        self.distance_mi = distance_mi
        self.at_exit = at_exit
        self.editorial = False
        self.has_phone = True
        self.url = url
        self.imported_at = imported_at


class FakeExit:
    def __init__(self, number="161", state="Pennsylvania", places=None,
                 highway=EXIT_HIGHWAY):
        self.highway = highway
        self.exit_number = number
        self.state = state
        self.places = list(places or [])
        self.url = f"https://pit-stop-app.invalid/{highway}-{state}-{number}"

    def places_in(self, category):
        return [p for p in self.places if p.category == category]

    def label(self):
        # Mirrors the real label's "I-95 exit 133, Virginia" shape but reads
        # from the highway rather than asserting one.
        tag = self.highway.upper()
        return f"{tag} exit {self.exit_number}, {self.state}"


class FakeExitStore:
    """Answers exit-number lookups from a fixed table.

    ⚠️ The real corpus is keyed ``(highway, state, exit_number)`` because an
    exit number is only unique within a state — I-95 exit 133 exists in Maine
    *and* Florida. A stub keyed on the number alone would quietly return the
    wrong state, which is how a proposal ends up naming a hotel three states
    away. ``state`` is therefore matched when the caller supplies one.
    """

    def __init__(self, table):
        self.table = dict(table)

    def exits_by_number(self, highway, numbers, *, state=""):
        wanted = {str(n) for n in numbers}
        wanted_state = str(state or "").strip().lower()
        found = []
        for (hw, number), exit_ in self.table.items():
            if hw != highway or number not in wanted:
                continue
            if wanted_state and exit_.state.strip().lower() != wanted_state:
                continue
            found.append(exit_)
        return found

    def find_corridor(self, highway):
        return [e for (hw, _), e in self.table.items() if hw == highway]

    def exits_along_route(self, route, *, corridors=None, **__):
        """Duck-typed projection join for the planner (plan §4, step 3).

        The fake carries no coordinates, so it mirrors the *old* number-based
        join: one ProjectedExit per published route exit the table answers.
        The planner's plumbing (window, ordering, memoisation) is what these
        tests exercise — projection itself is covered by
        tests/test_exit_projection.py against the real store."""
        from src.llm.exits import ProjectedExit

        out = []
        try:
            steps = list(route.exits() or [])
        except Exception:  # noqa: BLE001 — stub routes may not publish exits
            steps = []
        seen = set()
        for step in steps:
            at_s = float(getattr(step, "cum_duration_s", 0.0) or 0.0)
            raw = getattr(step, "exits", None)
            labels = (
                [str(x) for x in raw]
                if isinstance(raw, (list, tuple))
                else re.split(r"[;,]", str(raw or ""))
            )
            for label in labels:
                number = label.strip()
                if not number:
                    continue
                for highway in (corridors or [EXIT_HIGHWAY]):
                    for exit_ in self.exits_by_number(highway, [number]):
                        key = (id(exit_), at_s)
                        if key in seen:
                            continue
                        seen.add(key)
                        out.append(
                            ProjectedExit(exit=exit_, offset_s=at_s, detour_m=0.0)
                        )
        out.sort(key=lambda p: p.offset_s)
        return out


def _store():
    return TripPlanStore(":memory:")


def _skill(**kwargs):
    kwargs.setdefault("routing_service", _StubRouting())
    kwargs.setdefault("geocoding_service", _StubGeo())
    kwargs.setdefault("plan_store", _store())
    kwargs.setdefault("llm_call", lambda p, system="": "{}")
    if "exit_store" not in kwargs:
        kwargs["exit_store"] = FakeExitStore({
            (EXIT_HIGHWAY, EXIT_NUMBER): FakeExit(
                number=EXIT_NUMBER, state=EXIT_STATE, places=[
                    FakePlace("Days Inn"),
                    FakePlace("Fairfield Inn"),
                    FakePlace("Hampton Inn", distance_mi=0.6),
                    FakePlace("Discover luxury"),                # filtered
                    FakePlace("Hotel Bar", subtype="hotel bar"),  # filtered
                ]),
        })
    return RoadTripPlannerSkill(**kwargs)


def _plan(skill, **overrides):
    kwargs = {"origin": "Scranton", "destination": "Philadelphia",
              "travel_date": "2027-01-10",
              "max_drive_hours_per_day": DAILY_DRIVE_CAP}
    kwargs.update(overrides)
    result = skill.execute(action="plan", **kwargs)
    assert result["success"] is True, result["output"]
    return result


# ---------------------------------------------------------------------------
# The offer changes nothing
# ---------------------------------------------------------------------------

class TestTheOfferIsOnlyAQuestion:

    def test_suggest_stay_does_not_touch_the_plan(self):
        skill = _skill()
        _plan(skill)
        before = [(d.depart_at, d.arrive_at, len(d.stops))
                  for d in skill._current_trip_plan.days]
        skill.execute(action="suggest_stay")
        after = [(d.depart_at, d.arrive_at, len(d.stops))
                 for d in skill._current_trip_plan.days]
        assert before == after, "the offer edited the plan"

    def test_it_returns_a_needs_choice_block_for_the_host(self):
        # The skill must not render widgets itself — it has to stay usable
        # from a chat-only orchestrator and from a test.
        skill = _skill()
        _plan(skill)
        result = skill.execute(action="suggest_stay")
        assert "needs_choice" in result
        request = result["needs_choice"]
        assert request["kind"] == "overnight"
        assert request["options"]

    def test_no_corpus_is_not_a_failure(self):
        # An un-imported corpus must not stop the trip being planned.
        skill = _skill(exit_store=FakeExitStore({}))
        _plan(skill)
        result = skill.execute(action="suggest_stay")
        assert result["success"] is True
        assert "no lodging near" in result["output"].lower()

    def test_junk_lodging_produces_no_offer(self):
        skill = _skill()
        skill._exit_store = FakeExitStore({
            (EXIT_HIGHWAY, EXIT_NUMBER): FakeExit(
                number=EXIT_NUMBER, state=EXIT_STATE, places=[
                    FakePlace("Discover luxury"),
                    FakePlace("Hotel Bar", subtype="hotel bar"),
                ],
            ),
        })
        _plan(skill)
        result = skill.execute(action="suggest_stay")
        assert result["data"] is None

    def test_the_last_day_is_never_offered_an_overnight(self):
        # The final day ends at the destination; there is nothing to choose.
        skill = _skill()
        _plan(skill)
        days = len(skill._current_trip_plan.days)
        result = skill.execute(action="suggest_stay", day=days)
        assert result["data"] is None


# ---------------------------------------------------------------------------
# ⚠️ The reply is read against the list that was shown
# ---------------------------------------------------------------------------

class TestTheReplyAnswersTheRightList:

    def test_a_ref_resolves_to_the_named_hotel_not_to_a_stop_called_2(self):
        # ⚠️ The live bug: "2" was taken as a hotel name and added verbatim.
        skill = _skill()
        _plan(skill)
        offered = skill.execute(action="suggest_stay")["needs_choice"]
        second = offered["options"][1]["name"]

        result = skill.execute(action="choose_stay", choice=offered["options"][1]["ref"])
        assert result["success"] is True
        assert second in result["output"], result["output"]

        user_stops = [
            s for d in skill._current_trip_plan.days for s in d.stops
            if s.source == "user"
        ]
        assert len(user_stops) == 1, user_stops
        assert user_stops[0].label == second
        assert user_stops[0].label != "2"

    def test_the_stop_lands_on_the_day_that_was_offered(self):
        # ⚠️ The live bug: the offer was for day 2, the stop went to day 1.
        skill = _skill()
        _plan(skill)
        offered = skill.execute(action="suggest_stay")["needs_choice"]
        day_number = offered["day_index"] + 1

        skill.execute(action="choose_stay", choice=offered["options"][0]["ref"])
        landed = [
            d.day_index + 1 for d in skill._current_trip_plan.days
            if any(s.source == "user" for s in d.stops)
        ]
        assert landed == [day_number], landed

    def test_the_answer_is_read_against_the_shown_list_even_when_day_1_is_empty(self):
        # ⚠️ The exact regression. Day 1's boundary (2.0h) has no exit within
        # range, so the offer is for a later day. Resolving "1" against day 1
        # finds nothing and used to treat the digit as a name.
        #
        # The store holds only exit **71B**, which the route reaches at 4.71h —
        # 43 minutes past day 2's 4.0h boundary, and therefore the offer is for
        # day 2. Day 1's 2.0h boundary has nothing within the 90-minute window.
        skill = _skill(exit_store=FakeExitStore({
            (EXIT_HIGHWAY, "71B"): FakeExit(
                number="71B", state=EXIT_STATE, places=[FakePlace("Late Night Inn")],
            ),
        }))
        _plan(skill)

        offered = skill.execute(action="suggest_stay")["needs_choice"]
        assert offered is not None
        assert offered["day_index"] >= 1, offered["day_index"]

        skill.execute(action="choose_stay", choice="1")
        user_stops = [
            s for d in skill._current_trip_plan.days for s in d.stops
            if s.source == "user"
        ]
        assert len(user_stops) == 1, user_stops
        assert user_stops[0].label == offered["options"][0]["name"]

    def test_the_pending_offer_is_cleared_after_it_is_answered(self):
        # A second reply must not silently resolve against a stale list.
        skill = _skill()
        _plan(skill)
        skill.execute(action="suggest_stay")
        assert skill._pending_choice is not None
        skill.execute(action="choose_stay", choice="1")
        assert skill._pending_choice is None


def _routing_late_exit_store():
    """A store holding only exit **161**, which the fixture route reaches at
    1.52h — well before day 1's 4.74h boundary.

    So the forward scan has to move past day 1 before it finds a list, which is
    the condition the "answer the list that was shown" test needs.
    """
    return FakeExitStore({(EXIT_HIGHWAY, "161"): FakeExit(
        number="161", state=EXIT_STATE, places=[FakePlace("Early Exit Inn")],
    )})


# ---------------------------------------------------------------------------
# ⚠️ An overnight is a boundary, not elapsed time
# ---------------------------------------------------------------------------

class TestOvernightIsABoundaryNotElapsedTime:

    def test_choosing_a_hotel_does_not_move_any_arrival(self):
        # ⚠️ The live bug: a 12-hour dwell was summed into the arrival, so the
        # day reported finishing at 04:00 the next morning.
        skill = _skill()
        _plan(skill)
        before = [d.arrive_at for d in skill._current_trip_plan.days]
        skill.execute(action="suggest_stay")
        skill.execute(action="choose_stay", choice="1")
        assert [d.arrive_at for d in skill._current_trip_plan.days] == before

    def test_the_still_honours_the_arithmetic_invariant(self):
        skill = _skill()
        _plan(skill, travel_date="2027-01-10")
        skill.execute(action="suggest_stay")
        skill.execute(action="choose_stay", choice="1")
        for day in skill._current_trip_plan.days:
            dwell = sum(
                float(s.dwell_s) for s in day.stops
            ) / 60.0
            depart = datetime.fromisoformat(day.depart_at)
            arrive = datetime.fromisoformat(day.arrive_at)
            elapsed = (arrive - depart).total_seconds() / 60.0
            assert elapsed == pytest.approx(
                day.drive_s() / 60.0 + dwell, abs=1.0
            ), (day.day_index, elapsed, dwell)

    def test_the_stop_is_filed_as_an_overnight_with_its_provenance(self):
        skill = _skill()
        _plan(skill)
        offered = skill.execute(action="suggest_stay")["needs_choice"]
        skill.execute(action="choose_stay", choice=offered["options"][0]["ref"])
        stop = [s for d in skill._current_trip_plan.days for s in d.stops
                if s.source == "user"][0]
        assert stop.kind is StopKind.OVERNIGHT
        assert stop.exit_ref, "the exit reference is how the user checks it"
        assert stop.exit_url, "the source link is how the user verifies it"

    def test_a_url_never_lands_in_the_meal_field(self):
        # ``meal`` names the sitting, not the venue, and renders as one.
        skill = _skill()
        _plan(skill)
        skill.execute(action="suggest_stay")
        skill.execute(action="choose_stay", choice="1")
        for day in skill._current_trip_plan.days:
            for stop in day.stops:
                assert "http" not in (stop.meal or "")


# ---------------------------------------------------------------------------
# Naming a hotel we do not have
# ---------------------------------------------------------------------------

class TestNamingYourOwnHotel:

    def test_an_unrecognised_hotel_is_added_as_typed(self):
        # The traveller has told us what they booked. Second-guessing a person
        # about their own reservation is the wrong kind of helpful.
        skill = _skill()
        _plan(skill)
        skill.execute(action="suggest_stay")
        result = skill.execute(
            action="choose_stay", choice="The SpringHill Suites, 123 Main St")
        assert result["success"] is True
        stops = [s for d in skill._current_trip_plan.days for s in d.stops
                 if s.source == "user"]
        assert stops[-1].label == "The SpringHill Suites, 123 Main St"

    def test_an_empty_answer_is_refused(self):
        skill = _skill()
        _plan(skill)
        assert skill.execute(action="choose_stay", choice="")["success"] is False

    def test_choosing_without_a_plan_is_refused(self):
        skill = _skill()
        result = skill.execute(action="choose_stay", choice="1")
        assert result["success"] is False


# ---------------------------------------------------------------------------
# Degradation
# ---------------------------------------------------------------------------

class TestDegradation:

    def test_a_broken_exit_store_does_not_break_the_trip(self):
        class Broken:
            def exits_by_number(self, *a, **k):
                raise RuntimeError("database is locked")

        skill = _skill(exit_store=Broken())
        _plan(skill)
        assert skill.execute(action="suggest_stay")["success"] is True

    def test_a_route_with_no_usable_exits_does_not_break_the_trip(self):
        # The store holds an exit number the route never passes, so the join
        # finds nothing. The trip must still plan and the offer must simply be
        # empty.
        #
        # ⚠️ Not done by emptying ``route.steps``: ``Route`` is a *frozen*
        # dataclass, so the earlier version's ``route.exits = lambda: []``
        # silently did nothing and the test passed without testing anything.
        # ``dataclasses.replace`` is the way to vary a frozen route.
        import dataclasses

        skill = _skill(exit_store=FakeExitStore({
            (EXIT_HIGHWAY, "999"): FakeExit(
                number="999", state=EXIT_STATE, places=[FakePlace("Nowhere Inn")],
            ),
        }))
        _plan(skill)
        result = skill.execute(action="suggest_stay")
        assert result["success"] is True
        assert result["data"] is None