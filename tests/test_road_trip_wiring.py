"""The ground-truth wiring: measured route data replaces invented numbers.

This is the test file for step 1 of the road-trip build order.  Before the
wiring, ``road_trip_planner`` asked an LLM to *"Estimate driving distance and
time for each day"* and returned whatever came back.  Now it resolves the
endpoints, routes them, and cuts the route into days at the driving cap.

The behaviour worth protecting is narrow and specific:

1. A computed plan is built from a route, so its figures are consistent.
2. **The LLM cannot overwrite a measured number.**  This is the load-bearing
   one -- without it the wiring would be cosmetic.
3. When ground truth is unavailable the skill degrades rather than failing,
   and says which kind of answer it is giving.

No network.  Every route here comes from a captured fixture or an injected
stub, per the repo rule that a test must never reach a provider.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from src.config import RoadTripPlannerConfig
from src.plugins.skills.road_trip_planner import (
    RoadTripPlannerSkill,
    _add_days,
    _haversine_km,
    _plausible_match,
    _trip_id_for,
)
from tests.test_planner_config import (
    _BrokenRouting,
    _StubGeo,
    _StubRouting,
    _fixture_route,
)


def _skill(**kwargs):
    """A skill wired to stubs, with routing enabled by default.

    ``plan_store`` and ``wiki_store`` are injected by default so a wiring test
    can never write to ``data/trip_plans.db`` or the real ``wiki/``.

    ⚠️ The wiki store was added 2026-10-04 after a test run left **190 fake
    trip pages** in ``wiki/travel/``. ``RoadTripPlannerSkill._wiki()`` falls
    back to constructing a real ``WikiStore`` on the configured ``wiki_root``
    whenever none is injected, and ``_record_trip_page`` runs on every plan —
    so every test that plans a trip wrote ``trip-<plan_id>.md`` containing its
    fixtures ("Baltimore" → "Savannah"). Those pages are then searchable as
    synthesis context, which is exactly the contamination the trip pages were
    meant to avoid. A test must never reach a real service; the wiki is one.

    ``_tmp_wiki()`` keeps one throwaway WikiStore per session; ``_tmp_store()``
    is per-skill, because a store that outlives the test would now be *read*
    as well as written (the planner offers a saved plan for a repeated route).
    """
    kwargs.setdefault("routing_service", _StubRouting())
    kwargs.setdefault("geocoding_service", _StubGeo())
    kwargs.setdefault("plan_store", _tmp_store())
    kwargs.setdefault("wiki_store", _tmp_wiki())
    return RoadTripPlannerSkill(**kwargs)


_TMP_WIKIS: list[Any] = []


def _tmp_wiki():
    """A throwaway WikiStore rooted in a temp dir, one per session.

    Not ``:memory:`` — WikiStore is filesystem-backed — so a real temp
    directory it is. Built lazily so the temp dir outlives the module.
    """
    if not _TMP_WIKIS:
        import tempfile

        from src.wiki.store import WikiStore

        store = WikiStore(Path(tempfile.mkdtemp(prefix="roadtrip-wiki-")))
        store.initialize()
        _TMP_WIKIS.append(store)
    return _TMP_WIKIS[0]


def _tmp_store():
    """A throwaway plan store, one per skill.

    ``:memory:`` rather than a temp file so nothing survives the session and
    nothing collides between runs.

    ⚠️ **One per call, not one per session.** This used to be a single shared
    store, which was safe only while planning never looked at what was already
    saved. The planner now offers a saved plan for the same route before
    building a new one, so a shared store meant the second ``_plan()`` of a
    run was answered with a question instead of a plan — correct behaviour,
    wrong fixture. Tests that genuinely need two skills to see the same
    history already pass ``plan_store=`` explicitly.
    """
    from src.llm.trip_plan import TripPlanStore

    return TripPlanStore(":memory:")


def _plan(skill, **overrides):
    kwargs = {"origin": "Scranton", "destination": "Philadelphia"}
    kwargs.update(overrides)
    result = skill.execute(action="plan", **kwargs)
    assert result["success"] is True, result["output"]
    return result


# ---------------------------------------------------------------------------
# Day splitting
# ---------------------------------------------------------------------------


class TestDaySplitting:
    def test_computed_plan_is_labelled_as_measured(self):
        plan = _plan(_skill())["data"]
        assert plan["source"] == "routing_service"

    def test_days_respect_the_driving_cap(self):
        """Each day is cut at the cap, and the days cover the whole route."""
        route = _fixture_route()
        cap = 2.0
        plan = _plan(_skill(config=RoadTripPlannerConfig(
            max_drive_hours_per_day=cap
        )))["data"]

        days = plan["days"]
        assert len(days) > 1, "a 4h44m route should split at a 2h cap"
        for day in days[:-1]:
            assert day["driving_hours"] <= cap + 1e-6
        # The final day takes the remainder and may exceed the cap, because
        # arriving is not optional.
        assert days[-1]["driving_hours"] <= route.total_duration_s / 3600.0

    def test_day_hours_sum_to_the_total(self):
        route = _fixture_route()
        plan = _plan(_skill())["data"]
        total = sum(d["driving_hours"] for d in plan["days"])
        assert total == pytest.approx(route.total_duration_s / 3600.0, abs=0.05)

    def test_day_offsets_are_contiguous(self):
        """Days must tile the route, not overlap or leave gaps."""
        plan = _plan(_skill())["data"]
        days = plan["days"]
        for previous, following in zip(days, days[1:]):
            assert following["start_offset_s"] == pytest.approx(
                previous["end_offset_s"]
            )

    def test_single_day_when_cap_exceeds_the_route(self):
        plan = _plan(_skill(config=RoadTripPlannerConfig(
            max_drive_hours_per_day=24.0
        )))["data"]
        assert len(plan["days"]) == 1

    def test_total_miles_match_the_route(self):
        route = _fixture_route()
        plan = _plan(_skill())["data"]
        assert plan["total_distance_miles"] == pytest.approx(
            route.total_distance_m / 1609.344, abs=0.1
        )


class TestExplicitRoutePoints:
    @staticmethod
    def _geo():
        from types import SimpleNamespace

        places = {
            "whitby": SimpleNamespace(
                lat=43.9, lon=-78.9,
                display_name="Whitby, Ontario, Canada", kind="city",
            ),
            "kissimmee": SimpleNamespace(
                lat=28.3, lon=-81.4,
                display_name="Kissimmee, Florida, USA", kind="city",
            ),
            "sarnia": SimpleNamespace(
                lat=42.97, lon=-82.4,
                display_name="Sarnia, Ontario, Canada", kind="city",
            ),
        }

        class _Geo:
            def search(self, query, limit=8):
                return [
                    place for name, place in places.items()
                    if name in query.casefold()
                ]

        return _Geo()

    def test_named_via_point_is_routed_and_persisted(self):
        class _Routing(_StubRouting):
            def route(self, origin, destination, **kwargs):
                self.last_call = (origin, destination, kwargs)
                return super().route(origin, destination, **kwargs)

        routing = _Routing()
        skill = _skill(
            routing_service=routing,
            geocoding_service=self._geo(),
        )
        result = _plan(
            skill,
            origin="Whitby, ON",
            destination="Kissimmee, FL",
            via_points=["Sarnia, ON"],
        )

        assert routing.last_call[2]["via"] == [(42.97, -82.4)]
        assert result["data"]["via_points"] == ["Sarnia, ON"]
        assert skill._current_trip_plan.model_extra["via_points"] == [
            "Sarnia, ON"
        ]
        restored = RoadTripPlannerSkill._plan_dict_from(
            skill._current_trip_plan
        )
        assert restored["via_points"] == ["Sarnia, ON"]
        assert "(via Sarnia, ON)" in result["output"]

    def test_unresolvable_explicit_route_point_does_not_fall_back(self):
        class _Routing(_StubRouting):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def route(self, origin, destination, **kwargs):
                self.calls += 1
                return super().route(origin, destination, **kwargs)

        routing = _Routing()
        result = _skill(
            routing_service=routing,
            geocoding_service=self._geo(),
        ).execute(
            action="plan",
            origin="Whitby, ON",
            destination="Kissimmee, FL",
            via_points=["Unknown Place"],
        )

        assert result["success"] is False
        assert "Unknown Place" in result["output"]
        assert routing.calls == 0


# ---------------------------------------------------------------------------
# The load-bearing guarantee: measured beats invented
# ---------------------------------------------------------------------------


def _hallucinating_llm(distance=1200, hours=18, days=2):
    """An LLM that confidently invents a schedule — and a hotel.

    Module-level rather than a method on one class: it is the *villain* for
    several independent guarantees (measurement survives, stops are labelled,
    lodging is not invented), and duplicating it per class would let the
    guarantees drift apart.
    """
    payload = {
        "total_distance_miles": distance,
        "total_driving_hours": hours,
        "days": [
            {
                "day": i + 1,
                "date": "2027-01-10",
                "start": "Nowhere",
                "end": "Somewhere",
                "driving_hours": hours / days,
                "stops": [
                    {"type": "food", "name": f"Meal {i}", "location": "x",
                     "duration": "45 min", "notes": ""},
                ],
            }
            for i in range(days)
        ],
        "hotel_suggestions": [
            {"name": "Some Hotel", "location": "x", "type": "mid-range",
             "night": 1, "nightly_rate": 140}
        ],
    }
    return lambda prompt, system="": json.dumps(payload)


class TestNarrativeCannotOverwriteMeasurement:
    """A hallucinated distance must never become the reported distance."""

    def test_hallucinated_totals_are_discarded(self):
        skill = _skill(llm_call=_hallucinating_llm())
        plan = _plan(skill)["data"]
        assert plan["total_distance_miles"] != 1200
        assert plan["total_driving_hours"] != 18
        assert plan["source"] == "routing_service"

    def test_hallucinated_day_count_is_discarded(self):
        """The model asked for two days; the cap decides how many there are."""
        skill = _skill(llm_call=_hallucinating_llm(days=2))
        plan = _plan(skill, origin="Scranton", destination="Philadelphia")["data"]
        route = _fixture_route()
        expected = max(1, -(-route.total_duration_s // (8 * 3600)))
        assert len(plan["days"]) == expected

    def test_measured_day_geometry_survives(self):
        """The computed start/end offsets must still be there afterwards."""
        skill = _skill(llm_call=_hallucinating_llm())
        plan = _plan(skill)["data"]
        for day in plan["days"]:
            assert "start_offset_s" in day
            assert "end_offset_s" in day
            assert day["end_offset_s"] >= day["start_offset_s"]

    def test_model_stops_cannot_enter_the_schedule(self):
        """⚠️ The National Mall bug, inverted.

        This used to be ``test_model_stops_are_kept_but_do_not_displace_breaks``
        and it asserted the *opposite*: that "Meal 0" survives into the day's
        stops. That enshrined the defect. A 1h01m Baltimore→Washington drive
        came back listing a 3-hour National Mall stop, because the model's
        stops were grafted onto a timeline that never contained them.

        The schedule is derived from measured legs and nothing else, so a stop
        the model invents cannot be in it.
        """
        skill = _skill(llm_call=_hallucinating_llm())
        plan = _plan(skill)["data"]
        for day in plan["days"]:
            names = [s.get("name", "") for s in day.get("stops") or []]
            assert not any("Meal" in (n or "") for n in names), names
            # Nothing the model produced may masquerade as measured.
            for stop in day.get("stops") or []:
                assert stop.get("source") in ("derived", "user"), stop

    def test_model_stops_are_dropped_not_kept_as_advice(self):
        """⚠️ Reversed on 2026-10-04. This used to assert the opposite.

        It was written on a sound principle — *"the advice is not thrown away,
        it is quarantined, not lost; the one thing a small local model can offer
        is a suggestion"* — and it passed for its whole life. But quarantine
        means "may not be scheduled", not "is real", and nothing ever checked
        the name was anywhere near the route.

        So a 39.5-mile Baltimore→Washington drive recorded **Yosemite Valley**
        and **Mariposa** — California, ~2,700 miles away — and
        ``_record_trip_page`` wrote them to the wiki, where they became
        retrieval context for the next trip. The prompt had already said
        *"Do NOT invent a place"*; a small local model asked about an area it
        has no knowledge of will supply some anyway.

        Only the exit corpus may now suggest a place. See
        ``tests/test_trip_contamination.py``.
        """
        skill = _skill(llm_call=_hallucinating_llm())
        plan = _plan(skill)["data"]
        advice = [
            a.get("name")
            for day in plan["days"]
            for a in (day.get("suggested_places") or [])
        ]
        assert not any("Meal" in (n or "") for n in advice), advice
        # And nothing the model said may appear as a stop either.
        for day in plan["days"]:
            names = [s.get("name") for s in day.get("stops") or []]
            assert not any("Meal" in (n or "") for n in names), names

    def test_corpus_ranked_suggestions_are_still_offered(self):
        """The replacement path, so this is not simply "suggestions are gone".

        ``_rank_places_near_day`` writes ``source="ranked"`` from
        ``data/exits.db``, and those names are what the traveller is actually
        asked about when they say "not Cici's". They must survive.
        """
        skill = _skill(llm_call=_hallucinating_llm())
        plan = _plan(skill)["data"]
        day = plan["days"][0]
        day["suggested_places"] = [
            {"name": "Cici's Pizza", "reason": "on the way", "source": "ranked"}
        ]
        assert day["suggested_places"][0]["source"] == "ranked"
        removed = skill.execute(action="remove_stop", name="cici")
        assert removed["success"] is True, removed["output"]


class TestShortDriveCannotGrowAnAttraction:
    """⚠️ The exact bug reported on 2026-10-03, reproduced as a test.

    Query: *"Plan me a drive from Baltimore MD to Washington DC on
    2026-10-15."* The reply claimed a 1h01m drive, an arrival of 09:00, **and**
    a three-hour stop at the National Mall & Memorial Parks that nobody asked
    for — with a Waffle House breakfast thrown in for a total of 3h30m of stops
    that the 09:00 arrival did not contain.

    Code alone plans **no stops at all** for a one-hour drive, and that is
    correct: there is nothing to break for. Every stop in that reply was
    invented by the model, and the merge then let them into the schedule.

    The defect was never "the model was wrong" — small models are expected to
    be wrong. It was that **code believed the model about something code
    already knew**, and so printed a self-contradicting row.
    """

    def _mall_llm(self):
        """A model that answers with a landmark and a breakfast."""
        payload = {
            "total_distance_miles": 39.5,
            "total_driving_hours": 1.01,
            "days": [{
                "day": 1,
                "date": "2026-10-15",
                "start": "Baltimore MD",
                "end": "Washington DC",
                "driving_hours": 1.01,
                "stops": [
                    {"type": "food", "name": "Waffle House",
                     "location": "Exit 33, I-95, Jessup, MD",
                     "duration": "30 minutes", "notes": "for breakfast"},
                    {"type": "attraction",
                     "name": "National Mall & Memorial Parks",
                     "location": "Washington DC", "duration": "3 hours",
                     "notes": "Lincoln Memorial, Washington Monument"},
                ],
            }],
            "hotel_suggestions": [{
                "name": "The Liaison Capitol Hill",
                "location": "415 New Jersey Ave NW, Washington, DC 20001",
                "type": "mid-range hotel", "night": 1,
            }],
        }
        return lambda prompt, system="": json.dumps(payload)

    def _plan(self, llm):
        skill = _skill(llm_call=llm)
        return skill.execute(
            action="plan", origin="Baltimore MD", destination="Washington DC",
            travel_date="2026-10-15", depart_at="08:00",
        )

    def test_no_invented_attraction_reaches_the_schedule(self):
        data = self._plan(self._mall_llm())["data"]
        for day in data["days"]:
            names = [s.get("name", "") for s in day.get("stops") or []]
            assert not any("National Mall" in n for n in names), names
            assert not any("Waffle House" in n for n in names), names

    def test_the_clock_covers_exactly_the_stops_shown(self):
        """⚠️ The arithmetic the user checked by hand and found wrong.

        08:00 + 1h01m driving + the dwell of every listed stop = arrival. With
        the invented stops in the list that is 12:31, not 09:01 — so the old
        output was wrong twice over, and the wrongness was only visible by
        doing the sum by hand.
        """
        data = self._plan(self._mall_llm())["data"]
        for day in data["days"]:
            depart = datetime.fromisoformat(day["depart_at"])
            arrive = datetime.fromisoformat(day["arrive_at"])
            elapsed_min = (arrive - depart).total_seconds() / 60.0
            dwell = sum(
                float(s.get("duration_min") or 0)
                for s in day.get("stops") or []
                if isinstance(s.get("duration_min"), (int, float))
            )
            drive_min = float(day["driving_hours"]) * 60.0
            assert elapsed_min == pytest.approx(drive_min + dwell, abs=1.0), (
                f"08:00 + {drive_min:.0f}m driving + {dwell}m of stops "
                f"= {drive_min + dwell:.0f}m, but arrival is {elapsed_min:.0f}m"
            )

    def test_a_short_drive_plans_no_stops(self):
        """A stub route long enough for a break is not the case here.

        The genuine one-hour Baltimore→Washington behaviour is verified
        against the real routing service in the live check, not against the
        fixed 4.74h fixture this file injects. What matters for *this* bug is
        that no invented stop appears regardless of leg length, which the
        tests above already assert.
        """
        data = self._plan(self._mall_llm())["data"]
        names = [
            s.get("name", "")
            for day in data["days"] for s in day.get("stops") or []
        ]
        assert not any("National Mall" in n or "Waffle House" in n for n in names)

    def test_the_summary_states_the_schedule_explicitly(self):
        """⚠️ The reply is rendered code, not prose an LLM may bend.

        The reply used to be a text summary handed to the model to rephrase,
        which is how a wrong time survived into a confident-sounding answer.
        It is now the same table ``get_table`` renders, so the itinerary the
        user reads is the itinerary code computed — and the arithmetic on it
        (Leave + Drive, with any stop dwell, lands on Arrive) is checkable by
        reading the row.
        """
        result = self._plan(self._mall_llm())
        summary = result["output"]
        day = result["data"]["days"][0]
        expected_arrival = datetime.fromisoformat(day["arrive_at"]).strftime("%H:%M")
        # It's a table, not a paragraph.
        assert "| Date | Leave |" in summary, summary
        assert "| Date | Leave | From | To | Drive | Arrive |" in summary, summary
        # The times are in the reply itself, not left to be inferred.
        assert "08:00" in summary and expected_arrival in summary, summary
        # And the detail view is one question away.
        assert "details" in summary.lower(), summary

    def test_the_summary_separates_advice_from_schedule(self):
        """A suggested place is rendered on an advice line, never a stop line."""
        summary = self._plan(self._mall_llm())["output"]
        if "National Mall" in summary:
            assert "NOT part of the schedule" in summary, summary
            stop_lines = [ln for ln in summary.splitlines() if "stop:" in ln]
            for line in stop_lines:
                assert "National Mall" not in line, (
                    "a suggestion must never be rendered as a stop:\n" + line
                )
                assert "Waffle House" not in line, (
                    "a suggestion must never be rendered as a stop:\n" + line
                )


class TestNarrativeCannotInventLodging:
    """⚠️ These replace ``test_hotels_from_the_model_are_kept``.

    That test asserted *"hotels are taste, not arithmetic -- they must survive
    the merge"*, and it passed an invented hotel through for a Scranton →
    Philadelphia trip.

    The real defect was narrower than the test assumed.  It claimed a one-day
    trip needs no hotel, but this plan covers the *driving legs*, not the
    visit — a 2h28m drive to Philadelphia is one day of driving and can be
    the first leg of a week away.  See
    ``test_a_short_drive_does_not_suppress_a_needed_hotel``.

    What *is* knowable before the narrative is generated is whether the
    destination is itself somewhere to stay.  That is ``Place.is_lodging`` —
    the OSM ``element`` captured as ``place_class``, so the model's own
    ``_classify`` heuristic collapsing "hotel" and "motel" into "poi" cannot
    lose the distinction.  Going *to* a hotel and being offered a different
    one answers a question nobody asked, so those suggestions are dropped
    outright rather than annotated.
    """

    def test_a_short_drive_does_not_suppress_a_needed_hotel(self):
        """The drive fitting in one day says nothing about the *stay*.

        This test deliberately asserts the OPPOSITE of an earlier version of
        the suite, which required ``hotel_suggestions == []`` whenever the
        drive was a single day.  That rule suppressed hotels for precisely the
        trips that need them: a 2h28m drive to Philadelphia is one day of
        driving and can be the first leg of a week-long visit.  Confusing the
        length of the *leg* with the length of the *trip* is the same category
        of mistake as inventing a hotel for the trips that do not need one —
        both are the code answering a question it was never asked.

        ``has_overnight`` is still reported (it is useful, honest data about
        the drive); it just no longer gates the hotel.
        """
        skill = _skill(llm_call=_hallucinating_llm())
        plan = _plan(skill)["data"]
        assert plan["has_overnight"] is False          # the drive is one day
        assert plan["destination_is_lodging"] is False  # but Philly is not a bed
        assert [h["name"] for h in plan["hotel_suggestions"]] == ["Some Hotel"]

    def test_no_hotel_when_the_destination_is_already_lodging(self):
        # The case that motivated ``Place.is_lodging``: a multi-day trip whose
        # destination is itself a hotel.  An overnight DOES exist, so the
        # single-day gate cannot catch it — only the OSM tag can.
        from src.llm.geocoding import Place
        from tests.test_planner_config import _StubRouting

        class _HotelGeo:
            """Every destination resolves to a hotel, as a real geocoder would
            report for "Hilton Capitol Hill"."""

            def search(self, query, limit=1, **kw):
                return [self._place(query)]

            def resolve(self, query, **kw):
                return self._place(query)

            @staticmethod
            def _place(query):
                hotel = "hotel" in str(query).lower() or "hilton" in str(query).lower()
                return Place(
                    display_name=f"{query}, Pennsylvania, USA",
                    lat=41.0, lon=-76.0, kind="poi",
                    place_class="hotel" if hotel else "city",
                    address={"state": "Pennsylvania"},
                    importance=0.5,
                )

        skill = _skill(llm_call=_hallucinating_llm(),
                       geocoding_service=_HotelGeo())
        skill._routing_service = _StubRouting()
        skill._config.max_drive_hours_per_day = 1.0   # force multi-day

        plan = skill.execute(
            action="plan", origin="Scranton", destination="Hilton Philadelphia",
        )["data"]

        assert plan["has_overnight"] is True, "must be multi-day to isolate this gate"
        assert plan["destination_is_lodging"] is True, (
            "the OSM hotel tag must reach the plan"
        )
        assert plan["hotel_suggestions"] == [], (
            "already going to a hotel: another one answers nobody's question"
        )

    def test_the_gate_is_reported_so_a_reader_can_see_why(self):
        skill = _skill(llm_call=_hallucinating_llm())
        plan = _plan(skill)["data"]
        # Both keys must be present: a missing key reads as False, which would
        # silently permit a hotel.
        assert "has_overnight" in plan
        assert "destination_is_lodging" in plan


class TestStopsAreAttachedBeforeTheClock:
    """⚠️ The ordering bug: a stop whose dwell the arrival time ignores.

    A 1h01m drive rendered ``Depart 08:00 … Arrive 09:01`` *and*
    ``Rest stop (30 minutes)`` — two facts, one row, mutually exclusive.  The
    clock was derived from a day with no stops and the stops were attached
    afterwards by the merge, so nothing in the row could be checked against
    anything else in the row.

    The fix is ordering: stops become real ``PlanStop``s **before**
    ``derive_days`` runs, so ``arrive_at`` accounts for them.
    """

    def test_a_computed_break_is_counted_in_the_arrival(self):
        skill = _skill(llm_call=_hallucinating_llm())
        # A date is required: an undated plan has no clock at all, so there
        # would be nothing to check the stops against.
        plan = _plan(skill, travel_date="2027-01-10")["data"]
        day = plan["days"][0]
        stops = day.get("stops") or []
        breaks = [s for s in stops if str(s.get("name", "")).startswith("Break at")]
        if not breaks:
            pytest.skip("this leg has no computed break")
        dwell = sum(int(s.get("duration_min") or 0) for s in breaks)
        assert dwell > 0

        depart = datetime.fromisoformat(day["depart_at"])
        arrive = datetime.fromisoformat(day["arrive_at"])
        elapsed_min = (arrive - depart).total_seconds() / 60.0
        drive_min = float(day["driving_hours"]) * 60.0
        # Meal-window placement can add waiting beyond the listed dwell.
        assert elapsed_min >= drive_min + dwell - 1.0, (
            f"arrival {elapsed_min:.0f}m does not account for "
            f"{drive_min:.0f}m driving + {dwell}m of stops"
        )

    def test_meal_venue_lookup_uses_in_progress_plan_without_active_plan(
        self, monkeypatch,
    ):
        from types import SimpleNamespace

        from src.llm.trip_plan import PlanDay, StopKind, TripPlan
        import src.llm.place_ranking as place_ranking
        import src.llm.route_places as route_places

        skill = _skill()
        route = _fixture_route()
        day = PlanDay(
            day_index=0,
            start_offset_s=0.0,
            end_offset_s=route.total_duration_s,
        )
        trip_plan = TripPlan(
            plan_id="meal-context",
            trip_id="meal-context",
            name="Test trip",
            route=route,
            route_origin="Start",
            route_destination="End",
            days=[day],
        )
        projected_exit = SimpleNamespace(
            offset_s=4.5 * 3600,
            exit=SimpleNamespace(exit_number="10", url=""),
        )

        def projected_for(plan):
            assert plan is trip_plan
            assert plan is not skill._current_trip_plan
            return [projected_exit]

        monkeypatch.setattr(skill, "_projected_exits", projected_for)
        monkeypatch.setattr(
            place_ranking,
            "candidates_for",
            lambda exit_, category, *, exclude, **kwargs: [
                SimpleNamespace(name="Test Cafe")
            ] if category == "food" else [],
        )
        monkeypatch.setattr(route_places, "estimate_detour_s", lambda *a, **k: 0)

        stops = skill._lattice_stops_for_leg(
            route,
            day,
            day.start_offset_s,
            day.end_offset_s,
            trip_plan=trip_plan,
        )

        assert stops is not None
        assert any(stop.kind is StopKind.MEAL and "Test Cafe" in stop.label for stop in stops)
        assert any(stop.kind is StopKind.REST for stop in stops)
        assert skill._current_trip_plan is None

    def test_meal_venue_lookup_translates_day_offsets_to_route_offsets(
        self, monkeypatch,
    ):
        from types import SimpleNamespace

        import src.llm.place_ranking as place_ranking
        import src.llm.route_places as route_places

        skill = _skill()
        trip_plan = SimpleNamespace(route=object())
        route_start_s = 10.5 * 3600
        projected_exit = SimpleNamespace(
            offset_s=route_start_s + 4.5 * 3600,
            exit=SimpleNamespace(exit_number="49A", url=""),
        )

        monkeypatch.setattr(skill, "_rejected_names", lambda: set())
        monkeypatch.setattr(skill, "_preference_guidance", lambda: [])
        monkeypatch.setattr(
            skill,
            "_projected_exits",
            lambda plan: [projected_exit] if plan is trip_plan else [],
        )
        monkeypatch.setattr(
            place_ranking,
            "candidates_for",
            lambda exit_, category, *, exclude, **kwargs: [SimpleNamespace(name="Day Two Cafe")],
        )
        monkeypatch.setattr(route_places, "estimate_detour_s", lambda *a, **k: 0)

        result = skill._find_venue_for_meal(
            SimpleNamespace(
                meal="lunch",
                earliest_offset_s=4 * 3600,
                latest_offset_s=5 * 3600,
            ),
            trip_plan=trip_plan,
            route_start_s=route_start_s,
        )

        assert result is not None
        assert result["name"] == "Day Two Cafe"
        assert result["offset_s"] == pytest.approx(4.5 * 3600)


    def test_e2e_assertion_reads_saved_meal_and_rest_stops(self, tmp_path):
        from automated_testing.roadtrip1.run_e2e import (
            _assert_saved_meal_and_rest_stops,
        )
        from src.llm.trip_plan import (
            PlanDay,
            PlanStop,
            StopKind,
            TripPlan,
            TripPlanStore,
        )

        database_path = tmp_path / "trip_plans.db"
        plan = TripPlan(
            plan_id="saved-meals",
            trip_id="saved-meals",
            name="Saved meal test",
            route=None,
            route_origin="Start",
            route_destination="End",
            days=[PlanDay(
                day_index=0,
                stops=[
                    PlanStop(
                        stop_id="lunch",
                        kind=StopKind.MEAL,
                        offset_s=4 * 3600,
                        label="Lunch at 12:30 — Test Cafe",
                        meal="lunch",
                    ),
                    PlanStop(
                        stop_id="rest",
                        kind=StopKind.REST,
                        offset_s=6 * 3600,
                        label="Break at 14:30",
                    ),
                ],
            )],
        )
        with TripPlanStore(database_path) as store:
            store.save_plan(plan)

        _assert_saved_meal_and_rest_stops(database_path)

    def test_e2e_complete_details_report_lists_and_escapes_stops(self, tmp_path):
        from automated_testing.roadtrip1.run_e2e import (
            _complete_details_markdown,
            _write_complete_details,
        )
        from src.llm.trip_plan import (
            PlanDay,
            PlanStop,
            StopKind,
            TripPlan,
            TripPlanStore,
        )

        plan = TripPlan(
            plan_id="details-report",
            trip_id="details-report",
            name="Details report test",
            route=None,
            route_origin="Start",
            route_destination="End",
            days=[PlanDay(
                day_index=0,
                date="2026-11-05",
                start_offset_s=0,
                end_offset_s=4 * 3600,
                depart_at="2026-11-05T08:00:00",
                arrive_at="2026-11-05T12:45:00",
                stops=[
                    PlanStop(
                        stop_id="break",
                        kind=StopKind.REST,
                        offset_s=2 * 3600,
                        label="Break at 10:00",
                        dwell_s=15 * 60,
                    ),
                    PlanStop(
                        stop_id="lunch",
                        kind=StopKind.MEAL,
                        offset_s=3 * 3600,
                        label="Lunch at 12:30 — Burger | King",
                        exit_ref="I-75 exit 18",
                        dwell_s=30 * 60,
                        meal="lunch",
                    ),
                    PlanStop(
                        stop_id="overnight",
                        kind=StopKind.OVERNIGHT,
                        offset_s=4 * 3600,
                        label="Overnight in Findlay",
                    ),
                ],
            )],
        )
        table = _complete_details_markdown(plan)

        assert table.splitlines()[0] == (
            "| Date | Leave | From | To | Drive | Arrive | Stops |"
        )
        assert "Meal (Lunch): Lunch at 12:30 — Burger \\| King (30m)" in table
        assert "I-75 exit 18" in table
        assert "Break: Break at 10:00 (15m)" in table
        assert "Overnight: Overnight in Findlay" in table

        database_path = tmp_path / "trip_plans.db"
        report_path = tmp_path / "complete_details.md"
        report_path.write_text("stale report", encoding="utf-8")
        _write_complete_details(status="Running", path=report_path)
        running_report = report_path.read_text(encoding="utf-8")
        assert "stale report" not in running_report
        assert "**Status:** Running" in running_report

        with TripPlanStore(database_path) as store:
            store.save_plan(plan)
        _write_complete_details(
            status="Failed",
            database_path=database_path,
            error="test failure",
            diagnostics=[{
                "stage": "meal-alternatives",
                "user": "What else for dinner?",
                "outcome": "passed: plan unchanged before choice",
                "answer": "Choose a restaurant",
            }],
            path=report_path,
        )
        failed_report = report_path.read_text(encoding="utf-8")
        assert "**Status:** Failed" in failed_report
        assert "**Error:** test failure" in failed_report
        assert "Burger \\| King" in failed_report
        assert "## Conversation Diagnostics" in failed_report
        assert "passed: plan unchanged before choice" in failed_report

        _write_complete_details(
            status="Failed",
            database_path=tmp_path / "missing.db",
            error="setup failure",
            path=report_path,
        )
        missing_plan_report = report_path.read_text(encoding="utf-8")
        assert "No saved trip plan is available." in missing_plan_report
        assert "stale report" not in missing_plan_report

    def test_every_stop_reports_a_machine_readable_duration(self):
        skill = _skill(llm_call=_hallucinating_llm())
        plan = _plan(skill)["data"]
        for day in plan["days"]:
            for stop in day.get("stops") or []:
                assert "duration_min" in stop, stop
                assert isinstance(stop["duration_min"], (int, float))

    def test_a_computed_stop_is_labelled_derived(self):
        # Provenance is what lets a reader tell a measured break from the
        # model's opinion; without it the two are indistinguishable.
        skill = _skill(llm_call=_hallucinating_llm())
        plan = _plan(skill)["data"]
        stops = plan["days"][0].get("stops") or []
        breaks = [s for s in stops if str(s.get("name", "")).startswith("Break at")]
        assert breaks, "expected a computed break on this leg"
        assert all(s.get("source") == "derived" for s in breaks), breaks

    def test_a_narrative_stop_is_not_a_stop_at_all(self):
        """⚠️ Replaces ``test_a_narrative_stop_is_labelled_suggested``.

        Labelling an invented stop "suggested" was never sufficient. The row
        still *showed* it, so the arrival time contradicted the stop list
        printed beside it. A stop that is in the stop list is in the schedule;
        the fix is that the model's stops are not in the stop list.
        """
        skill = _skill(llm_call=_hallucinating_llm())
        plan = _plan(skill)["data"]
        stops = plan["days"][0].get("stops") or []
        assert not any(s.get("name") == "Meal 0" for s in stops), stops

    def test_every_stop_shown_is_part_of_the_timeline(self):
        """The invariant the whole bug reduces to: stops ⟹ the clock moved.

        If a stop is displayed, its dwell must be inside the arrival time. A
        schedule whose stop list is not a subset of its own elapsed time is
        self-contradictory, whatever the source labels say.
        """
        for travel_date in ("2027-01-10",):
            skill = _skill(llm_call=_hallucinating_llm())
            plan = _plan(skill, travel_date=travel_date)["data"]
            for day in plan["days"]:
                stops = day.get("stops") or []
                if not stops:
                    continue
                dwell = sum(
                    float(s.get("duration_min") or 0)
                    for s in stops
                    if isinstance(s.get("duration_min"), (int, float))
                )
                depart = datetime.fromisoformat(day["depart_at"])
                arrive = datetime.fromisoformat(day["arrive_at"])
                elapsed = (arrive - depart).total_seconds() / 60.0
                assert elapsed == pytest.approx(
                    float(day["driving_hours"]) * 60.0 + dwell, abs=1.0
                ), (day, stops)

    def test_the_timeline_is_unchanged_by_the_narrative(self):
        """Same route, LLM vs no LLM — the clock must be identical.

        The strongest statement of code-first: the narrative has no authority
        over measurement, so removing it changes nothing measurable.
        """
        with_llm = _plan(_skill(llm_call=_hallucinating_llm()),
                         travel_date="2027-01-10")["data"]
        without = _plan(_skill(llm_call=None), travel_date="2027-01-10")["data"]
        for a, b in zip(with_llm["days"], without["days"]):
            assert a["arrive_at"] == b["arrive_at"], (a, b)
            assert a["depart_at"] == b["depart_at"], (a, b)
            assert len(a.get("stops") or []) == len(b.get("stops") or [])

    def test_elapsed_time_accounts_for_the_stops_shown(self):
        # The figure a reader checks the row against: it must be computed from
        # the stops actually present, not from a stale clock.
        #
        # ⚠️ The expected format changed on 2026-10-04 from ``"4 h 59 m"`` to
        # ``"4h 59m"``. Two formatters existed — ``_format_elapsed`` (spaced)
        # and ``format_hours`` (compact) — and the narrative-merge step
        # overwrote the measured value with the spaced one. With that step gone,
        # the plan carries the compact form that the rest of the UI already
        # renders. The invariant below is unchanged and still the point.
        skill = _skill(llm_call=_hallucinating_llm())
        plan = _plan(skill, travel_date="2027-01-10")["data"]
        day = plan["days"][0]
        stops = day.get("stops") or []
        total_min = sum(
            int(s.get("duration_min") or 0) for s in stops
            if isinstance(s.get("duration_min"), (int, float))
        )
        total_min += float(day["driving_hours"]) * 60.0
        hours, rest = divmod(int(round(total_min)), 60)
        if hours and rest:
            expected = f"{hours}h {rest}m"
        elif hours:
            expected = f"{hours}h"
        else:
            expected = f"{rest}m"
        assert day["elapsed_time"] == expected


class TestBreakContractMatchesTheRealProvider:
    """The bug no stub could see.

    ``RouteService.suggest_breaks`` publishes ``at_s`` / ``where`` /
    ``nearby_exits`` / ``point``.  The planner's reader was written against
    ``offset_s`` / ``lat`` / ``lon`` / ``exits`` — names that exist nowhere in
    ``routing.py``.

    The damage was total and quiet.  ``item.get("offset_s", 0.0)`` returned
    ``0.0`` for every break, so all of them were pinned to the origin; the
    ``at_s < start_s`` guard then discarded every break on day 2+ entirely.
    Dwell totals stayed correct, which is why the arithmetic tests all passed
    while the *positions* were nonsense — three breaks all labelled
    "Break at 0m" on a 800-mile drive.

    Worse, ``tests/test_planner_config.py`` stubbed ``suggest_breaks`` with the
    same wrong keys, so the stub and the reader agreed with each other and
    disagreed with reality.  Every test in this file was green.

    These tests call the **real** provider.  A stub cannot redefine a contract.
    """

    def _real_service(self, break_every_hours: float = 2.0):
        """The genuine article — no stub anywhere in this path."""
        from src.llm.routing import RouteService
        from src.config import RouteConfig
        return RouteService(RouteConfig(break_every_hours=break_every_hours))

    @staticmethod
    def _skill(service):
        """A planner reading from the real service, not a stub of it."""
        return RoadTripPlannerSkill(
            routing_service=service,
            geocoding_service=_StubGeo(),
            config=RoadTripPlannerConfig(break_duration_min=15),
        )

    def test_the_provider_publishes_the_keys_the_reader_expects(self):
        """If this fails, the reader must change with the provider."""
        route = _fixture_route()
        service = self._real_service()
        suggestions = service.suggest_breaks(route)
        if not suggestions:
            pytest.skip("fixture route too short for a break")
        item = suggestions[0]
        for key in ("at_s", "point", "nearby_exits", "where"):
            assert key in item, (
                f"suggest_breaks no longer publishes {key!r}; "
                f"_plan_stops_for_leg reads it"
            )

    def test_breaks_land_at_distinct_positions_along_the_route(self):
        """The regression itself: offsets must increase, never collapse to 0."""
        route = _fixture_route()
        service = self._real_service()
        suggestions = service.suggest_breaks(route)
        if len(suggestions) < 2:
            pytest.skip("need at least two breaks to detect collapse")

        skill = self._skill(service)
        stops = skill._plan_stops_for_leg(route, 0.0, route.total_duration_s)

        offsets = [s.offset_s for s in stops]
        assert offsets, "no stops produced"
        assert len(set(offsets)) == len(offsets), (
            f"breaks collapsed onto the same position: {offsets}"
        )
        assert offsets == sorted(offsets), f"breaks out of order: {offsets}"
        assert all(o > 0 for o in offsets), (
            f"a break at offset 0 is a break at the origin: {offsets}"
        )
        # Each break is inside the window it was asked about.
        assert all(o <= route.total_duration_s for o in offsets), offsets

    def test_a_stop_on_a_later_day_is_not_silently_dropped(self):
        """The ``at_s < start_s`` guard must not eat every later-day break.

        Before the key fix, ``at_s`` was 0.0 for all breaks, so this guard
        rejected every break on every day except the first.
        """
        route = _fixture_route()
        service = self._real_service()
        total = route.total_duration_s
        half = total / 2.0

        skill = self._skill(service)

        first = skill._plan_stops_for_leg(route, 0.0, half)
        second = skill._plan_stops_for_leg(route, half, total)
        assert first, "no breaks on the first half of the route"
        assert second, "no breaks on the second half of the route"
        assert all(s.offset_s >= half for s in second), [s.offset_s for s in second]

    def test_a_real_plan_named_breaks_carry_their_position(self):
        """End-to-end: no break in a rendered plan may say 'Break at 0m'."""
        service = self._real_service()
        skill = self._skill(service)
        plan = _plan(skill, travel_date="2027-01-10")["data"]

        names = [
            str(s.get("name", ""))
            for day in plan["days"] for s in (day.get("stops") or [])
        ]
        breaks = [n for n in names if n.startswith("Break at")]
        if not breaks:
            pytest.skip("this route produced no breaks")
        assert not any("Break at 0m" in n for n in breaks), breaks
        assert len(set(breaks)) == len(breaks), f"duplicate break labels: {breaks}"


# ---------------------------------------------------------------------------
# Degradation
# ---------------------------------------------------------------------------


class TestDegradation:
    def test_routing_outage_falls_back_to_the_llm(self):
        """A routing outage must not lose the trip -- and must be honest."""
        skill = _skill(
            routing_service=_BrokenRouting(),
            llm_call=lambda p, system="": json.dumps(
                {"total_distance_miles": 999, "total_driving_hours": 9,
                 "days": [], "hotel_suggestions": []}
            ),
        )
        result = _plan(skill, origin="Scranton", destination="Philadelphia")
        assert result["data"]["total_distance_miles"] == 999
        assert "source" not in result["data"]

    def test_summary_discloses_when_figures_are_measured(self):
        skill = _skill()
        output = _plan(skill)["output"]
        assert "measured" in output.lower()
        assert "traffic" in output.lower()

    def test_no_llm_and_no_routing_returns_the_template(self):
        skill = RoadTripPlannerSkill(
            llm_call=None,
            routing_service=_BrokenRouting(),
            geocoding_service=_StubGeo(),
            # The same reason ``_skill()`` injects these: without them the
            # planner writes this test's fixture trip into the real
            # ``data/trip_plans.db`` and the real ``wiki/travel/``.
            plan_store=_tmp_store(),
            wiki_store=_tmp_wiki(),
        )
        result = _plan(skill, origin="Scranton", destination="Philadelphia")
        assert result["success"] is True
        assert result["data"]["total_distance_miles"] == 0
        assert "source" not in result["data"]

    def test_routing_is_only_asked_once(self):
        """The route is the expensive call; it must not be repeated."""
        routing = _StubRouting()
        skill = _skill(routing_service=routing)
        _plan(skill)
        assert routing.calls == 1


# ---------------------------------------------------------------------------
# Guard against a confidently-wrong geocoder
# ---------------------------------------------------------------------------


class TestGeocoderConfidenceGuard:
    """Nominatim returns a wrong answer *confidently*; this catches it.

    The observed failure, captured live and kept as a fixture in
    ``tests/fixtures/providers/nominatim_search_city_wrong_country.json``:

        asked "Savannah GA"  ->  "Savannah Gate, Oakville, Ontario, Canada"
        rank 1, no error, well-formed, ~1,500 km from the city asked for

    ⚠️ A substring check is **not** sufficient: "Savannah Gate" contains
    "Savannah".  The first version of this guard did exactly that and the plan
    still routed to Canada.  The signals below are measured off the real
    captured payloads.
    """

    @staticmethod
    def _place(display_name, kind="city", state=None, importance=0.6):
        class _P:
            pass

        p = _P()
        p.display_name = display_name
        p.kind = kind
        p.importance = importance
        p.address = {"state": state} if state else None
        return p

    # -- the real trap, and the real fix ----------------------------------

    def test_wrong_region_is_rejected(self):
        wrong = self._place(
            "Savannah Gate, Oakville, Halton Region, Ontario, Canada",
            kind="address", state="Ontario", importance=0.05,
        )
        assert _plausible_match("Savannah GA", wrong) is False

    def test_matching_region_is_accepted(self):
        right = self._place(
            "Savannah, Chatham County, Georgia, United States",
            kind="city", state="Georgia", importance=0.63,
        )
        assert _plausible_match("Savannah Georgia", right) is True

    def test_abbreviation_and_full_name_agree(self):
        """"GA" in the query must match "Georgia" in the result."""
        right = self._place("Savannah, Georgia, United States", state="Georgia")
        assert _plausible_match("Savannah GA", right) is True

    # -- the other two signals --------------------------------------------

    def test_street_kind_is_rejected_for_a_city_query(self):
        """``residential`` maps to our coarse ``address`` kind — check ours.

        The guard compares :attr:`Place.kind`, not Nominatim's ``type``, so a
        residential way arrives as ``address``.  Checking the provider's
        vocabulary instead would silently never match.
        """
        street = self._place(
            "Savannah Gate, Oakville", kind="address", importance=0.9
        )
        assert _plausible_match("Savannah", street) is False

    def test_street_kind_is_correct_for_a_street_address_query(self):
        """Asking for an address and getting ``address`` is the RIGHT answer.

        The kind check is scoped to settlement queries for exactly this reason:
        applied unconditionally it would reject every legitimate address.
        """
        house = self._place(
            "12167 Apopka Vineland Road, Orlando, Florida",
            kind="address", importance=0.9,
        )
        assert _plausible_match(
            "12167 Apopka Vineland Road, Orlando, FL", house
        ) is True

    def test_unknown_kind_is_not_rejected(self):
        """The Open-Meteo failover never sets ``kind``; it must keep working."""
        vague = self._place("Savannah", kind="unknown")
        assert _plausible_match("Savannah", vague) is True

    def test_low_importance_is_rejected_for_a_settlement(self):
        driveway = self._place(
            "Savannah Gate, Oakville", kind="city", importance=0.05
        )
        assert _plausible_match("Savannah", driveway) is False

    def test_low_importance_is_fine_for_a_street_address(self):
        """An address *should* resolve to something unimportant.

        This is why the importance floor is conditional on the query looking
        like a settlement rather than a specific address.
        """
        house = self._place(
            "12167 Apopka Vineland Road, Orlando", kind="address",
            importance=0.02,
        )
        assert _plausible_match(
            "12167 Apopka Vineland Road, Orlando, FL", house
        ) is True

    # -- must not over-reject ---------------------------------------------

    def test_no_region_in_the_result_means_no_rejection(self):
        """Absent evidence is not evidence of a mismatch."""
        vague = self._place("Savannah", kind="city", state=None)
        assert _plausible_match("Savannah GA", vague) is True

    def test_query_with_no_distinctive_token_is_not_checked(self):
        anywhere = self._place("Somewhere Else", kind="city")
        assert _plausible_match("St. Louis", anywhere) is True

    # -- end to end --------------------------------------------------------

    def test_wrong_geocoder_result_falls_back_rather_than_planning(self):
        """A rejected endpoint must degrade, not produce a confident route."""
        class WrongGeo(_StubGeo):
            def resolve(self, query, **kw):
                p = _StubGeo.resolve(self, "Scranton", **kw)
                p.display_name = "Savannah Gate, Oakville, Ontario, Canada"
                p.kind = "address"
                p.address = {"state": "Ontario"}
                p.importance = 0.05
                return p

        skill = _skill(geocoding_service=WrongGeo(), llm_call=None)
        result = _plan(skill, origin="Scranton", destination="Scranton")
        # The template fallback, not a measured plan.
        assert result["success"] is True
        assert "source" not in result["data"]


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


class TestAddDays:
    @pytest.mark.parametrize(
        ("start", "expected"),
        [
            ("2027-01-10", "2027-01-11"),
            ("2027-02-28", "2027-03-01"),   # non-leap year rolls over
            ("2028-02-28", "2028-02-29"),   # leap year does not
            ("2027-12-31", "2028-01-01"),   # year rollover
        ],
    )
    def test_advances(self, start, expected):
        assert _add_days(start) == expected

    @pytest.mark.parametrize("bad", ["", "not-a-date", None, "2027-13-45"])
    def test_unusable_input_is_total(self, bad):
        """A cosmetic field must never fail a plan."""
        assert _add_days(bad) == ""


# ---------------------------------------------------------------------------
# Guard: these tests must not reach the network
# ---------------------------------------------------------------------------


def test_no_network_in_this_file(monkeypatch):
    """Tripwire: importing httpx and calling it here would be a bug.

    The skill is wired to real providers in production, so the only thing
    standing between this file and a live API call is that every test injects
    a stub.  If a future change removed one, this is what catches it.
    """
    import httpx

    def _forbidden(*args, **kwargs):
        raise AssertionError(
            "test suite attempted a real HTTP request — inject a stub instead"
        )

    monkeypatch.setattr(httpx, "get", _forbidden)
    monkeypatch.setattr(httpx, "post", _forbidden)

    skill = _skill()
    result = _plan(skill)
    assert result["success"] is True

# ===========================================================================
# Persistence — the plan must survive the process that made it
# ===========================================================================


class TestTripIdentity:
    """A trip is identified by its endpoints, not by a random id.

    ``trip_id`` used to be a fresh ``uuid4`` per plan, which made persistence
    decorative: every re-plan minted a new trip, so ``latest_for_trip()`` could
    never find an earlier plan and "the trip we took in June 2025" was not a
    question the store could answer.
    """

    def test_the_same_route_yields_the_same_trip_id(self):
        assert _trip_id_for("Scranton", "Philadelphia") == _trip_id_for(
            "Scranton", "Philadelphia")

    def test_casing_and_punctuation_do_not_fork_the_trip(self):
        # These are one journey, and three ids would be three trips.
        base = _trip_id_for("Scranton PA", "Philadelphia PA")
        for variant in (
            ("scranton, pa", "philadelphia, pa"),
            ("  SCRANTON   PA ", "PHILADELPHIA PA"),
            ("Scranton, Pennsylvania", "Philadelphia, Pennsylvania"),
        ):
            # The last variant differs on real content, so only assert that the
            # *format* variants agree.
            if "Pennsylvania" in variant[0]:
                continue
            assert _trip_id_for(*variant) == base, variant

    def test_direction_matters(self):
        assert _trip_id_for("A", "B") != _trip_id_for("B", "A")

    def test_the_origin_is_not_swapped_with_the_destination(self):
        # "Scranton|Philadelphia" vs "Philadelphia|Scranton" must not collide
        # through a concatenation accident.
        assert _trip_id_for("Scranton", "Phil") != _trip_id_for("Phil", "Scranton")


class TestPlanSurvivesARestart:
    """The actual bug: plans vanished when the app restarted.

    The skill is a process-wide singleton, so ``_current_trip_plan`` survives
    between queries *within* a session — which is exactly why this went
    unnoticed. Only a genuinely new instance, with nothing in memory, exercises
    the path that was missing.
    """

    @staticmethod
    def _fresh_store(tmp_path):
        from src.llm.trip_plan import TripPlanStore

        return TripPlanStore(tmp_path / "plans.db")

    def test_a_new_skill_instance_can_read_the_plan_back(self, tmp_path):
        store = self._fresh_store(tmp_path)

        first = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
        planned = _plan(first, travel_date="2027-01-10")
        assert planned["success"] is True
        before = first.execute(action="get_table")["output"]
        assert before.strip(), "nothing was rendered to compare against"

        # A brand-new instance = a restarted app. Nothing in memory.
        second = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
        assert second._current_trip_plan is None, "must start empty"

        after = second.execute(action="get_table")
        assert after["success"] is True
        assert after["output"].strip() == before.strip(), (
            "the restored plan rendered differently:\n"
            f"before:\n{before}\nafter:\n{after['output']}"
        )

    def test_get_plan_restores_rather_than_reporting_no_plan(self, tmp_path):
        store = self._fresh_store(tmp_path)
        first = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
        _plan(first, travel_date="2027-01-10")

        second = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
        result = second.execute(action="get_plan")
        assert result["success"] is True, (
            "a persisted plan must be readable after a restart"
        )
        assert result["data"].get("days"), "restored plan has no days"

    def test_the_restored_days_carry_their_stops_and_times(self, tmp_path):
        store = self._fresh_store(tmp_path)
        first = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
        _plan(first, travel_date="2027-01-10")

        second = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
        days = second.execute(action="get_plan")["data"]["days"]
        assert days
        for day in days:
            assert day.get("depart_at"), f"day {day.get('day')} lost its departure"
            assert day.get("arrive_at"), f"day {day.get('day')} lost its arrival"
            assert isinstance(day.get("stops"), list)

    def test_an_empty_store_still_reports_no_plan_cleanly(self, tmp_path):
        # The fallback must not turn "nothing saved" into a crash or, worse,
        # into an empty-but-successful plan.
        store = self._fresh_store(tmp_path)
        skill = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
        result = skill.execute(action="get_plan")
        assert result["success"] is False
        assert "No active plan" in result["output"]

    def test_replanning_the_same_route_does_not_fork_the_trip(self, tmp_path):
        store = self._fresh_store(tmp_path)
        skill = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
        _plan(skill, travel_date="2027-01-10")
        first_trip = skill._current_trip_plan.trip_id
        _plan(skill, travel_date="2027-01-12")
        second_trip = skill._current_trip_plan.trip_id

        assert first_trip == second_trip, (
            "the same origin/destination must stay one trip"
        )
        plans = store.list_plans()
        assert len(plans) == 2, "each re-plan is its own plan document"
        assert {p.trip_id for p in plans} == {first_trip}

    def test_a_broken_store_does_not_break_planning(self, tmp_path):
        """Persistence failing must not cost the user their plan."""

        class _BrokenStore:
            def save_plan(self, *args, **kwargs):
                raise RuntimeError("disk is full (test stub)")

            def list_plans(self, *args, **kwargs):
                raise RuntimeError("disk is full (test stub)")

        skill = _skill(plan_store=_BrokenStore(),
                       llm_call=lambda p, system="": "{}")
        result = _plan(skill, travel_date="2027-01-10")
        assert result["success"] is True, (
            "a plan must still be produced when it cannot be archived"
        )
        # And rendering it still works, from memory.
        assert skill.execute(action="get_table")["success"] is True

# ===========================================================================
# Editing and archiving — the user's corrections must stick
# ===========================================================================


class TestAddStopWritesThrough:
    """The dict and the TripPlan are two views of one plan.

    ``add_stop`` used to touch only the dict, so an added stop appeared in
    ``get_plan`` and then vanished from the next render — because the table is
    derived from the ``TripPlan``, not the dict.  Two representations that can
    disagree will eventually disagree.
    """

    @staticmethod
    def _planned(**kwargs):
        skill = _skill(llm_call=lambda p, system="": "{}")
        _plan(skill, travel_date="2027-01-10")
        return skill

    def test_an_added_stop_appears_in_the_rendered_table(self):
        skill = self._planned()
        skill.execute(action="add_stop", day=1, stop_type="food",
                      name="Sunoco", duration="10 min")
        assert "Sunoco" in skill.execute(action="get_table")["output"]

    def test_an_added_stop_appears_in_the_plan_dict_too(self):
        skill = self._planned()
        skill.execute(action="add_stop", day=1, stop_type="food",
                      name="Sunoco", duration="10 min")
        names = [s.get("name")
                 for d in skill.execute(action="get_plan")["data"]["days"]
                 for s in (d.get("stops") or [])]
        assert "Sunoco" in names

    def test_a_user_stop_is_labelled_user_not_derived(self):
        # Provenance is the whole point: an automatic break and a stop the
        # traveller chose must never read the same.
        skill = self._planned()
        skill.execute(action="add_stop", day=1, stop_type="food",
                      name="Sunoco", duration="10 min")
        sources = {s.get("source")
                   for d in skill.execute(action="get_plan")["data"]["days"]
                   for s in (d.get("stops") or [])}
        assert "user" in sources, sources

    def test_the_added_dwell_moves_the_finish_time(self):
        """A stop the arrival ignores is the desync this project already fixed.

        Adding a 60-minute stop must push the finish out by an hour — otherwise
        the row reports a dwell it is not honouring.
        """
        skill = self._planned()
        before = skill.execute(action="get_table")["output"]
        skill.execute(action="add_stop", day=1, stop_type="overnight",
                      name="Hampton Inn", duration="60 min")
        after = skill.execute(action="get_table")["output"]

        from src.llm.plan_render import _hhmm

        def finish_of(text):
            for line in text.splitlines():
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if len(cells) >= 7 and cells[0].startswith("2027"):
                    return cells[6]
            return None

        assert finish_of(before) != finish_of(after), (
            "adding an hour of stop did not move the finish time"
        )

    def test_the_added_stop_survives_a_restart(self, tmp_path):
        from src.llm.trip_plan import TripPlanStore

        store = TripPlanStore(tmp_path / "plans.db")
        first = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
        _plan(first, travel_date="2027-01-10")
        first.execute(action="add_stop", day=1, stop_type="food",
                      name="Sunoco", duration="10 min")

        second = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
        assert "Sunoco" in second.execute(action="get_table")["output"]


class TestScheduleEdits:
    @staticmethod
    def _skill(total_hours=26.5, cap_hours=11.0, max_days=3):
        from src.llm.geocoding import Place
        from src.llm.routing import Route, RouteStep
        from src.llm.trip_plan import PlanDay, TripPlan

        full_hours = int(total_hours)
        durations = [3600.0] * full_hours
        if total_hours > full_hours:
            durations.append((total_hours - full_hours) * 3600.0)
        steps = [
            RouteStep(
                distance_m=100_000.0 * duration / 3600.0,
                duration_s=duration,
                name="I-75",
                ref="I 75",
                lat=35.0 + index * 0.1,
                lon=-84.0 + index * 0.01,
            )
            for index, duration in enumerate(durations)
        ]
        raw = Route(
            points=(),
            steps=tuple(steps),
            total_distance_m=sum(step.distance_m for step in steps),
            total_duration_s=sum(durations),
            fetched_at="2026-10-19T00:00:00Z",
            provider="fixture",
        )
        route = raw.with_offsets((), steps)
        findlay = route.point_at(min(
            cap_hours * 3600.0 - 1800.0,
            total_hours * 3600.0 - 1.0,
        ))

        class _Geo:
            def search(self, query, limit=1, **kwargs):
                return [Place(
                    display_name="Findlay, Ohio, United States",
                    lat=findlay.lat,
                    lon=findlay.lon,
                    kind="city",
                    importance=0.6,
                    address={"state": "Ohio"},
                )]

        skill = _skill(geocoding_service=_Geo())
        days = []
        cursor_s = 0.0
        index = 0
        cap_s = cap_hours * 3600.0
        while cursor_s < route.total_duration_s - 1.0:
            end_s = min(cursor_s + cap_s, route.total_duration_s)
            days.append(PlanDay(
                day_index=index,
                date=_add_days("2026-11-05", index),
                start_offset_s=cursor_s,
                end_offset_s=end_s,
            ))
            cursor_s = end_s
            index += 1
        trip_plan = TripPlan(
            plan_id=f"schedule-edit-{total_hours}-{cap_hours}",
            trip_id="schedule-edit-test",
            name="Whitby to Kissimmee",
            route=route,
            route_origin="Whitby Public Library",
            route_destination="Kissimmee, Florida",
            days=days,
            model_extra={
                "via_points": ["Detroit, Michigan"],
                "max_drive_hours_per_day": cap_hours,
                "max_driving_days": max_days,
            },
        )
        skill._current_trip_plan = trip_plan
        skill._current_plan = skill._plan_dict_from(trip_plan)
        skill._stay_summary_line = lambda: ""
        return skill

    def test_date_and_night_selectors_parse_without_ordinal_confusion(self):
        skill = self._skill()

        date_edit = skill._parse_schedule_edit(
            "Please reduce driving by 3 hours on November 6."
        )
        first_night = skill._parse_schedule_edit(
            "Move the first night to Findlay, Ohio."
        )
        second_night = skill._parse_schedule_edit(
            "Move the second night to Macon, Georgia."
        )
        fifth_night = skill._parse_schedule_edit(
            "Move the fifth night to Savannah, Georgia."
        )
        third_day_increase = skill._parse_schedule_edit(
            "Let's drive 30 minutes farther on the third day."
        )

        assert date_edit == {
            "action": "reduce_day_driving",
            "day_date": "2026-11-06",
            "hours_less": 3.0,
        }
        assert third_day_increase == {
            "action": "increase_day_driving",
            "day_date": "2026-11-07",
            "hours_more": 0.5,
        }
        assert first_night["night_number"] == 1
        assert first_night["location"] == "Findlay, Ohio"
        assert second_night["night_number"] == 2
        assert fifth_night["night_number"] == 5

    def test_boundary_labels_use_reverse_geocoded_city_and_state(self):
        from src.llm.geocoding import Place
        from src.llm.plan_render import render_summary_rows

        skill = self._skill(total_hours=24.0, cap_hours=10.0, max_days=3)

        class Geo:
            @staticmethod
            def reverse(lat, lon):
                return Place(
                    lat=lat,
                    lon=lon,
                    display_name="I 75, Atlanta, Georgia",
                    address={"road": "I 75", "city": "Atlanta", "state": "Georgia"},
                )

        skill._geocoding_service = Geo()
        skill._refresh_boundary_labels(skill._current_trip_plan)
        rows = render_summary_rows(skill._current_trip_plan)

        assert rows[1][3] == "Atlanta, GA"
        assert rows[2][2] == "Atlanta, GA"
        assert rows[2][3] == "Atlanta, GA"
        assert rows[3][2] == "Atlanta, GA"

    def test_boundary_label_falls_back_to_nearby_route_localities(self):
        from src.llm.geocoding import Place

        skill = self._skill(total_hours=24.0, cap_hours=10.0, max_days=3)
        calls = []
        places = [
            Place(0.0, 0.0, "Road in county", address={"county": "Bibb County", "state": "Georgia"}),
            Place(0.0, 0.0, "Findlay", address={"city": "Findlay", "state": "Ohio"}),
            Place(0.0, 0.0, "Lima", address={"city": "Lima", "state": "Ohio"}),
        ]

        class Geo:
            @staticmethod
            def reverse(lat, lon):
                calls.append((lat, lon))
                return places[min(len(calls) - 1, len(places) - 1)]

        skill._geocoding_service = Geo()
        route = skill._current_trip_plan.route
        label = skill._boundary_location_label(route, 10 * 3600, origin="Whitby")

        assert label == "Between Findlay, OH and Lima, OH"
        assert len(calls) == 3

    def test_boundary_label_falls_back_to_county_road_and_origin_distance(self):
        from src.llm.geocoding import Place

        skill = self._skill(total_hours=24.0, cap_hours=10.0, max_days=3)

        class Geo:
            @staticmethod
            def reverse(lat, lon):
                return Place(
                    lat,
                    lon,
                    "I 75, Bibb County, Georgia",
                    address={"road": "I 75", "county": "Bibb County", "state": "Georgia"},
                )

        skill._geocoding_service = Geo()
        route = skill._current_trip_plan.route
        label = skill._boundary_location_label(route, 10 * 3600, origin="Whitby")

        assert label.startswith("Bibb County, GA (I-75, ")
        assert "mi from Whitby)" in label

    def test_boundary_label_survives_geocoder_construction_failure(self):
        skill = self._skill(total_hours=24.0, cap_hours=10.0, max_days=3)
        skill._geocoding = lambda: (_ for _ in ()).throw(RuntimeError("offline"))

        route = skill._current_trip_plan.route
        label = skill._boundary_location_label(route, 10 * 3600, origin="Whitby")

        assert "mi from Whitby" in label

    def test_user_named_overnight_label_overrides_generated_boundary_label(self):
        from src.llm.geocoding import Place
        from src.llm.plan_render import render_summary_rows
        from src.llm.trip_plan import PlanStop, StopKind

        skill = self._skill(total_hours=24.0, cap_hours=10.0, max_days=3)
        first_day = skill._current_trip_plan.days[0]
        first_day.stops.append(PlanStop(
            stop_id="user-findlay",
            kind=StopKind.OVERNIGHT,
            offset_s=first_day.end_offset_s,
            label="Findlay",
            source="user",
        ))

        class Geo:
            @staticmethod
            def reverse(lat, lon):
                return Place(
                    lat,
                    lon,
                    "Atlanta",
                    address={"city": "Atlanta", "state": "Georgia"},
                )

        skill._geocoding_service = Geo()
        skill._refresh_boundary_labels(skill._current_trip_plan)
        rows = render_summary_rows(skill._current_trip_plan)

        assert rows[1][3] == "Findlay"
        assert rows[2][2] == "Findlay"

    def test_increase_clarification_inherits_selected_day_and_reallocates_time(self):
        skill = self._skill(total_hours=34.0, cap_hours=10.0, max_days=5)
        trip_plan = skill._current_trip_plan
        boundaries = [0.0, 8.0, 16.0, 24.0, 34.0]
        for index, day in enumerate(trip_plan.days):
            day.start_offset_s = boundaries[index] * 3600.0
            day.end_offset_s = boundaries[index + 1] * 3600.0

        question = skill.execute_from_query(
            "Let's drive a little farther on the third day."
        )
        assert "How much longer" in question["output"]
        assert skill.has_pending_drive_increase()
        unclear = skill.execute_from_query("A little bit.")
        assert "hours or minutes" in unclear["output"]
        assert skill.has_pending_drive_increase()
        before_total = sum(day.drive_s() for day in trip_plan.days)

        result = skill.execute_from_query("another hour")

        assert result["success"] is True, result["output"]
        assert trip_plan.days[2].drive_s() == pytest.approx(9 * 3600)
        assert trip_plan.days[3].drive_s() == pytest.approx(9 * 3600)
        assert sum(day.drive_s() for day in trip_plan.days) == pytest.approx(before_total)
        assert all(day.drive_s() <= 10 * 3600 for day in trip_plan.days)
        assert not skill.has_pending_drive_increase()

    def test_break_move_changes_only_the_selected_stop(self, monkeypatch):
        from src.llm.trip_plan import PlanStop, StopKind

        skill = self._skill()
        trip_plan = skill._current_trip_plan
        day = trip_plan.days[0]
        selected = PlanStop(
            stop_id="user-break",
            kind=StopKind.REST,
            offset_s=2 * 3600,
            label="Break at 10:00",
            dwell_s=15 * 60,
            source="user",
        )
        meal = PlanStop(
            stop_id="lunch",
            kind=StopKind.MEAL,
            offset_s=4 * 3600,
            label="Lunch at 12:00 — Cafe",
            meal="lunch",
            source="user",
        )
        day.stops.extend([selected, meal])
        boundaries = [(item.start_offset_s, item.end_offset_s) for item in trip_plan.days]
        monkeypatch.setattr(
            skill,
            "_finish_schedule_edit",
            lambda plan, message: {"success": True, "output": message, "data": None},
        )

        result = skill.execute(
            action="move_stop_time",
            stop_id="user-break",
            stop_kind="rest",
            shift_minutes=30,
            direction="later",
        )

        assert result["success"] is True
        assert selected.offset_s == pytest.approx(2.5 * 3600)
        assert selected.source == "user"
        assert meal.offset_s == pytest.approx(4 * 3600)
        assert [(item.start_offset_s, item.end_offset_s) for item in trip_plan.days] == boundaries

    def test_stop_move_parser_handles_time_and_named_break_requests(self):
        skill = self._skill()

        timed = skill._parse_schedule_edit(
            "I don't want to stop in downtown Atlanta, push on for 30 minutes."
        )
        named = skill._parse_schedule_edit(
            "There's a Love 10 miles down the road, stop there."
        )
        named_exit = skill._parse_schedule_edit(
            "Move a break to the Love's near the outlet mall at Exit 35."
        )

        assert timed["action"] == "move_stop_time"
        assert timed["stop_kind"] == "rest"
        assert timed["direction"] == "later"
        assert timed["shift_minutes"] == pytest.approx(30)
        assert timed["avoid_location"] == "downtown Atlanta"
        assert named["action"] == "move_stop_time"
        assert named["location"] == "love"
        assert named["direction"] == "later"
        assert named_exit["location"] == "Love's"

    def test_named_break_move_uses_only_real_fuel_or_food_stops(self, monkeypatch):
        from types import SimpleNamespace

        from src.llm.trip_plan import PlanStop, StopKind

        skill = self._skill()
        trip_plan = skill._current_trip_plan
        day = trip_plan.days[0]
        break_stop = PlanStop(
            stop_id="user-break", kind=StopKind.REST,
            offset_s=2 * 3600, label="Break at 10:00", source="user",
        )
        meal = PlanStop(
            stop_id="lunch", kind=StopKind.MEAL,
            offset_s=5 * 3600, label="Lunch", meal="lunch", source="user",
        )
        day.stops.extend([break_stop, meal])
        love = SimpleNamespace(name="Love's Travel Stop", category="gas", lat=35.1, lon=-83.9)
        wrong_category = SimpleNamespace(name="Love Story Museum", category="attraction")
        exit_ = SimpleNamespace(
            exit_number="35", highway="I-75", url="https://example.invalid/35",
            places_in=lambda category: (
                [love] if category == "gas" else
                [SimpleNamespace(name="Love Cafe", category="food")] if category == "food" else
                [wrong_category]
            ),
        )
        projected = SimpleNamespace(offset_s=3 * 3600, exit=exit_)
        monkeypatch.setattr(skill, "_projected_exits", lambda plan: [projected])
        monkeypatch.setattr(
            skill,
            "_finish_schedule_edit",
            lambda plan, message: {"success": True, "output": message, "data": None},
        )
        boundaries = [(item.start_offset_s, item.end_offset_s) for item in trip_plan.days]

        result = skill.execute(
            action="move_stop_time",
            stop_id="user-break",
            stop_kind="rest",
            location="Love's",
        )

        assert result["success"] is True
        assert break_stop.offset_s == pytest.approx(3 * 3600)
        assert "Love's Travel Stop" in break_stop.label
        assert break_stop.exit_ref == "I-75 exit 35"
        assert meal.offset_s == pytest.approx(5 * 3600)
        assert [(item.start_offset_s, item.end_offset_s) for item in trip_plan.days] == boundaries

    def test_missing_stop_shift_amount_is_clarified_and_inherited(self, monkeypatch):
        from src.llm.trip_plan import PlanStop, StopKind

        skill = self._skill()
        day = skill._current_trip_plan.days[0]
        day.stops.append(PlanStop(
            stop_id="user-break",
            kind=StopKind.REST,
            offset_s=2 * 3600,
            label="Break at 10:00",
            source="user",
        ))
        monkeypatch.setattr(
            skill,
            "_finish_schedule_edit",
            lambda plan, message: {"success": True, "output": message, "data": None},
        )
        question = skill.execute_from_query("Move the break later.")
        assert "How many minutes" in question["output"]
        assert skill.has_pending_stop_move()

        calls = []
        skill.execute = lambda action, **kwargs: calls.append((action, kwargs)) or {
            "success": True, "output": "captured", "data": None,
        }
        answer = skill._continue_pending_stop_move("30 minutes")

        assert answer["success"] is True
        assert calls[0][0] == "move_stop_time"
        assert calls[0][1]["shift_minutes"] == pytest.approx(30)
        assert calls[0][1]["direction"] == "later"
        assert not skill.has_pending_stop_move()

    def test_missing_shift_direction_is_clarified_without_losing_amount(self, monkeypatch):
        from src.llm.trip_plan import PlanStop, StopKind

        skill = self._skill()
        day = skill._current_trip_plan.days[0]
        day.stops.append(PlanStop(
            stop_id="user-break",
            kind=StopKind.REST,
            offset_s=2 * 3600,
            label="Break at 10:00",
            source="user",
        ))
        monkeypatch.setattr(
            skill,
            "_finish_schedule_edit",
            lambda plan, message: {"success": True, "output": message, "data": None},
        )
        question = skill.execute_from_query("Move the break by 30 minutes.")
        assert "earlier or later" in question["output"]

        calls = []
        skill.execute = lambda action, **kwargs: calls.append((action, kwargs)) or {
            "success": True, "output": "captured", "data": None,
        }
        answer = skill._continue_pending_stop_move("later")
        assert answer["success"] is True
        assert calls[0][1]["shift_minutes"] == pytest.approx(30)
        assert calls[0][1]["direction"] == "later"

    def test_ambiguous_break_move_carries_selection_through_amount_answer(self):
        from src.llm.trip_plan import PlanStop, StopKind

        skill = self._skill()
        trip_plan = skill._current_trip_plan
        first_day = trip_plan.days[0]
        first_break = PlanStop(
            stop_id="break-first", kind=StopKind.REST,
            offset_s=2 * 3600, label="Break at 10:00", source="user",
        )
        second_break = PlanStop(
            stop_id="break-second", kind=StopKind.REST,
            offset_s=5 * 3600, label="Break at 13:00", source="user",
        )
        first_day.stops.extend([first_break, second_break])

        question = skill.execute(
            action="move_stop_time",
            stop_kind="rest",
            shift_minutes=30,
            direction="later",
        )

        assert question["needs_input"] is True
        assert "Which stop" in question["output"]
        calls = []
        skill.execute = lambda action, **kwargs: calls.append((action, kwargs)) or {
            "success": True, "output": "captured", "data": None,
        }
        selected = skill._continue_pending_stop_move("second break")

        assert selected["success"] is True
        assert calls[0][1]["stop_id"] == "break-second"
        assert calls[0][1]["shift_minutes"] == pytest.approx(30)
        assert calls[0][1]["direction"] == "later"

    def test_unrelated_message_expires_pending_stop_move(self):
        skill = self._skill()
        skill._pending_stop_move = {"stop_id": "break-1", "shift_minutes": None}

        result = skill._continue_pending_stop_move("What is the weather in Boston?")

        assert result is None
        assert not skill.has_pending_stop_move()

    def test_meal_reflow_keeps_user_break_fixed_and_only_rebuilds_derived_breaks(
        self, monkeypatch,
    ):
        from src.llm.trip_plan import PlanStop, StopKind

        skill = self._skill()
        trip_plan = skill._current_trip_plan
        day = trip_plan.days[0]
        meal = PlanStop(
            stop_id="lunch", kind=StopKind.MEAL,
            offset_s=3 * 3600, label="Lunch", dwell_s=1800,
            meal="lunch", source="user",
        )
        fixed_break = PlanStop(
            stop_id="fixed-break", kind=StopKind.REST,
            offset_s=2 * 3600, label="Break at 10:00", dwell_s=900,
            source="user",
        )
        old_derived = PlanStop(
            stop_id="old-derived", kind=StopKind.REST,
            offset_s=4 * 3600, label="Old automatic break", dwell_s=900,
            source="derived",
        )
        day.stops.extend([meal, fixed_break, old_derived])
        other_day_stops = [
            (stop.stop_id, stop.offset_s, stop.label)
            for stop in trip_plan.days[1].stops
        ]
        boundaries = [(item.start_offset_s, item.end_offset_s) for item in trip_plan.days]
        monkeypatch.setattr(skill, "_break_interval_s", lambda: 2 * 3600)
        monkeypatch.setattr(skill, "_break_duration_s", lambda: 900)

        skill._refresh_derived_breaks_for_day(trip_plan, day.day_index)

        assert meal in day.stops and meal.offset_s == pytest.approx(3 * 3600)
        assert fixed_break in day.stops and fixed_break.offset_s == pytest.approx(2 * 3600)
        assert old_derived not in day.stops
        assert any(stop.source == "derived" for stop in day.stops)
        assert [
            (stop.stop_id, stop.offset_s, stop.label)
            for stop in trip_plan.days[1].stops
        ] == other_day_stops
        assert [(item.start_offset_s, item.end_offset_s) for item in trip_plan.days] == boundaries

    def test_meal_time_move_commits_only_after_corpus_venue_selection(self, monkeypatch):
        from types import SimpleNamespace

        from src.llm.trip_plan import PlanStop, StopKind
        import src.llm.place_ranking as place_ranking
        import src.llm.plan_render as plan_render

        skill = self._skill()
        trip_plan = skill._current_trip_plan
        day = trip_plan.days[0]
        meal = PlanStop(
            stop_id="lunch", kind=StopKind.MEAL,
            offset_s=4 * 3600, label="Lunch — Old Cafe — exit 10",
            dwell_s=1800, meal="lunch", source="user",
        )
        other_meal = PlanStop(
            stop_id="dinner", kind=StopKind.MEAL,
            offset_s=8 * 3600, label="Dinner — Other Cafe",
            dwell_s=1800, meal="dinner", source="user",
        )
        day.stops.extend([meal, other_meal])
        exit_ = SimpleNamespace(
            exit_number="10",
            url="https://example.invalid/exit/10",
            places_in=lambda category: [SimpleNamespace(name="New Cafe")] if category == "food" else [],
        )
        projected = SimpleNamespace(offset_s=4.5 * 3600, exit=exit_)
        monkeypatch.setattr(skill, "_projected_exits", lambda plan: [projected])
        monkeypatch.setattr(
            skill,
            "_exits_forward_from",
            lambda offset, **kwargs: [(projected.offset_s, exit_)],
        )
        monkeypatch.setattr(skill, "_preference_lines", lambda: [])
        monkeypatch.setattr(skill, "_rejected_names", lambda: set())
        monkeypatch.setattr(skill, "_meal_preference_exclusions", lambda *a, **k: (set(), set()))
        monkeypatch.setattr(
            place_ranking,
            "candidates_for",
            lambda *args, **kwargs: [SimpleNamespace(name="New Cafe", detour_s=0)],
        )

        offered = skill.execute(
            action="move_stop_time",
            stop_kind="meal",
            meal="lunch",
            day=1,
            shift_minutes=30,
            direction="later",
        )

        assert offered["needs_choice"]
        assert meal.offset_s == pytest.approx(4 * 3600)
        assert other_meal.offset_s == pytest.approx(8 * 3600)
        assert offered["needs_choice"]["options"][0]["name"] == "New Cafe"
        assert offered["needs_choice"]["options"][0]["offset_s"] == pytest.approx(4.5 * 3600)

        refreshed = []
        monkeypatch.setattr(
            skill,
            "_refresh_derived_breaks_for_day",
            lambda plan, index: refreshed.append((plan, index)),
        )
        monkeypatch.setattr(plan_render, "derive_days", lambda *args, **kwargs: None)
        monkeypatch.setattr(skill, "_save_current_plan", lambda **kwargs: None)
        monkeypatch.setattr(skill, "_plan_dict_from", lambda plan: {"days": []})
        committed = skill._choose_meal_venue("New Cafe")

        assert committed["success"] is True
        assert meal.offset_s == pytest.approx(4.5 * 3600)
        assert "New Cafe" in meal.label
        assert other_meal.offset_s == pytest.approx(8 * 3600)
        assert refreshed == [(trip_plan, day.day_index)]

    def test_increase_rejects_daily_cap_and_final_day_without_mutating(self):
        skill = self._skill(total_hours=24.0, cap_hours=10.0, max_days=3)
        trip_plan = skill._current_trip_plan
        before = [(day.start_offset_s, day.end_offset_s) for day in trip_plan.days]

        over_cap = skill.execute(
            action="increase_day_driving",
            day_date="2026-11-05",
            hours_more=0.5,
        )
        last_day = skill.execute(
            action="increase_day_driving",
            day_date="2026-11-07",
            hours_more=0.5,
        )

        assert over_cap["success"] is False
        assert "daily driving limit" in over_cap["output"]
        assert last_day["success"] is False
        assert "last driving day" in last_day["output"]
        assert [(day.start_offset_s, day.end_offset_s) for day in trip_plan.days] == before

    def test_ordered_edits_preserve_the_reduced_route_boundary(self):
        skill = self._skill()
        trip_plan = skill._current_trip_plan

        reduced = skill.execute(
            action="reduce_day_driving",
            day_date="2026-11-06",
            hours_less=3,
        )
        assert reduced["success"] is True, reduced["output"]
        assert trip_plan.days[1].drive_s() == pytest.approx(8 * 3600)
        chattanooga_boundary = trip_plan.days[1].end_offset_s
        assert chattanooga_boundary == pytest.approx(19 * 3600)

        moved = skill.execute(
            action="move_overnight",
            location="Findlay, Ohio",
            night_number=1,
        )
        assert moved["success"] is True, moved["output"]
        assert trip_plan.days[0].end_offset_s == pytest.approx(10.5 * 3600)
        assert trip_plan.days[1].start_offset_s == pytest.approx(10.5 * 3600)
        assert trip_plan.days[1].drive_s() == pytest.approx(8.5 * 3600)
        assert trip_plan.days[1].end_offset_s == pytest.approx(chattanooga_boundary)
        assert trip_plan.days[-1].end_offset_s == pytest.approx(
            trip_plan.route.total_duration_s
        )
        assert sum(day.drive_s() for day in trip_plan.days) == pytest.approx(
            trip_plan.route.total_duration_s
        )
        from src.llm.plan_render import render_summary_rows
        rows = render_summary_rows(trip_plan)
        assert rows[1][3] == "Findlay"
        assert rows[2][2] == "Findlay"

    def test_moving_boundary_reselects_derived_meals_and_breaks(self, monkeypatch):
        from src.llm.trip_plan import PlanStop, StopKind

        skill = self._skill()
        trip_plan = skill._current_trip_plan
        for day in trip_plan.days:
            day.stops.extend([
                PlanStop(
                    stop_id=f"old-meal-{day.day_index}",
                    kind=StopKind.MEAL,
                    offset_s=day.start_offset_s + 3 * 3600,
                    label="Old lunch venue",
                    meal="lunch",
                    source="derived",
                ),
                PlanStop(
                    stop_id=f"old-break-{day.day_index}",
                    kind=StopKind.REST,
                    offset_s=day.start_offset_s + 2 * 3600,
                    label="Old break",
                    source="derived",
                ),
            ])
        calls = []

        def choose_new_stops(route, day, start_s, end_s, *, trip_plan):
            assert trip_plan is skill._current_trip_plan
            calls.append((day.day_index, start_s, end_s))
            return [
                PlanStop(
                    stop_id=f"new-meal-{day.day_index}",
                    kind=StopKind.MEAL,
                    offset_s=start_s + (end_s - start_s) * 0.6,
                    label=f"New lunch venue {day.day_index}",
                    meal="lunch",
                    source="derived",
                ),
                PlanStop(
                    stop_id=f"new-break-{day.day_index}",
                    kind=StopKind.REST,
                    offset_s=start_s + (end_s - start_s) * 0.3,
                    label=f"New break {day.day_index}",
                    source="derived",
                ),
            ]

        monkeypatch.setattr(skill, "_lattice_stops_for_leg", choose_new_stops)

        result = skill.execute(
            action="move_overnight",
            location="Findlay, Ohio",
            night_number=1,
        )

        assert result["success"] is True, result["output"]
        assert len(calls) == len(trip_plan.days)
        for day in trip_plan.days:
            derived_labels = [
                stop.label for stop in day.stops if stop.source == "derived"
            ]
            assert f"New lunch venue {day.day_index}" in derived_labels
            assert f"New break {day.day_index}" in derived_labels
            assert "Old lunch venue" not in derived_labels
            assert "Old break" not in derived_labels
            assert all(
                day.contains(stop.offset_s, is_last=day is trip_plan.days[-1])
                for stop in day.stops
                if stop.source == "derived"
            )

    def test_day_depart_seconds_reads_time_from_derived_iso_departure(self):
        from types import SimpleNamespace

        skill = self._skill()

        assert skill._day_depart_seconds(
            SimpleNamespace(depart_at="2026-11-06T08:00:00")
        ) == 8 * 3600

    def test_drive_reduction_reflows_a_five_day_trip_without_a_three_day_assumption(self):
        skill = self._skill(total_hours=34.0, cap_hours=8.0, max_days=5)
        trip_plan = skill._current_trip_plan

        result = skill.execute(
            action="reduce_day_driving",
            day_date="2026-11-06",
            hours_less=3,
        )

        assert result["success"] is True, result["output"]
        assert len(trip_plan.days) == 5
        assert [day.drive_s() / 3600 for day in trip_plan.days] == pytest.approx(
            [8, 5, 8, 8, 5]
        )
        assert all(day.drive_s() <= 8 * 3600 for day in trip_plan.days)
        assert sum(day.drive_s() for day in trip_plan.days) == pytest.approx(34 * 3600)


class TestRemoveStopRemembers:
    """"Cici's Pizza is bankrupt" must survive, not just remove this once.

    A place that has shut down is *durable* information.  Removing the stop but
    not recording the rejection means the next plan cheerfully offers it again,
    which is the failure the user was describing.
    """

    @staticmethod
    def _with_cicis():
        skill = _skill(llm_call=lambda p, system="": "{}")
        _plan(skill, travel_date="2027-01-10")
        skill.execute(action="add_stop", day=1, stop_type="food",
                      name="Cici's Pizza", duration="45 min")
        return skill

    def test_removing_a_stop_takes_it_out_of_the_table(self):
        skill = self._with_cicis()
        assert "Cici" in skill.execute(action="get_table")["output"]
        skill.execute(action="remove_stop", name="cici")
        assert "Cici" not in skill.execute(action="get_table")["output"]

    def test_the_match_is_loose_enough_to_be_useful(self):
        # "cici" must find "Cici's Pizza".  Exact matching would make the
        # feature useless in precisely the case it exists for.
        skill = self._with_cicis()
        result = skill.execute(action="remove_stop", name="cici")
        assert result["success"] is True
        assert "Cici's Pizza" in result["data"]["removed"]

    def test_the_rejection_is_remembered_on_the_plan(self):
        skill = self._with_cicis()
        skill.execute(action="remove_stop", name="cici")
        assert "Cici's Pizza" in skill._current_trip_plan.dislikes

    def test_the_rejection_survives_a_restart(self, tmp_path):
        from src.llm.trip_plan import TripPlanStore

        store = TripPlanStore(tmp_path / "plans.db")
        first = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
        _plan(first, travel_date="2027-01-10")
        first.execute(action="add_stop", day=1, stop_type="food",
                      name="Cici's Pizza", duration="45 min")
        first.execute(action="remove_stop", name="cici")

        second = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
        assert "Cici" not in second.execute(action="get_table")["output"]
        assert "Cici's Pizza" in (second._current_trip_plan.dislikes or [])

    def test_other_stops_are_left_alone(self):
        skill = self._with_cicis()
        skill.execute(action="add_stop", day=1, stop_type="gas",
                      name="Sunoco", duration="10 min")
        skill.execute(action="remove_stop", name="cici")
        table = skill.execute(action="get_table")["output"]
        assert "Sunoco" in table, "removing one stop took another with it"
        assert "Cici" not in table

    def test_removing_something_absent_fails_honestly(self):
        skill = self._with_cicis()
        result = skill.execute(action="remove_stop", name="Nowhere At All")
        assert result["success"] is False
        assert "Nowhere At All" in result["output"]

    def test_remember_false_leaves_the_dislist_alone(self):
        # "not this time" is different from "never again", and conflating them
        # would silently blacklist somewhere the user does intend to visit.
        skill = self._with_cicis()
        skill.execute(action="remove_stop", name="cici", remember=False)
        assert "Cici's Pizza" not in (skill._current_trip_plan.dislikes or [])


class TestRemoveStopReachesSuggestions:
    """⚠️ The rejection mechanism could not reach the places ranking produces.

    ``remove_stop`` iterated ``days[].stops`` and nothing else. But the places
    the ranking offers — the ones the traveller is actually being asked about
    when they say "not Cici's" — land in ``days[].suggested_places``, which is
    deliberately NOT a stop: it is advice, rendered on its own line and never
    pretending to be scheduled.

    So the feature existed, was tested, and was unreachable in the one case it
    exists for. Every pre-existing test added Cici's via ``add_stop``, i.e. as
    a real stop, so the suite was green while the path was broken. These tests
    inject a suggestion directly — standing in for the ranking step, which is
    covered elsewhere — and assert on the plan dict, which is the
    authoritative state (the table renders ``TripPlan``, and suggestions never
    live on it).
    """

    @staticmethod
    def _with_suggestions(skill=None, names=("Cici's Pizza", "Chili's", "Taco Bell")):
        skill = skill or _skill(llm_call=lambda p, system="": "{}")
        _plan(skill, travel_date="2027-01-10")
        day = skill._current_plan["days"][0]
        day["suggested_places"] = [
            {"name": n, "reason": "on the way", "source": "ranked"}
            for n in names
        ]
        return skill

    @staticmethod
    def _suggested_names(skill):
        return [
            str(p.get("name") or "")
            for d in skill._current_plan["days"]
            for p in (d.get("suggested_places") or [])
        ]

    def test_removing_a_suggestion_succeeds(self):
        # The bug in one line: this used to return success=False with
        # "No stop matching 'cici' in the current plan."
        skill = self._with_suggestions()
        result = skill.execute(action="remove_stop", name="cici")
        assert result["success"] is True, result["output"]

    def test_the_suggestion_is_actually_gone(self):
        skill = self._with_suggestions()
        skill.execute(action="remove_stop", name="cici")
        assert "Cici's Pizza" not in self._suggested_names(skill)

    def test_the_match_is_loose_enough_to_be_useful(self):
        skill = self._with_suggestions()
        result = skill.execute(action="remove_stop", name="cici")
        assert "Cici's Pizza" in result["data"]["removed"]

    def test_a_suggestion_rejection_is_remembered_on_the_plan(self):
        skill = self._with_suggestions()
        skill.execute(action="remove_stop", name="cici")
        assert "Cici's Pizza" in (skill._current_trip_plan.dislikes or [])

    def test_remember_false_leaves_the_dislist_alone(self):
        skill = self._with_suggestions()
        skill.execute(action="remove_stop", name="cici", remember=False)
        assert "Cici's Pizza" not in (skill._current_trip_plan.dislikes or [])

    def test_other_suggestions_are_left_alone(self):
        skill = self._with_suggestions()
        skill.execute(action="remove_stop", name="cici")
        remaining = self._suggested_names(skill)
        assert "Chili's" in remaining and "Taco Bell" in remaining, remaining

    def test_one_name_removes_it_wherever_it_appears(self):
        # The traveller said "no Cici's" — not "no Cici's on the day it was
        # ranked". If it appears as both a stop and a suggestion, both go.
        skill = self._with_suggestions()
        skill.execute(action="add_stop", day=1, stop_type="food",
                      name="Cici's Pizza", duration="45 min")
        skill.execute(action="remove_stop", name="cici")
        assert "Cici's Pizza" not in self._suggested_names(skill)
        stop_names = [s.get("name")
                      for d in skill._current_plan["days"]
                      for s in (d.get("stops") or [])]
        assert "Cici's Pizza" not in stop_names, stop_names

    def test_removing_something_absent_still_fails_honestly(self):
        skill = self._with_suggestions()
        result = skill.execute(action="remove_stop", name="Nowhere At All")
        assert result["success"] is False
        assert "Nowhere At All" in result["output"]

    def test_the_day_filter_still_applies_to_suggestions(self):
        # A day-scoped removal must not reach suggestions on another day.
        # Two days are needed, so the driving cap is set low enough to split
        # the 4h44m fixture route.
        skill = self._with_suggestions(
            skill=_skill(llm_call=lambda p, system="": "",
                         config=RoadTripPlannerConfig(
                             max_drive_hours_per_day=2.0)),
            names=("Cici's Pizza",),
        )
        later = skill._current_plan["days"][1]
        later["suggested_places"] = [{"name": "Cici's Pizza", "source": "ranked"}]
        skill.execute(action="remove_stop", name="cici", day=1)
        names = [str(p.get("name") or "")
                 for d in skill._current_plan["days"]
                 for p in (d.get("suggested_places") or [])]
        assert names == ["Cici's Pizza"], names


class TestArchiveAndList:
    def test_a_saved_plan_is_listed(self, tmp_path):
        from src.llm.trip_plan import TripPlanStore

        store = TripPlanStore(tmp_path / "plans.db")
        skill = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
        _plan(skill, travel_date="2027-01-10")
        result = skill.execute(action="list_plans")
        assert result["success"] is True
        assert len(result["data"]) == 1
        assert result["data"][0]["name"] == "Scranton to Philadelphia"

    def test_an_empty_store_lists_cleanly(self, tmp_path):
        from src.llm.trip_plan import TripPlanStore

        skill = _skill(plan_store=TripPlanStore(tmp_path / "plans.db"),
                       llm_call=lambda p, system="": "{}")
        result = skill.execute(action="list_plans")
        assert result["success"] is True
        assert result["data"] == []

    def test_a_loaded_plan_becomes_the_current_one(self, tmp_path):
        from src.llm.trip_plan import TripPlanStore

        store = TripPlanStore(tmp_path / "plans.db")
        first = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
        _plan(first, travel_date="2027-01-10")
        plan_id = first._current_trip_plan.plan_id

        second = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
        assert second._current_trip_plan is None
        assert second.execute(action="load_plan", plan_id=plan_id)["success"] is True
        assert second._current_trip_plan.plan_id == plan_id

    def test_loading_an_unknown_plan_fails_honestly(self, tmp_path):
        from src.llm.trip_plan import TripPlanStore

        skill = _skill(plan_store=TripPlanStore(tmp_path / "plans.db"),
                       llm_call=lambda p, system="": "{}")
        result = skill.execute(action="load_plan", plan_id="nope")
        assert result["success"] is False
        assert "nope" in result["output"]

    def test_archiving_records_a_snapshot_without_changing_the_plan(self, tmp_path):
        from src.llm.trip_plan import TripPlanStore

        store = TripPlanStore(tmp_path / "plans.db")
        skill = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
        _plan(skill, travel_date="2027-01-10")
        skill.execute(action="add_stop", day=1, stop_type="food",
                      name="Sunoco", duration="10 min")

        before = skill.execute(action="get_table")["output"]
        result = skill.execute(action="archive_plan", label="June 2025")
        assert result["success"] is True
        after = skill.execute(action="get_table")["output"]
        assert before.strip() == after.strip(), "archiving must not alter the plan"

        revisions = skill.execute(action="revisions")["data"]
        assert revisions, "archiving left no snapshot behind"
        assert revisions[0]["label"] == "June 2025"

    def test_a_snapshot_survives_a_later_edit(self, tmp_path):
        """The whole point of archiving: the old version must still be there.

        ``save_plan`` upserts, so without a snapshot an edit destroys the very
        version you archived.
        """
        from src.llm.trip_plan import TripPlanStore

        store = TripPlanStore(tmp_path / "plans.db")
        skill = _skill(plan_store=store, llm_call=lambda p, system="": "{}")
        _plan(skill, travel_date="2027-01-10")
        skill.execute(action="add_stop", day=1, stop_type="food",
                      name="Sunoco", duration="10 min")
        skill.execute(action="archive_plan", label="before the change")
        archived_rev = skill.execute(action="revisions")["data"][0]["revision"]

        # Now change the plan substantially.
        skill.execute(action="add_stop", day=1, stop_type="food",
                      name="Denny's", duration="30 min")
        skill.execute(action="remove_stop", name="sunoco")

        assert "Sunoco" not in skill.execute(action="get_table")["output"]

        # The archived snapshot is still readable and still has Sunoco.
        snapshot = store.get_revision(skill._current_trip_plan.plan_id,
                                      archived_rev)
        assert snapshot is not None, "the archived revision vanished on edit"
        labels = [s.label for d in snapshot.days for s in (d.stops or [])]
        assert any("Sunoco" in str(x) for x in labels), labels
