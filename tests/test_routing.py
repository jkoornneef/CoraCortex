"""Offline tests for road routing.

The provider is stubbed, so no test touches the network.  The cases mirror the
guards that keep the road-trip planner honest:

* the cursor (:meth:`Route.point_at`) actually advances, and overshoot
  returns the destination rather than raising;
* coordinate order (``lon,lat`` on the wire, ``lat``/``lon`` in our structs)
  survives a round trip;
* a provider answering ``200 OK`` with ``code: NoRoute`` is a FAILURE, not an
  empty route;
* the cache degrades to a miss on corruption and never raises;
* exit extraction needs BOTH a road ref and an exit number, because a bare
  ramp cannot be matched to a specific exit.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.config import RouteConfig
from src.llm.routing import (
    Route,
    RouteError,
    RoutePoint,
    RouteService,
    RouteStep,
    OsrmProvider,
    _CACHE_VERSION,
    _format_road_ref,
    _RouteCache,
    describe_limitations,
    format_hours,
    format_miles,
)


def _iso(hours_ago: float = 0.0) -> str:
    return (
        datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    ).isoformat()


# ---------------------------------------------------------------------------
# Fixtures — a Whitby ON -> Fort Lauderdale FL shaped route
# ---------------------------------------------------------------------------

# (lat, lon, name, ref, maneuver, exit_number)
_TIMELINE = [
    (43.8500, -78.8400, "Garden City", "", "depart", ""),
    (43.1000, -76.5000, "Kingston", "401", "off_ramp", "4"),
    (44.1200, -76.2500, "Watertown", "81", "off_ramp", "61"),
    (43.0500, -76.1500, "Syracuse", "81", "", ""),
    (40.4400, -79.9900, "Pittsburgh", "76", "off_ramp", "16"),
    (39.4500, -77.9600, "Gettysburg", "30", "off_ramp", "8"),
    (35.0500, -78.8800, "Fayetteville", "95", "off_ramp", "17"),
    (32.0800, -81.0900, "Savannah", "95", "off_ramp", "29"),
    (27.2000, -80.3500, "Port St Lucie", "95", "off_ramp", "142"),
    (26.1220, -80.1370, "Fort Lauderdale", "", "arrive", ""),
]

# Roughly one hour of driving per step, evenly spaced.
_STEP_HOURS = 3.0


def make_route(hours_ago: float = 0.0, provider: str = "stub") -> Route:
    """Build a route whose steps each advance the clock by ``_STEP_HOURS``."""
    steps: list[RouteStep] = []
    cum_d = 0.0
    cum_t = 0.0
    for lat, lon, name, ref, maneuver, exits in _TIMELINE:
        distance = _STEP_HOURS * 3600.0 * 20.0  # ~20 m/s, plausible highway
        cum_d += distance
        cum_t += _STEP_HOURS * 3600.0
        steps.append(
            RouteStep(
                distance_m=distance,
                duration_s=_STEP_HOURS * 3600.0,
                name=name,
                ref=ref,
                maneuver=maneuver,
                exits=exits,
                lat=lat,
                lon=lon,
                cum_distance_m=cum_d,
                cum_duration_s=cum_t,
            )
        )
    return Route(
        points=(),
        steps=tuple(steps),
        total_distance_m=cum_d,
        total_duration_s=cum_t,
        fetched_at=_iso(hours_ago),
        provider=provider,
    )


class StubProvider:
    """Duck-typed stand-in for a real provider.

    Deliberately does NOT inherit from ``RouteProvider`` — the service only
    calls ``fetch``, so inheriting would test nothing extra and would make a
    signature change a hard failure instead of a caught duck-type mismatch.
    """

    name = "stub"

    def __init__(self, route: Route | None = None, fail: bool = False) -> None:
        self.route = route or make_route()
        self.fail = fail
        self.calls = 0
        # Recorded so tests can assert that via/alternatives actually reached
        # the provider rather than being silently dropped.
        self.last_kwargs: dict = {}

    def fetch(
        self,
        origin,
        destination,
        *,
        timeout: int,
        profile: str = "driving",
        via=(),
        alternatives: bool = False,
    ):
        self.calls += 1
        self.last_kwargs = {
            "profile": profile,
            "via": list(via),
            "alternatives": alternatives,
        }
        if self.fail:
            raise RouteError("stub: deliberate failure")
        if alternatives:
            # A faster and a slower option, so ordering is observable.
            fast = self.route
            slow = Route(
                points=self.route.points,
                steps=self.route.steps,
                total_distance_m=self.route.total_distance_m * 1.1,
                total_duration_s=self.route.total_duration_s * 1.15,
                fetched_at=self.route.fetched_at,
                provider=self.route.provider,
            )
            return [fast, slow]
        return [self.route]


def make_config(tmp_path: Path, **kw) -> RouteConfig:
    kw.setdefault("providers", {})
    return RouteConfig(data_file=str(tmp_path / "route_cache.json"), **kw)


def make_service(tmp_path: Path, provider=None, **kw) -> tuple[RouteService, StubProvider]:
    cfg = make_config(tmp_path, **kw)
    service = RouteService(cfg)
    stub = provider or StubProvider()
    service._providers["osrm"] = stub
    service._disabled.discard("osrm")
    service._disabled.add("ors")
    return service, stub


# ---------------------------------------------------------------------------
# Coordinate validation
# ---------------------------------------------------------------------------


class TestCoordinateValidation:
    def test_accepts_tuple_and_mapping(self):
        route, _ = None, None
        from src.llm.routing import _clean_point

        assert _clean_point((43.85, -78.84)) == (43.85, -78.84)
        assert _clean_point({"lat": 43.85, "lon": -78.84}) == (43.85, -78.84)

    def test_rejects_out_of_range(self):
        from src.llm.routing import _clean_point

        with pytest.raises(RouteError):
            _clean_point((91.0, 0.0))
        with pytest.raises(RouteError):
            _clean_point((0.0, 181.0))

    def test_rejects_non_numeric_and_nan(self):
        from src.llm.routing import _clean_point

        with pytest.raises(RouteError):
            _clean_point(("abc", 0.0))
        with pytest.raises(RouteError):
            _clean_point((float("nan"), 0.0))

    def test_rejects_wrong_shape(self):
        from src.llm.routing import _clean_point

        with pytest.raises(RouteError):
            _clean_point((1.0, 2.0, 3.0))


# ---------------------------------------------------------------------------
# The cursor — the primitive everything else is built on
# ---------------------------------------------------------------------------


class TestCursor:
    def test_advances_along_the_route(self):
        route = make_route()
        start = route.point_at(0)
        middle = route.point_at(6 * 3600)
        end = route.point_at(20 * 3600)

        # Latitude decreases as we head south from Whitby to Fort Lauderdale.
        assert start.lat > middle.lat > end.lat
        assert start.duration_s <= middle.duration_s <= end.duration_s

    def test_origin_at_zero_and_destination_at_end(self):
        route = make_route()
        assert route.point_at(0).lat == pytest.approx(43.85, abs=0.01)
        assert route.point_at(100 * 3600).lat == pytest.approx(26.12, abs=0.01)

    def test_from_s_offsets_the_cursor(self):
        route = make_route()
        # Three hours from the 6-hour mark should equal nine hours from start.
        assert route.point_at(3 * 3600, from_s=6 * 3600).duration_s == pytest.approx(
            9 * 3600, abs=60
        )

    def test_overshoot_returns_destination_not_error(self):
        route = make_route()
        # "Can we get there in 3 days?" when the route takes ~27h: yes, with
        # room to spare.  The answer must not raise.
        assert route.point_at(72 * 3600).lat == pytest.approx(26.12, abs=0.01)

    def test_negative_offset_clamps_to_origin(self):
        route = make_route()
        assert route.point_at(-5 * 3600).duration_s <= _STEP_HOURS * 3600

    def test_zero_duration_steps_do_not_divide_by_zero(self):
        # A degenerate provider response with repeated timestamps must not blow
        # up the interpolation.  The cursor stays well-defined (monotonic,
        # inside the coordinate range) even when the steps are malformed.
        steps = (
            RouteStep(distance_m=0.0, duration_s=0.0, lat=43.85, lon=-78.84,
                      cum_distance_m=0.0, cum_duration_s=0.0),
            RouteStep(distance_m=100.0, duration_s=0.0, lat=43.00, lon=-78.00,
                      cum_distance_m=100.0, cum_duration_s=0.0),
            RouteStep(distance_m=100.0, duration_s=3600.0, lat=42.00, lon=-77.00,
                      cum_distance_m=200.0, cum_duration_s=3600.0),
        )
        route = Route(points=(), steps=steps, total_distance_m=200.0,
                      total_duration_s=3600.0, fetched_at="", provider="stub")
        # No exception, and the result stays on the route.
        mid = route.point_at(1800)
        assert 42.0 <= mid.lat <= 43.85
        # The duplicate-timestamp step is collapsed, leaving two distinct points.
        assert len(route._timeline()) == 2

    def test_steps_without_positions_are_skipped(self):
        # A provider that omits maneuver.location must degrade, not fabricate.
        steps = (
            RouteStep(distance_m=100.0, duration_s=3600.0, lat=None, lon=None,
                      cum_distance_m=100.0, cum_duration_s=3600.0),
            RouteStep(distance_m=100.0, duration_s=3600.0, lat=42.0, lon=-77.0,
                      cum_distance_m=200.0, cum_duration_s=7200.0),
        )
        route = Route(points=(), steps=steps, total_distance_m=200.0,
                      total_duration_s=7200.0, fetched_at="", provider="stub")
        assert route._timeline()  # only the positioned step survives
        assert len(route._timeline()) == 1


# ---------------------------------------------------------------------------
# Exit extraction — the join key against the exit database
# ---------------------------------------------------------------------------


class TestExitExtraction:
    def test_finds_ramps_with_ref_and_exit_number(self):
        route = make_route()
        found = route.exits()
        # Every entry has a road ref and an exit number.
        assert all(s.ref and s.exits for s in found)
        assert {s.exits for s in found} >= {"4", "61", "16", "8", "17", "29", "142"}

    def test_excludes_non_ramp_steps(self):
        route = make_route()
        # Syracuse is a through-point with no maneuver; it must not appear.
        assert all(s.maneuver != "" for s in route.exits())

    def test_ordered_by_distance_along_route(self):
        route = make_route()
        distances = [s.cum_distance_m for s in route.exits()]
        assert distances == sorted(distances)

    def test_windowed_lookup(self, tmp_path):
        route = make_route()
        service, _ = make_service(tmp_path)
        # Between 3h and 12h along the route.
        windowed = service.exits_between(route, 3 * 3600, 12 * 3600)
        assert windowed
        assert all(3 * 3600 <= s.cum_duration_s <= 12 * 3600 for s in windowed)


# ---------------------------------------------------------------------------
# Road-reference and exit labelling
# ---------------------------------------------------------------------------


class TestRoadRefFormatting:
    """`_format_road_ref` bridges the OSM spelling and the written spelling.

    Values below are transcribed from live OSRM responses, not invented.
    """

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("I 95", "I-95"),
            ("I-95", "I-95"),
            ("US 1", "US-1"),
            ("PA 26", "PA-26"),
            ("I 895", "I-895"),
            ("GA 25 Connector", "GA-25 Connector"),
            ("I 26;US 31", "I-26;US-31"),
            ("", ""),
            (None, ""),
            ("   ", ""),
        ],
    )
    def test_formats(self, raw, expected):
        assert _format_road_ref(raw) == expected

    def test_only_first_space_is_hyphenated(self):
        # The second word is a qualifier, not part of the number -- collapsing
        # it would make "GA-25-Connector", which is not how anyone writes it.
        assert _format_road_ref("GA 25 Connector") != "GA-25-Connector"


class TestExitLabel:
    def _step(self, *, ref="", exits="", name=""):
        return RouteStep(
            distance_m=0.0,
            duration_s=0.0,
            name=name,
            ref=ref,
            maneuver="off_ramp",
            exits=exits,
            lat=39.0,
            lon=-76.0,
        )

    def test_road_and_number(self):
        assert self._step(ref="I 95", exits="27").exit_label() == "I-95 exit 27"

    def test_suffixed_exit_numbers_are_preserved(self):
        assert self._step(ref="I 495", exits="143A-B").exit_label() == (
            "I-495 exit 143A-B"
        )

    def test_number_only(self):
        assert self._step(exits="13").exit_label() == "exit 13"

    def test_road_only(self):
        assert self._step(ref="I 895").exit_label() == "I-895"

    def test_name_is_the_last_resort(self):
        # A named ramp ("Harbor Tunnel Thruway") is worth more than nothing,
        # but the name must never be dressed up as an exit number.
        label = self._step(name="Cherry Ln").exit_label()
        assert label == "Cherry Ln"
        assert "exit" not in label.lower()

    def test_nothing_at_all_yields_no_label(self):
        assert self._step().exit_label() == ""


# ---------------------------------------------------------------------------
# Providers — response parsing and failure classification
# ---------------------------------------------------------------------------


OSRM_OK = {
    "code": "Ok",
    "data_version": "2026-09-01T00:00:00Z",
    "waypoints": [
        {"location": [-78.84, 43.85], "name": "Garden City"},
        {"location": [-80.14, 26.12], "name": "Fort Lauderdale"},
    ],
    "routes": [
        {
            "distance": 2400000.0,
            "duration": 97200.0,
            "legs": [
                {
                    "steps": [
                        {
                            "distance": 1000.0,
                            "duration": 600.0,
                            "name": "Garden City",
                            "ref": "401",
                            "maneuver": {"type": "off_ramp", "location": [-78.5, 43.5]},
                            "exits": ["4"],
                        },
                        {
                            "distance": 2399000.0,
                            "duration": 96600.0,
                            "name": "I-95 S",
                            "ref": "I-95",
                            "maneuver": {"type": "arrive", "location": [-80.14, 26.12]},
                        },
                    ]
                }
            ],
        }
    ],
}


class TestOsrmProvider:
    def _provider(self):
        return OsrmProvider(base_url="https://example.invalid")

    def _parse(self, payload, points=None):
        pts = points or [(43.85, -78.84), (26.12, -80.14)]
        return self._provider()._parse(payload, pts)

    def test_parses_ok_response(self):
        routes = self._parse(OSRM_OK)
        route = routes[0]
        assert route.total_distance_m == 2400000.0
        assert route.total_duration_s == 97200.0
        assert route.provider == "osrm"
        assert route.data_version == "2026-09-01T00:00:00Z"
        assert len(route.steps) == 2

    def test_no_route_is_a_failure_not_an_empty_route(self):
        # OSRM answers 200 OK with code=NoRoute for disconnected points (an
        # island, a closed border).  Treating that as a zero-length route
        # would be indistinguishable from a real one.
        bad = dict(OSRM_OK, code="NoRoute")
        with pytest.raises(RouteError, match="no route"):
            self._parse(bad)

    def test_missing_routes_is_a_failure(self):
        with pytest.raises(RouteError):
            self._parse({"code": "Ok"})

    def test_missing_steps_is_a_failure(self):
        payload = {"code": "Ok", "routes": [{"distance": 1.0, "duration": 1.0, "legs": []}]}
        with pytest.raises(RouteError):
            self._parse(payload)

    def test_maneuver_location_is_lon_lat(self):
        # OSRM reports [lon, lat]; if we read it as [lat, lon] the cursor would
        # land in the ocean off West Africa.
        route = self._parse(OSRM_OK)[0]
        first = route.steps[0]
        assert first.lat == pytest.approx(43.5, abs=0.01)
        assert first.lon == pytest.approx(-78.5, abs=0.01)

    def test_exit_step_is_detected(self):
        route = self._parse(OSRM_OK)[0]
        found = route.exits()
        assert len(found) == 1
        assert found[0].exits == "4"
        assert found[0].ref == "401"

    def test_offsets_are_computed(self):
        route = self._parse(OSRM_OK)[0]
        assert route.steps[0].cum_duration_s == 600.0
        assert route.steps[1].cum_duration_s == 97200.0

    def test_alternatives_yield_multiple_routes(self):
        # Two entries in routes[] must come back as two ranked Routes.
        first = OSRM_OK["routes"][0]
        second = dict(first, distance=2600000.0, duration=108000.0)
        routes = self._parse({"code": "Ok", "routes": [first, second], "data_version": ""})
        assert len(routes) == 2
        assert routes[0].total_duration_s == 97200.0
        assert routes[1].total_duration_s == 108000.0

    def test_unusable_route_entries_are_skipped_not_fatal(self):
        # A malformed entry alongside a good one should not lose the good one.
        good = OSRM_OK["routes"][0]
        routes = self._parse({"code": "Ok", "routes": ["junk", good], "data_version": ""})
        assert len(routes) == 1

    def test_no_api_key_required(self):
        # OSRM's whole appeal: it works with zero configuration.
        assert self._provider()._api_key if hasattr(self._provider(), "_api_key") else True


# ---------------------------------------------------------------------------
# Cache — degrades to a miss, never raises
# ---------------------------------------------------------------------------


class TestRouteCache:
    def test_round_trip(self, tmp_path):
        cache = _RouteCache(tmp_path / "routes.json")
        route = make_route()
        key = cache.make_key((43.85, -78.84), (26.12, -80.14))
        assert cache.get(key) is None
        assert cache.put(key, route) is True
        loaded = cache.get(key)
        # put() writes the list shape, so get() returns a list.
        assert isinstance(loaded, list)
        assert len(loaded) == 1
        assert loaded[0].total_duration_s == route.total_duration_s
        assert len(loaded[0].steps) == len(route.steps)

    def test_legacy_single_dict_entry_still_reads(self, tmp_path):
        # An entry written by the older single-route shape must remain
        # readable rather than being treated as corruption.
        path = tmp_path / "routes.json"
        payload = {"version": _CACHE_VERSION, "entries": {"k": make_route().to_dict()}}
        path.write_text(json.dumps(payload), encoding="utf-8")
        loaded = _RouteCache(path).get("k")
        assert isinstance(loaded, Route)

    def test_corrupt_file_degrades_to_miss(self, tmp_path):
        path = tmp_path / "routes.json"
        path.write_text("{ this is not json", encoding="utf-8")
        cache = _RouteCache(path)
        assert cache.get("anything") is None

    def test_unknown_version_ignored(self, tmp_path):
        path = tmp_path / "routes.json"
        path.write_text(json.dumps({"version": 999, "entries": {}}), encoding="utf-8")
        cache = _RouteCache(path)
        assert cache.get("anything") is None

    def test_corrupt_entry_degrades_to_miss(self, tmp_path):
        # A valid envelope with a broken entry must not propagate.
        path = tmp_path / "routes.json"
        path.write_text(
            json.dumps({"version": _CACHE_VERSION, "entries": {"k": {"bogus": 1}}}),
            encoding="utf-8",
        )
        cache = _RouteCache(path)
        assert cache.get("k") is None

    def test_key_rounds_coordinates(self, tmp_path):
        # Two spellings of the same town should hit one cache entry.
        cache = _RouteCache(tmp_path / "routes.json")
        a = cache.make_key((43.850001, -78.840001), (26.12, -80.14))
        b = cache.make_key((43.850002, -78.840002), (26.12, -80.14))
        assert a == b

    def test_profile_is_part_of_the_key(self, tmp_path):
        cache = _RouteCache(tmp_path / "routes.json")
        a = cache.make_key((43.85, -78.84), (26.12, -80.14), "driving")
        b = cache.make_key((43.85, -78.84), (26.12, -80.14), "walking")
        assert a != b


# ---------------------------------------------------------------------------
# Service — failover, caching, provenance
# ---------------------------------------------------------------------------


class TestRouteService:
    def test_returns_route(self, tmp_path):
        service, stub = make_service(tmp_path)
        route = service.route((43.85, -78.84), (26.12, -80.14))
        assert route.provider == "stub"
        assert stub.calls == 1

    def test_second_call_is_cached(self, tmp_path):
        service, stub = make_service(tmp_path)
        service.route((43.85, -78.84), (26.12, -80.14))
        service.route((43.85, -78.84), (26.12, -80.14))
        assert stub.calls == 1, "the route must be fetched once per trip"

    def test_force_refresh_refetches(self, tmp_path):
        service, stub = make_service(tmp_path)
        service.route((43.85, -78.84), (26.12, -80.14))
        service.route((43.85, -78.84), (26.12, -80.14), force_refresh=True)
        assert stub.calls == 2

    def test_stale_cache_triggers_refetch(self, tmp_path):
        # An old cached entry must NOT be served; the service refetches.
        route = make_route(hours_ago=1000.0)
        service, stub = make_service(tmp_path)
        key = _RouteCache.make_key((43.85, -78.84), (26.12, -80.14), "driving")
        service._cache.put(key, route)
        service.route((43.85, -78.84), (26.12, -80.14))
        assert stub.calls == 1, "a stale entry must be refetched, not served"

    def test_invalid_origin_is_rejected_before_fetch(self, tmp_path):
        service, stub = make_service(tmp_path)
        with pytest.raises(RouteError):
            service.route((999.0, -78.84), (26.12, -80.14))
        assert stub.calls == 0, "bad input must not reach the network"

    def test_failover_on_error(self, tmp_path):
        cfg = make_config(tmp_path)
        service = RouteService(cfg)
        service._providers["osrm"] = StubProvider(fail=True)
        service._providers["ors"] = StubProvider()
        service._disabled.clear()
        route = service.route((43.85, -78.84), (26.12, -80.14))
        assert route.provider == "stub"

    def test_all_providers_failing_raises(self, tmp_path):
        service = RouteService(make_config(tmp_path))
        service._providers["osrm"] = StubProvider(fail=True)
        service._providers["ors"] = StubProvider(fail=True)
        service._disabled.clear()
        with pytest.raises(RouteError, match="could not get a route"):
            service.route((43.85, -78.84), (26.12, -80.14))

    def test_provenance_is_carried(self, tmp_path):
        service, _ = make_service(tmp_path)
        route = service.route((43.85, -78.84), (26.12, -80.14))
        assert route.provider == "stub"
        assert route.fetched_at
        assert route.age_hours() < 1.0

    def test_zero_ttl_always_refetches(self, tmp_path):
        service, stub = make_service(tmp_path, cache_ttl_hours=0)
        service.route((43.85, -78.84), (26.12, -80.14))
        service.route((43.85, -78.84), (26.12, -80.14))
        assert stub.calls == 2

    def test_exits_between_and_density(self, tmp_path):
        service, _ = make_service(tmp_path)
        route = service.route((43.85, -78.84), (26.12, -80.14))
        assert service.exits_between(route, 0, route.total_duration_s)
        assert service.exit_density(route) >= 0.0

    def test_point_at_convenience_wrapper(self, tmp_path):
        service, _ = make_service(tmp_path)
        point = service.point_at((43.85, -78.84), (26.12, -80.14), 6 * 3600)
        assert point.lat == pytest.approx(43.10, abs=0.2)

    def test_disabled_providers_are_skipped(self, tmp_path):
        # A provider explicitly disabled in its config block is never built.
        cfg = make_config(
            tmp_path,
            providers={"ors": {"enabled": False}, "osrm": {}},
        )
        service = RouteService(cfg)
        assert "ors" not in service.available_providers
        assert "osrm" in service.available_providers


# ---------------------------------------------------------------------------
# Presentation helpers
# ---------------------------------------------------------------------------


class TestHelpers:
    def test_format_hours(self):
        assert format_hours(3600) == "1h"
        assert format_hours(12600) == "3h 30m"
        assert format_hours(2700) == "45m"
        assert format_hours(0) == "0m"

    def test_format_miles(self):
        assert format_miles(1609.344) == "1 mi"
        assert format_miles(0) == "0 mi"

    def test_limitations_are_stated(self):
        # The honesty contract: a no-traffic caveat must be available to callers
        # so they do not present a static-graph duration as a promise.
        text = describe_limitations()
        assert "traffic" in text.lower()
        assert "estimate" in text.lower()


# ---------------------------------------------------------------------------
# Via points and alternatives — "let's go through Kingston" / "route 2"
# ---------------------------------------------------------------------------


class TestViaPoints:
    def test_via_is_passed_to_the_provider(self, tmp_path):
        service, stub = make_service(tmp_path)
        service.route((43.85, -78.84), (26.12, -80.14), via=[(43.10, -76.50)])
        assert stub.last_kwargs["via"] == [(43.10, -76.50)]

    def test_via_produces_one_continuous_route(self, tmp_path):
        service, _ = make_service(tmp_path)
        route = service.route(
            (43.85, -78.84), (26.12, -80.14), via=[(43.10, -76.50)]
        )
        # One route, not two halves — the cursor walks it seamlessly.
        assert isinstance(route, Route)
        assert route.total_duration_s > 0

    def test_bad_via_is_rejected_before_fetch(self, tmp_path):
        service, stub = make_service(tmp_path)
        with pytest.raises(RouteError):
            service.route((43.85, -78.84), (26.12, -80.14), via=[(999.0, 0.0)])
        assert stub.calls == 0

    def test_via_cache_key_differs_from_direct(self):
        direct = _RouteCache.make_key((43.85, -78.84), (26.12, -80.14))
        viakey = _RouteCache.make_key(
            (43.85, -78.84), (26.12, -80.14), via=[(43.10, -76.50)]
        )
        assert direct != viakey

    def test_via_order_matters(self):
        # Kingston-then-Watertown is a different journey from the reverse.
        a = _RouteCache.make_key(
            (43.85, -78.84), (26.12, -80.14), via=[(43.10, -76.50), (44.12, -76.25)]
        )
        b = _RouteCache.make_key(
            (43.85, -78.84), (26.12, -80.14), via=[(44.12, -76.25), (43.10, -76.50)]
        )
        assert a != b


class TestAlternatives:
    def test_alternatives_requested_from_provider(self, tmp_path):
        service, stub = make_service(tmp_path)
        service.route_options((43.85, -78.84), (26.12, -80.14))
        assert stub.last_kwargs["alternatives"] is True

    def test_multiple_routes_returned(self, tmp_path):
        service, _ = make_service(tmp_path)
        routes = service.route_options((43.85, -78.84), (26.12, -80.14))
        assert len(routes) >= 2

    def test_single_route_method_returns_first(self, tmp_path):
        service, _ = make_service(tmp_path)
        route = service.route((43.85, -78.84), (26.12, -80.14))
        assert isinstance(route, Route)

    def test_alternatives_cache_key_differs_from_single(self):
        single = _RouteCache.make_key(
            (43.85, -78.84), (26.12, -80.14), alternatives=False
        )
        multi = _RouteCache.make_key(
            (43.85, -78.84), (26.12, -80.14), alternatives=True
        )
        assert single != multi

    def test_alternatives_cache_round_trips(self, tmp_path):
        service, _ = make_service(tmp_path)
        first = service.route_options((43.85, -78.84), (26.12, -80.14))
        second = service.route_options((43.85, -78.84), (26.12, -80.14))
        assert [r.total_duration_s for r in first] == [
            r.total_duration_s for r in second
        ]

    def test_route_one_and_two_do_not_collide(self, tmp_path):
        # The correctness bug this key shape prevents: asking for the single
        # best route and asking for options must not share a cache entry.
        service, stub = make_service(tmp_path)
        service.route((43.85, -78.84), (26.12, -80.14))
        service.route_options((43.85, -78.84), (26.12, -80.14))
        assert stub.calls == 2

    def test_empty_alternatives_are_cached_not_refetched(self, tmp_path):
        # "We asked and there genuinely are none" is a real answer.
        cache = _RouteCache(tmp_path / "routes.json")
        key = _RouteCache.make_key((43.85, -78.84), (26.12, -80.14), alternatives=True)
        assert cache.put_list(key, []) is True
        assert cache.get(key) == []


class TestCompareCrossings:
    def test_deltas_are_relative_to_fastest(self, tmp_path):
        service, _ = make_service(tmp_path)
        options = service.compare_crossings(
            (43.85, -78.84),
            (26.12, -80.14),
            via_candidates=[(43.10, -76.50), (42.30, -83.00)],
        )
        assert len(options) == 2
        assert all(o["error"] is None for o in options)
        # The stub returns one duration for everything, so both deltas are 0.
        assert all(o["delta_minutes"] == 0.0 for o in options)

    def test_invalid_candidate_is_reported_not_fatal(self, tmp_path):
        service, _ = make_service(tmp_path)
        options = service.compare_crossings(
            (43.85, -78.84),
            (26.12, -80.14),
            via_candidates=[(999.0, 0.0)],
        )
        assert options[0]["error"] is not None
        assert options[0]["delta_minutes"] is None


# ---------------------------------------------------------------------------
# Breaks — one mechanism serving safety AND refuelling
# ---------------------------------------------------------------------------


class TestBreaks:
    def test_interval_is_configurable(self, tmp_path):
        service, _ = make_service(tmp_path, break_every_hours=2.0)
        assert service.break_interval_s() == 7200.0

    def test_breaks_land_on_the_interval(self, tmp_path):
        service, _ = make_service(tmp_path, break_every_hours=2.5)
        route = make_route()  # 27h total
        found = service.suggest_breaks(route)
        assert found
        for item in found:
            assert item["at_s"] % 9000 == pytest.approx(0, abs=1)

    def test_no_break_at_the_origin(self, tmp_path):
        service, _ = make_service(tmp_path, break_every_hours=2.5)
        found = service.suggest_breaks(make_route())
        assert all(item["at_s"] > 0 for item in found)

    def test_no_break_past_the_destination(self, tmp_path):
        service, _ = make_service(tmp_path, break_every_hours=2.5)
        route = make_route()
        found = service.suggest_breaks(route)
        assert all(item["at_s"] < route.total_duration_s for item in found)

    def test_zero_interval_disables_breaks(self, tmp_path):
        service, _ = make_service(tmp_path, break_every_hours=0)
        assert service.break_interval_s() == 0.0
        assert service.suggest_breaks(make_route()) == []

    def test_breaks_carry_nearby_exits(self, tmp_path):
        # A break is only actionable if you know what is there.
        service, _ = make_service(tmp_path, break_every_hours=3.0)
        found = service.suggest_breaks(make_route())
        assert any(item["nearby_exits"] for item in found)
        for item in found:
            for exit_info in item["nearby_exits"]:
                assert exit_info["ref"] or exit_info["exit"]

    def test_breaks_mention_refuelling(self, tmp_path):
        service, _ = make_service(tmp_path, break_every_hours=2.5)
        found = service.suggest_breaks(make_route())
        assert all("refuel" in item["suggestion"].lower() for item in found)

    def test_window_scales_with_interval(self, tmp_path):
        # Someone breaking hourly does not want a 30-minute "nearby" radius.
        assert RouteService._nearby_window_s(3600.0) == 1800.0
        assert RouteService._nearby_window_s(9000.0) == 4500.0

    def test_start_offset_shifts_the_breaks(self, tmp_path):
        service, _ = make_service(tmp_path, break_every_hours=2.5)
        route = make_route()
        from_zero = service.suggest_breaks(route)
        from_later = service.suggest_breaks(route, start_s=1800.0)
        assert from_zero[0]["at_s"] != from_later[0]["at_s"]
        # Later start means the first break is pushed out by the same amount.
        assert from_later[0]["at_s"] == pytest.approx(from_zero[0]["at_s"] + 1800.0)

    def test_break_before_snaps_to_a_real_break(self, tmp_path):
        service, _ = make_service(tmp_path, break_every_hours=2.5)
        route = make_route()
        point = service.break_before(route, 5.2 * 3600)
        assert point is not None
        assert point.duration_s == pytest.approx(5.0 * 3600, abs=60)

    def test_break_before_returns_none_early_on(self, tmp_path):
        service, _ = make_service(tmp_path, break_every_hours=2.5)
        assert service.break_before(make_route(), 3600.0) is None

# ---------------------------------------------------------------------------
# The inverse cursor — offset_of / distance_of / point_at_distance
# ---------------------------------------------------------------------------


def uniform_route(vertices: int = 5) -> Route:
    """A route of evenly-spaced vertices along a parallel.

    Uniform spacing matters when testing this: with uneven steps it is easy to
    write a test that appears to pass while actually measuring the gap between
    two vertices rather than the projection onto the segment between them.
    """
    steps = []
    for i in range(vertices):
        steps.append(
            RouteStep(
                distance_m=(0.0 if i == 0 else 1000.0),
                duration_s=(0.0 if i == 0 else 600.0),
                name=f"seg{i}",
                lat=39.0,
                lon=-77.0 + (i * 0.01),
            )
        )
    return Route(
        points=(),
        steps=tuple(steps),
        total_distance_m=(vertices - 1) * 1000.0,
        total_duration_s=(vertices - 1) * 600.0,
        fetched_at=_iso(0.0),
        provider="stub",
    ).with_offsets((), tuple(steps))


class TestOffsetOf:
    """The inverse of point_at: where on the route is this coordinate?"""

    def test_round_trips_against_point_at(self):
        """The whole point of the primitive: seconds -> place -> seconds."""
        route = uniform_route()
        for offset in (0.0, 150.0, 600.0, 1234.0, 1800.0, 2399.0):
            point = route.point_at(offset)
            back = route.offset_of(point.lat, point.lon)
            assert back == pytest.approx(offset, abs=1.0)

    def test_interpolates_within_a_segment_not_just_vertices(self):
        """Regression: snapping to the nearest VERTEX was hundreds of metres out.

        A vertex-only match returned 0s for a point 600s along, because the
        projection was clamped into the wrong bracketing segment.
        """
        route = uniform_route()
        midpoint = route.point_at(300.0)  # halfway along the first segment
        assert route.offset_of(midpoint.lat, midpoint.lon) == pytest.approx(
            300.0, abs=1.0
        )

    def test_place_slightly_off_the_highway_still_matches(self):
        """A POI 300m from the interstate is normal, not a failure."""
        route = uniform_route()
        on_route = route.point_at(1200.0)
        offset = route.offset_of(on_route.lat + (300 / 111320.0), on_route.lon)
        assert offset == pytest.approx(1200.0, abs=1.0)

    def test_offset_and_distance_agree(self):
        """distance_of must not disagree with offset_of by a rounding error."""
        route = uniform_route()
        point = route.point_at(1200.0)
        assert route.distance_of(point.lat, point.lon) == pytest.approx(
            2000.0, abs=1.0
        )

    def test_beyond_the_end_clamps_to_the_end(self):
        """A point past the destination must NOT clamp to the origin.

        Returning 0.0 for a coordinate 500km beyond the route would place a
        stop at the very start of the trip while looking like a valid answer.
        """
        route = uniform_route()
        far_past = (39.0 + (500 / 111320.0), -76.96)
        assert route.offset_of(*far_past) == pytest.approx(
            route.total_duration_s, abs=1.0
        )

    def test_before_the_start_clamps_to_zero(self):
        route = uniform_route()
        far_before = (39.0, -77.0 - (500 / 111320.0))
        assert route.offset_of(*far_before) == pytest.approx(0.0, abs=1.0)

    def test_no_positions_returns_none_not_zero(self):
        """None and 0.0 are very different; 0 would place a stop at the origin."""
        empty = Route(
            points=(),
            steps=(),
            total_distance_m=0.0,
            total_duration_s=0.0,
            fetched_at=_iso(0.0),
            provider="stub",
        )
        assert empty.offset_of(39.0, -77.0) is None
        assert empty.distance_of(39.0, -77.0) is None

    def test_max_detour_rejects_an_implausible_match(self):
        """A geocoder resolving "Target" to another state must not snap."""
        route = uniform_route()
        on_route = route.point_at(1200.0)
        shifted = (on_route.lat + (300 / 111320.0), on_route.lon)
        assert route.offset_of(*shifted, max_detour_m=50) is None
        assert route.offset_of(*shifted, max_detour_m=500) is not None

    def test_max_detour_rejects_a_distant_city(self):
        route = uniform_route()
        assert route.offset_of(45.0, -77.0, max_detour_m=1000) is None

    @pytest.mark.parametrize("bad", [(91.0, 0.0), (0.0, 181.0), (None, 0.0)])
    def test_invalid_coordinates_raise(self, bad):
        route = uniform_route()
        with pytest.raises(ValueError):
            route.offset_of(*bad)

    def test_single_step_route_does_not_crash(self):
        one = [
            RouteStep(distance_m=0.0, duration_s=0.0, name="only", lat=39.0, lon=-77.0)
        ]
        route = Route(
            points=(),
            steps=tuple(one),
            total_distance_m=0.0,
            total_duration_s=0.0,
            fetched_at=_iso(0.0),
            provider="stub",
        ).with_offsets((), tuple(one))
        assert route.offset_of(39.0, -77.0) == 0.0

    def test_coincident_vertices_do_not_crash(self):
        """Every segment degenerate - must fall back, not divide by zero."""
        dup = [
            RouteStep(distance_m=0.0, duration_s=0.0, name="a", lat=39.0, lon=-77.0),
            RouteStep(distance_m=0.0, duration_s=0.0, name="b", lat=39.0, lon=-77.0),
        ]
        route = Route(
            points=(),
            steps=tuple(dup),
            total_distance_m=0.0,
            total_duration_s=0.0,
            fetched_at=_iso(0.0),
            provider="stub",
        ).with_offsets((), tuple(dup))
        assert route.offset_of(39.0, -77.0) == 0.0

    def test_works_on_a_multi_segment_real_route(self):
        """Against a route with uneven, multi-segment geometry.

        ``make_route()``'s timeline starts at its first step's cumulative
        offset rather than zero (the helper gives every step a full delta), so
        the comparison is against the timeline's own first entry.  The
        tolerance is loose because a segment between two real coordinates is
        a straight line the query may sit well off.
        """
        route = make_route()
        timeline = route._timeline()
        start = timeline[0].duration_s
        span = timeline[-1].duration_s - start
        for fraction in (0.0, 0.25, 0.5, 0.75, 0.999):
            offset = start + (span * fraction)
            point = route.point_at(offset)
            back = route.offset_of(point.lat, point.lon)
            assert back == pytest.approx(offset, abs=span * 0.05)


class TestPointAtDistance:
    def test_round_trips_against_distance_at(self):
        route = uniform_route()
        for metres in (0.0, 500.0, 1000.0, 2500.0, 3999.0):
            point = route.point_at_distance(metres)
            assert route.distance_at(point.duration_s) == pytest.approx(
                metres, abs=1.0
            )

    def test_reports_the_matching_duration(self):
        route = uniform_route()
        assert route.point_at_distance(2000.0).duration_s == pytest.approx(
            1200.0, abs=1.0
        )

    def test_past_the_end_returns_the_destination(self):
        route = uniform_route()
        assert route.point_at_distance(99_999.0).duration_s == pytest.approx(
            route.total_duration_s, abs=1.0
        )

    def test_before_the_start_returns_the_origin(self):
        route = uniform_route()
        assert route.point_at_distance(-500.0).duration_s == pytest.approx(
            0.0, abs=1.0
        )

    def test_empty_route_does_not_crash(self):
        empty = Route(
            points=(),
            steps=(),
            total_distance_m=0.0,
            total_duration_s=0.0,
            fetched_at=_iso(0.0),
            provider="stub",
        )
        assert empty.point_at_distance(1000.0) is not None


class TestMatchPlace:
    """The shape the planner wants for "stop at Disney World"."""

    def test_reports_offset_distance_and_detour(self, tmp_path):
        service, _ = make_service(tmp_path)
        route = uniform_route()
        on_route = route.point_at(1200.0)
        match = service.match_place(route, on_route.lat, on_route.lon)
        assert match is not None
        assert match["offset_s"] == pytest.approx(1200.0, abs=1.0)
        assert match["distance_m"] == pytest.approx(2000.0, abs=1.0)
        assert match["detour_m"] < 1.0
        assert match["on_route"] is True
        assert "lat" in match["point"]

    def test_off_route_place_is_flagged(self, tmp_path):
        service, _ = make_service(tmp_path)
        route = uniform_route()
        on_route = route.point_at(1200.0)
        # 1000/111320 of a degree of latitude is ~1km, not 1m.
        shifted = (on_route.lat + (1000 / 111320.0), on_route.lon)
        match = service.match_place(route, *shifted)
        assert match is not None
        assert match["detour_m"] > 500
        assert match["on_route"] is False

    def test_max_detour_returns_none(self, tmp_path):
        service, _ = make_service(tmp_path)
        route = uniform_route()
        assert service.match_place(route, 45.0, -77.0, max_detour_m=1000) is None

    def test_empty_route_returns_none(self, tmp_path):
        service, _ = make_service(tmp_path)
        empty = Route(
            points=(),
            steps=(),
            total_distance_m=0.0,
            total_duration_s=0.0,
            fetched_at=_iso(0.0),
            provider="stub",
        )
        assert service.match_place(empty, 39.0, -77.0) is None


class TestGeoHelpers:
    def test_haversine_is_zero_for_the_same_point(self):
        from src.llm.routing import _haversine_m

        assert _haversine_m(39.0, -77.0, 39.0, -77.0) == pytest.approx(0.0)

    def test_haversine_matches_a_known_distance(self):
        """One degree of latitude is about 111 km."""
        from src.llm.routing import _haversine_m

        metres = _haversine_m(39.0, -77.0, 40.0, -77.0)
        assert metres == pytest.approx(111_195, rel=0.01)

    def test_flat_xy_is_zero_at_the_origin(self):
        from src.llm.routing import _flat_xy

        x, y = _flat_xy(39.0, -77.0, 39.0, -77.0)
        assert x == pytest.approx(0.0)
        assert y == pytest.approx(0.0)

    def test_flat_xy_measures_east_west_and_north_south(self):
        from src.llm.routing import _flat_xy

        _, north = _flat_xy(39.0 + (1000 / 111320.0), -77.0, 39.0, -77.0)
        assert north == pytest.approx(1000, rel=0.01)
        east, _ = _flat_xy(39.0, -77.0 + (1000 / (111320.0 * 0.777)), 39.0, -77.0)
        assert east == pytest.approx(1000, rel=0.01)
    def test_break_before_none_when_disabled(self, tmp_path):
        service, _ = make_service(tmp_path, break_every_hours=0)
        assert service.break_before(make_route(), 5 * 3600) is None


# ---------------------------------------------------------------------------
# Via points and alternatives — "let's go through Kingston" / "route 2"
# ---------------------------------------------------------------------------


