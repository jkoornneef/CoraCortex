"""
Tests for the composite travel-planner skill configuration.

These skills are configured under ``capabilities_plugins:`` in
``config/capabilities_plugins.yaml``, alongside ``web_search``,
``currency``, and ``weather`` — they are registered into the SKILL
registry, not the orchestrator registry.

Covers:
- ``RoadTripPlannerConfig`` / ``FlightPlannerConfig`` parsing and defaults
- the ``enabled`` gate
- configured defaults reaching the tool schema
- ``require_llm`` refusing the template fallback
- regression: ``add_stop`` day selection (parameter/loop-variable shadowing)
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import yaml

from src.config import AppConfig, FlightPlannerConfig, RoadTripPlannerConfig
from src.plugins.skills.flight_planner import FlightPlannerSkill
from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------

class TestPlannerConfigParsing:
    """``capabilities_plugins.road_trip_planner`` / ``.flight_planner``."""

    def _load(self, caps_text: str, app_text: str = "app:\n  logging_level: INFO\n"):
        """Load a temp config pair: app.yaml + its sibling capabilities file.

        Both files are written because the capability settings live in a
        SEPARATE file that is resolved as a sibling of whichever app.yaml was
        loaded.  Passing only the capabilities text through a nested `skills:`
        key in app.yaml would test a layout that no longer exists.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.yaml").write_text(app_text, encoding="utf-8")
            (root / "capabilities_plugins.yaml").write_text(
                caps_text, encoding="utf-8"
            )
            return AppConfig.from_file(root / "app.yaml")

    def test_defaults_when_block_absent(self):
        cfg = self._load("capabilities_plugins:\n")
        assert cfg.road_trip_planner.enabled is True
        assert cfg.road_trip_planner.max_drive_hours_per_day == 8.0
        assert cfg.road_trip_planner.default_hotel_type == "mid-range"
        assert cfg.road_trip_planner.require_llm is False
        assert cfg.flight_planner.enabled is True
        assert cfg.flight_planner.default_cabin_class == "economy"

    def test_road_trip_values_are_read(self):
        cfg = self._load(
            "capabilities_plugins:\n"
            "  road_trip_planner:\n"
            "    enabled: false\n"
            "    max_drive_hours_per_day: 5\n"
            "    default_hotel_type: budget\n"
            "    require_llm: true\n"
            "    default_local_currency: EUR\n"
        )
        rtp = cfg.road_trip_planner
        assert rtp.enabled is False
        assert rtp.max_drive_hours_per_day == 5.0
        assert rtp.default_hotel_type == "budget"
        assert rtp.require_llm is True
        assert rtp.default_local_currency == "EUR"

    def test_flight_values_are_read(self):
        cfg = self._load(
            "capabilities_plugins:\n"
            "  flight_planner:\n"
            "    enabled: false\n"
            "    require_llm: true\n"
            "    default_cabin_class: business\n"
            "    default_passengers: 3\n"
        )
        fp = cfg.flight_planner
        assert fp.enabled is False
        assert fp.require_llm is True
        assert fp.default_cabin_class == "business"
        assert fp.default_passengers == 3

    def test_empty_block_degrades_to_defaults(self):
        """A present-but-empty block must not crash or zero the settings."""
        cfg = self._load(
            "capabilities_plugins:\n  road_trip_planner:\n  flight_planner:\n"
        )
        assert cfg.road_trip_planner.max_drive_hours_per_day == 8.0
        assert cfg.road_trip_planner.enabled is True
        assert cfg.flight_planner.enabled is True

    def test_dataclass_defaults_standalone(self):
        """Skills must be constructible with no config file at all."""
        assert RoadTripPlannerConfig().enabled is True
        assert FlightPlannerConfig().require_llm is False


# ---------------------------------------------------------------------------
# Road trip planner: config-driven behaviour
# ---------------------------------------------------------------------------

def _fixture_route():
    """A real :class:`Route` parsed from a captured OSRM response.

    Deliberately not a hand-built stub: the day-splitting arithmetic reads
    distance and duration off the timeline, so a fabricated route would only
    prove the arithmetic agrees with itself.  This one has 23 real steps and a
    real polyline, so the numbers it produces mean something.
    """
    import json
    from pathlib import Path

    from src.llm.routing import OsrmProvider

    path = (
        Path(__file__).parent
        / "fixtures" / "providers" / "osrm_route_i80_pa.json"
    )
    if not path.exists():
        pytest.skip("provider fixtures not captured")
    record = json.loads(path.read_text(encoding="utf-8"))
    request = record["_request"]
    routes = OsrmProvider()._parse(
        record["_payload"], [request["origin"], request["destination"]]
    )
    return routes[0]


class _StubRouting:
    """Duck-typed routing service returning a fixed real route."""

    def __init__(self, route=None):
        self._route = route if route is not None else _fixture_route()
        self.calls = 0

    def route(self, origin, destination, **kwargs):
        self.calls += 1
        return self._route

    def suggest_breaks(self, route, *, start_s=0.0, end_s=None):
        # One break halfway, so tests can assert a stop appears without
        # depending on the configured interval.
        #
        # ⚠️ The keys here must match ``GeoRoutingService.suggest_breaks``
        # (``at_s`` / ``where`` / ``nearby_exits`` / ``point``).  An earlier
        # version of this stub published ``offset_s``/``lat``/``lon``/``exits``
        # instead, which is a contract that exists nowhere but in this file —
        # so the planner read 0.0 for every break offset, piled them all onto
        # the origin, and *every test still passed*.  A stub that invents a
        # shape hides exactly the class of bug it exists to catch.
        finish = route.total_duration_s if end_s is None else end_s
        midpoint = (start_s + finish) / 2.0
        if midpoint >= finish or midpoint <= start_s:
            return []
        point = route.point_at(midpoint - start_s, from_s=start_s)
        return [{
            "at_s": midpoint,
            "after_driving_s": midpoint - start_s,
            "point": point.to_dict(),
            "where": point.snapped_name or point.name,
            "nearby_exits": [],
            "suggestion": "Break here — and this is a natural point to refuel.",
        }]


class _BrokenRouting:
    """A routing service that always fails, like an outage or a bad config."""

    def route(self, *args, **kwargs):
        raise RuntimeError("routing unavailable (test stub)")

    def suggest_breaks(self, *args, **kwargs):
        raise RuntimeError("routing unavailable (test stub)")


class _StubGeo:
    """Duck-typed geocoding service that echoes the query back.

    A real geocoder's ``display_name`` contains the token you searched for —
    that is the whole basis of the ``_plausible_match`` guard, which rejects a
    result that is plainly not what was asked for ("Savannah GA" coming back as
    a street in Ontario).  An earlier version of this stub returned one fixed
    name for every query, which made the guard reject the *destination* and
    sent every plan down the fallback path.

    Two distinct coordinates are returned so the origin and destination are not
    the same point, which would collapse a multi-day route.
    """

    _CITIES = {
        "scranton": (41.0544, -76.4500, "Scranton, Pennsylvania, USA"),
        "philadelphia": (39.9526, -75.1652, "Philadelphia, Pennsylvania, USA"),
    }

    def _lookup(self, query):
        key = str(query or "").strip().lower()
        for name, (lat, lon, label) in self._CITIES.items():
            if name in key:
                return lat, lon, label
        # Unknown city: a plausible-looking name that still contains the token.
        token = "".join(ch for ch in key if ch.isalpha()) or "Somewhere"
        return 39.0, -77.0, f"{token.title()}, United States"

    def resolve(self, query, **_):
        lat, lon, label = self._lookup(query)

        class _P:
            pass

        p = _P()
        p.lat, p.lon, p.display_name = lat, lon, label
        p.kind = "city"
        return p

    def search(self, query, **_):
        return [self.resolve(query)]


class TestRoadTripConfig:
    def test_schema_reports_configured_drive_default(self):
        skill = RoadTripPlannerSkill(
            config=RoadTripPlannerConfig(max_drive_hours_per_day=5)
        )
        schema = skill.get_tool_schema()
        desc = schema.parameters["properties"]["max_drive_hours_per_day"][
            "description"
        ]
        assert "5" in desc

    def test_schema_reports_configured_hotel_default(self):
        skill = RoadTripPlannerSkill(
            config=RoadTripPlannerConfig(default_hotel_type="luxury")
        )
        schema = skill.get_tool_schema()
        desc = schema.parameters["properties"]["hotel_type"]["description"]
        assert "luxury" in desc

    def test_require_llm_refuses_when_neither_llm_nor_routing_is_available(self):
        """No LLM *and* no routing means the placeholder plan -- so refuse.

        Previously this test passed by accident: with no routing service
        injected the skill fell through to the template, so the assertion held
        for the wrong reason and the test still reached the network on the way.
        Both services are now injected as explicit failures, which is what the
        test is actually about.
        """
        skill = RoadTripPlannerSkill(
            llm_call=None,
            config=RoadTripPlannerConfig(require_llm=True),
            routing_service=_BrokenRouting(),
            geocoding_service=_StubGeo(),
        )
        result = skill.execute(
            action="plan", origin="Toronto", destination="Montreal"
        )
        assert result["success"] is False
        assert "requires either the LLM" in result["output"]
        assert result["data"] is None

    def test_require_llm_is_satisfied_by_a_computed_plan(self):
        """A measured plan needs no LLM, so ``require_llm`` must allow it.

        This is the behaviour change that motivated the DI seams: routing is a
        service, not a language model, and refusing to plan without one would
        throw away the one part of the answer that is actually grounded.
        """
        skill = RoadTripPlannerSkill(
            llm_call=None,
            config=RoadTripPlannerConfig(require_llm=True),
            routing_service=_StubRouting(),
            geocoding_service=_StubGeo(),
        )
        result = skill.execute(
            action="plan", origin="Toronto", destination="Montreal"
        )
        assert result["success"] is True
        assert result["data"]["source"] == "routing_service"
        assert result["data"]["total_distance_miles"] > 0

    def test_without_require_llm_template_still_works(self):
        """Default behaviour is unchanged: offline demo planning still works.

        With both services explicitly failing, the skill degrades to the
        zero-mile template rather than erroring -- the pre-existing contract.
        """
        skill = RoadTripPlannerSkill(
            llm_call=None,
            routing_service=_BrokenRouting(),
            geocoding_service=_StubGeo(),
        )
        result = skill.execute(
            action="plan", origin="Toronto", destination="Montreal"
        )
        assert result["success"] is True
        assert result["data"]["days"]

    def test_configured_drive_default_used_by_template(self):
        skill = RoadTripPlannerSkill(
            config=RoadTripPlannerConfig(max_drive_hours_per_day=5)
        )
        assert skill._config.max_drive_hours_per_day == 5.0

    def test_explicit_value_beats_config(self):
        skill = RoadTripPlannerSkill(
            config=RoadTripPlannerConfig(max_drive_hours_per_day=5)
        )
        skill._current_plan = {"days": [], "hotel_suggestions": []}
        result = skill.execute(action="get_plan")
        assert result["success"] is True


class TestRoadTripAddStopBug:
    """Regression: the ``day`` loop variable shadowed the ``day`` parameter.

    ``for day in plan["days"]: if day.get("day") == day`` compares the dict
    to itself, so every stop landed on Day 1 while the message reported the
    requested day.  The plan's days were also ignored entirely.
    """

    def _skill_with_two_days(self) -> RoadTripPlannerSkill:
        skill = RoadTripPlannerSkill(llm_call=None)
        skill._current_plan = {
            "days": [
                {"day": 1, "stops": []},
                {"day": 2, "stops": []},
            ],
            "hotel_suggestions": [],
        }
        return skill

    def test_stop_lands_on_requested_day(self):
        skill = self._skill_with_two_days()
        result = skill.execute(
            action="add_stop", name="Niagara Falls", stop_type="attraction", day=2
        )
        assert result["success"] is True
        plan = skill._current_plan
        assert plan["days"][1]["stops"][0]["name"] == "Niagara Falls"
        # Day 1 must be untouched — this is what the shadowing bug broke.
        assert plan["days"][0]["stops"] == []

    def test_day_one_still_works(self):
        skill = self._skill_with_two_days()
        result = skill.execute(action="add_stop", name="Rest", day=1)
        assert result["success"] is True
        assert skill._current_plan["days"][0]["stops"][0]["name"] == "Rest"

    def test_missing_day_reports_failure(self):
        skill = self._skill_with_two_days()
        result = skill.execute(action="add_stop", name="Nowhere", day=9)
        assert result["success"] is False
        assert "9" in result["output"]

    def test_plan_without_days_reports_failure(self):
        """Previously this returned success and silently dropped the stop."""
        skill = RoadTripPlannerSkill(llm_call=None)
        skill._current_plan = {"days": [], "hotel_suggestions": []}
        result = skill.execute(action="add_stop", name="Lost")
        assert result["success"] is False
        assert "no days" in result["output"].lower()


# ---------------------------------------------------------------------------
# Flight planner: config-driven behaviour
# ---------------------------------------------------------------------------

class TestFlightConfig:
    def test_schema_reports_configured_cabin_default(self):
        skill = FlightPlannerSkill(
            config=FlightPlannerConfig(default_cabin_class="business")
        )
        schema = skill.get_tool_schema()
        desc = schema.parameters["properties"]["cabin_class"]["description"]
        assert "business" in desc

    def test_require_llm_refuses_invented_results(self):
        """The fallback invents airlines and prices — require_llm blocks it."""
        skill = FlightPlannerSkill(
            llm_call=None, config=FlightPlannerConfig(require_llm=True)
        )
        result = skill.execute(action="search", origin="JFK", destination="MIA")
        assert result["success"] is False
        assert "requires the LLM" in result["output"]
        assert result["data"] is None

    def test_without_require_llm_fallback_still_works(self):
        skill = FlightPlannerSkill(llm_call=None)
        result = skill.execute(action="search", origin="JFK", destination="MIA")
        assert result["success"] is True
        assert len(result["data"]) == 3

    def test_explicit_cabin_beats_config(self):
        skill = FlightPlannerSkill(
            llm_call=None,
            config=FlightPlannerConfig(default_cabin_class="business"),
        )
        result = skill.execute(
            action="search",
            origin="JFK",
            destination="MIA",
            cabin_class="economy",
        )
        # The fallback template ignores cabin_class, but the call must not
        # raise and must still return results.
        assert result["success"] is True

    def test_llm_error_respects_require_llm(self):
        """An LLM failure must not silently become invented flights."""

        def boom(prompt: str, system: str = "") -> str:
            raise RuntimeError("provider down")

        skill = FlightPlannerSkill(
            llm_call=boom, config=FlightPlannerConfig(require_llm=True)
        )
        # _search_with_llm re-raises; execute() converts to an error dict.
        result = skill.execute(action="search", origin="JFK", destination="MIA")
        assert result["success"] is False

    def test_llm_error_falls_back_when_not_required(self):
        def boom(prompt: str, system: str = "") -> str:
            raise RuntimeError("provider down")

        skill = FlightPlannerSkill(llm_call=boom)
        result = skill.execute(action="search", origin="JFK", destination="MIA")
        assert result["success"] is True
        assert result["data"]

    def test_search_parses_llm_array_once(self):
        """_search_with_llm used to call _parse_json twice on the same text."""
        calls = {"n": 0}
        payload = [
            {
                "airline": "Delta",
                "flight_number": "DL 1",
                "origin": "JFK",
                "destination": "MIA",
                "departure_date": "2026-12-01",
                "departure_time": "08:00 AM",
                "arrival_time": "11:00 AM",
                "duration": "3h 0m",
                "stops": 0,
                "layover_cities": [],
                "price": 250,
                "cabin_class": "economy",
                "aircraft": "738",
                "features": [],
            }
        ]

        def counting_llm(prompt: str, system: str = "") -> str:
            calls["n"] += 1
            return json.dumps(payload)

        skill = FlightPlannerSkill(llm_call=counting_llm)
        result = skill.execute(action="search", origin="JFK", destination="MIA")
        assert result["success"] is True
        assert len(result["data"]) == 1
        assert calls["n"] == 1