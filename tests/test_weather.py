"""Offline tests for the weather skill.

The provider is stubbed, so no test touches the network.  The cases mirror
``docs/CURRENCY-WEATHER-SKILLS.md`` §15, with particular attention to the
guards that prevent silently wrong answers:

* the ``0.0/0.0`` null-island rejection in home-location resolution;
* the cache **alias** that stops a repeat question re-geocoding;
* ``memory.json`` staying read-only during a trip query.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.llm.weather import (
    CurrentConditions,
    DailyPoint,
    Forecast,
    HourlyPoint,
    OpenMeteoProvider,
    WeatherError,
    WeatherService,
    _CACHE_VERSION,
    _normalise_key,
    describe_code,
)


def _iso(hours_ago: float = 0.0) -> str:
    return (
        datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    ).isoformat()


def make_forecast(
    location: str = "Whitby, Canada", hours_ago: float = 0.0
) -> Forecast:
    """A representative forecast: 48 hourly points, 7 daily points."""
    stamp = _iso(hours_ago)
    return Forecast(
        location=location,
        latitude=43.878,
        longitude=-78.946,
        timezone="America/Toronto",
        current=CurrentConditions(
            time="2026-09-29T14:00",
            temperature=14.8,
            apparent_temperature=14.9,
            weather_code=0,
            description="Clear sky",
            wind_speed=5.6,
            wind_direction=117.0,
            precipitation=0.0,
            humidity=87.0,
            is_day=True,
        ),
        hourly=[
            HourlyPoint(
                time=f"2026-09-29T{h:02d}:00", temperature=14.0,
                weather_code=3, description="Overcast",
                precipitation_probability=20, precipitation=0.0, is_day=True,
            )
            for h in range(24)
        ],
        daily=[
            DailyPoint(
                date=f"2026-09-{29 + i:02d}", weather_code=61,
                description="Slight rain", temp_max=19.0, temp_min=9.0,
                sunrise="2026-09-29T07:12", sunset="2026-09-29T19:30",
                precipitation_probability_max=60, wind_speed_max=22.0,
            )
            for i in range(7)
        ],
        fetched_at=stamp,
        fetched_current=stamp,
        fetched_hourly=stamp,
        fetched_daily=stamp,
    )


class StubProvider:
    """Stands in for OpenMeteoProvider — no network, fully deterministic."""

    def __init__(self, forecast: Forecast | None = None, error: Exception | None = None):
        self.forecast = forecast
        self.error = error
        self.geocode_calls: list[str] = []
        self.fetch_calls = 0

    def geocode(self, query: str, *, timeout: int):
        self.geocode_calls.append(query)
        if self.error is not None:
            raise self.error
        return 43.878, -78.946, f"{query}, Canada"

    def fetch(self, lat, lon, *, display_name, timeout, days=7,
              temperature_unit="celsius"):
        self.fetch_calls += 1
        if self.error is not None:
            raise self.error
        return self.forecast or make_forecast(display_name)


class Config:
    """Minimal stand-in for ``WeatherConfig``."""

    def __init__(self, path: Path, **kw):
        self.data_file = str(path)
        self.base_url = kw.get("base_url", "https://api.open-meteo.com/v1")
        self.geocode_url = kw.get(
            "geocode_url", "https://geocoding-api.open-meteo.com/v1"
        )
        self.temperature_unit = kw.get("unit", "celsius")
        self.current_ttl_hours = kw.get("current_ttl", 1)
        self.hourly_ttl_hours = kw.get("hourly_ttl", 3)
        self.daily_ttl_hours = kw.get("daily_ttl", 12)
        self.forecast_days = kw.get("days", 7)
        self.timeout = kw.get("timeout", 5)
        self.home_location = kw.get("home", "")
        self.fallback_country = kw.get("country", "")


def make_service(tmp_path: Path, **kw) -> tuple[WeatherService, StubProvider]:
    service = WeatherService(Config(tmp_path / "weather.json", **kw))
    stub = StubProvider()
    service._provider = stub
    return service, stub


# ---------------------------------------------------------------------------
# WMO codes
# ---------------------------------------------------------------------------


class TestWmoCodes:
    @pytest.mark.parametrize("code,expected", [
        (0, "Clear sky"),
        (3, "Overcast"),
        (45, "Fog"),
        (61, "Slight rain"),
        (95, "Thunderstorm"),
    ])
    def test_known_codes(self, code, expected):
        assert describe_code(code) == expected

    @pytest.mark.parametrize("bad", [None, "x", 999, -1, []])
    def test_unknown_codes_do_not_raise(self, bad):
        """A missing description must not cost the caller the forecast."""
        assert describe_code(bad) == "Unknown conditions"


# ---------------------------------------------------------------------------
# Location resolution
# ---------------------------------------------------------------------------


class TestLocationResolution:
    def test_explicit_location_geocodes(self, tmp_path):
        service, stub = make_service(tmp_path)
        service.get("Reykjavik, IS", scope="current")
        assert stub.geocode_calls == ["Reykjavik, IS"]

    def test_config_home_location_wins(self, tmp_path):
        service, stub = make_service(tmp_path, home="Ottawa, ON")
        service.get(scope="current")
        assert stub.geocode_calls == ["Ottawa, ON"]

    def test_valid_memory_coords_skip_geocoding(self, tmp_path):
        """Real coordinates are used directly — a full address is ambiguous."""
        service, stub = make_service(tmp_path)
        memory = {
            "text": "405 Dundas St W, Whitby, ON, Canada ",
            "latitude": 43.878, "longitude": -78.946, "postal_code": "L1N 6A1",
        }
        result = service.get(scope="current", memory=lambda: memory)
        assert result["location"] == "405 Dundas St W, Whitby, ON, Canada"
        assert stub.geocode_calls == []

    def test_null_island_coords_are_rejected(self, tmp_path):
        """0.0/0.0 is the Gulf of Guinea, not a home."""
        service, stub = make_service(tmp_path, country="CA")
        memory = {"text": "", "latitude": 0.0, "longitude": 0.0}
        result = service.get(scope="current", memory=lambda: memory)
        # Falls through to fallback_country rather than using 0.0/0.0.
        assert stub.geocode_calls == ["CA"]
        assert "Canada" in result["location"]

    def test_memory_text_only_is_geocoded(self, tmp_path):
        service, stub = make_service(tmp_path)
        memory = {"text": "Whitby, ON", "latitude": 0.0, "longitude": 0.0}
        service.get(scope="current", memory=lambda: memory)
        assert stub.geocode_calls == ["Whitby, ON"]

    def test_nothing_configured_raises(self, tmp_path):
        service, _ = make_service(tmp_path)
        with pytest.raises(WeatherError, match="home location"):
            service.get(scope="current", memory=lambda: None)

    def test_empty_location_raises(self, tmp_path):
        service, _ = make_service(tmp_path)
        with pytest.raises(WeatherError):
            service.resolve_home(memory=lambda: {"text": "   "})


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------


class TestCaching:
    def test_repeat_query_hits_cache(self, tmp_path):
        service, stub = make_service(tmp_path)
        first = service.get("Whitby, ON, Canada", scope="current")
        second = service.get("Whitby, ON, Canada", scope="current")

        assert first["cached"] is False
        assert second["cached"] is True
        assert stub.fetch_calls == 1

    def test_alias_prevents_re_geocoding(self, tmp_path):
        """Geocoding rewrites 'Whitby, ON, Canada' to 'Whitby, Canada'.

        Without an alias the entry is filed under a key the next identical
        request never looks up, so every repeat re-geocodes AND re-fetches.
        """
        service, stub = make_service(tmp_path)
        service.get("Whitby, ON, Canada", scope="current")
        service.get("Whitby, ON, Canada", scope="current")

        assert len(stub.geocode_calls) == 1
        assert stub.fetch_calls == 1

    @pytest.mark.parametrize("variant", [
        "  whitby,  on, canada  ",   # case + padding + doubled space
        "Whitby, ON, Canada",
    ])
    def test_normalisation_collapses_variants(self, tmp_path, variant):
        service, stub = make_service(tmp_path)
        service.get("Whitby, ON, Canada", scope="current")
        again = service.get(variant, scope="current")
        assert again["cached"] is True
        assert stub.fetch_calls == 1

    def test_key_normalisation(self):
        assert _normalise_key("  New   York ") == "new york"
        assert _normalise_key("Lisbon") == "lisbon"

    def test_expired_cache_refetches(self, tmp_path):
        cache = tmp_path / "weather.json"
        cache.write_text(json.dumps({
            "version": _CACHE_VERSION,
            "entries": {"lisbon": make_forecast("Lisbon", hours_ago=20).to_dict()},
        }), encoding="utf-8")

        service, stub = make_service(tmp_path)
        result = service.get("Lisbon", scope="current")
        assert result["cached"] is False
        assert stub.fetch_calls == 1

    def test_stale_served_when_refresh_fails(self, tmp_path):
        cache = tmp_path / "weather.json"
        cache.write_text(json.dumps({
            "version": _CACHE_VERSION,
            "entries": {"lisbon": make_forecast("Lisbon", hours_ago=20).to_dict()},
        }), encoding="utf-8")

        service, _ = make_service(tmp_path)
        service._provider = StubProvider(error=WeatherError("network down"))
        result = service.get("Lisbon", scope="current")

        assert result["stale"] is True
        assert result["cached"] is True
        assert result["age_hours"] > 12

    def test_no_cache_and_failure_raises(self, tmp_path):
        service, _ = make_service(tmp_path)
        service._provider = StubProvider(error=WeatherError("network down"))
        with pytest.raises(WeatherError, match="network down"):
            service.get("Lisbon", scope="current")

    def test_corrupt_cache_refetches(self, tmp_path):
        cache = tmp_path / "weather.json"
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text("{ not json", encoding="utf-8")

        service, stub = make_service(tmp_path)
        result = service.get("Lisbon", scope="current")
        assert result["cached"] is False
        assert stub.fetch_calls == 1

    @pytest.mark.parametrize("entry", [
        {}, {"location": ""}, {"location": "x"},
        {"location": "x", "current": {}},
        {"location": "x", "current": {}, "hourly": [], "daily": []},
    ])
    def test_malformed_entries_treated_as_miss(self, tmp_path, entry):
        cache = tmp_path / "weather.json"
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({
            "version": _CACHE_VERSION, "entries": {"lisbon": entry},
        }), encoding="utf-8")

        service, stub = make_service(tmp_path)
        assert service.get("Lisbon", scope="current")["cached"] is False
        assert stub.fetch_calls == 1


# ---------------------------------------------------------------------------
# Scopes and per-scope ages
# ---------------------------------------------------------------------------


class TestScopes:
    def test_scope_trims_the_payload(self, tmp_path):
        service, _ = make_service(tmp_path)
        service.get("Whitby", scope="current")
        service.get("Whitby", scope="hourly")
        service.get("Whitby", scope="daily")

        current = service.get("Whitby", scope="current")
        hourly = service.get("Whitby", scope="hourly")
        daily = service.get("Whitby", scope="daily")

        assert "current" in current and "hourly" not in current
        assert "hourly" in hourly and "current" not in hourly
        assert "daily" in daily and "hourly" not in daily

    def test_unknown_scope_falls_back_to_full(self, tmp_path):
        service, _ = make_service(tmp_path)
        result = service.get("Whitby", scope="nonsense")
        assert result["scope"] == "full"
        assert "current" in result and "daily" in result

    def test_scope_ages_reported_per_scope(self, tmp_path):
        service, _ = make_service(tmp_path)
        result = service.get("Whitby", scope="full")
        assert set(result["scope_age_hours"]) == {"current", "hourly", "daily"}

    def test_bundle_age_uses_the_oldest_scope(self, tmp_path):
        """A bundle is only as fresh as its least-fresh part."""
        forecast = make_forecast("Whitby")
        mixed = Forecast(
            **{**forecast.__dict__,
               "fetched_current": _iso(0.1),
               "fetched_hourly": _iso(1.0),
               "fetched_daily": _iso(9.0)}
        )
        assert mixed.scope_age_hours("current") < mixed.scope_age_hours("daily")
        assert mixed.age_hours() == pytest.approx(9.0, abs=0.1)

    def test_shortest_ttl_schedules_the_refetch(self, tmp_path):
        cache = tmp_path / "weather.json"
        # 2 hours old: past current_ttl(1), inside daily_ttl(12).
        cache.write_text(json.dumps({
            "version": _CACHE_VERSION,
            "entries": {"lisbon": make_forecast("Lisbon", hours_ago=2).to_dict()},
        }), encoding="utf-8")

        service, stub = make_service(tmp_path, current_ttl=1, daily_ttl=12)
        service.get("Lisbon", scope="current")
        assert stub.fetch_calls == 1


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


class TestSerialisation:
    def test_round_trip(self):
        original = make_forecast()
        restored = Forecast.from_dict(original.to_dict())
        assert restored.location == original.location
        assert restored.current.temperature == original.current.temperature
        assert len(restored.hourly) == len(original.hourly)
        assert len(restored.daily) == len(original.daily)

    def test_legacy_entry_without_scope_stamps(self):
        data = make_forecast().to_dict()
        for key in ("fetched_current", "fetched_hourly", "fetched_daily"):
            data.pop(key)
        restored = Forecast.from_dict(data)
        assert restored.scope_age_hours("daily") == pytest.approx(
            restored.age_hours(), abs=0.01
        )


# ---------------------------------------------------------------------------
# Provider payload parsing
# ---------------------------------------------------------------------------


class TestProviderParsing:
    def test_hourly_is_capped_at_48(self):
        block = {
            "time": [f"2026-09-29T{h:02d}:00" for h in range(24)] * 10,
            "temperature_2m": [10.0] * 240,
            "weather_code": [0] * 240,
            "precipitation_probability": [0] * 240,
            "precipitation": [0.0] * 240,
            "is_day": [1] * 240,
        }
        points = OpenMeteoProvider._parse_hourly(block)
        assert len(points) == 48

    def test_short_arrays_do_not_raise(self):
        """A missing column must not abort a usable forecast."""
        block = {"time": ["2026-09-29T00:00", "2026-09-29T01:00"]}
        points = OpenMeteoProvider._parse_hourly(block)
        assert len(points) == 2
        assert points[0].description == "Unknown conditions"

    def test_null_values_fall_back(self):
        block = {
            "time": ["2026-09-29T00:00"],
            "temperature_2m": [None],
            "precipitation_probability": [None],
            "weather_code": [None],
        }
        point = OpenMeteoProvider._parse_hourly(block)[0]
        assert point.temperature == 0.0
        assert point.precipitation_probability == 0

    def test_empty_block_yields_nothing(self):
        assert OpenMeteoProvider._parse_hourly({}) == []
        assert OpenMeteoProvider._parse_daily({}) == []


# ---------------------------------------------------------------------------
# memory.json must never be written
# ---------------------------------------------------------------------------


class TestMemoryIsReadOnly:
    def test_trip_query_does_not_overwrite_home(self, tmp_path):
        """Regression: planning a trip must not move the user's home."""
        memory_file = tmp_path / "memory.json"
        original = {
            "user_location": {
                "text": "Whitby, ON, Canada",
                "latitude": 43.878, "longitude": -78.946,
            }
        }
        memory_file.write_text(json.dumps(original), encoding="utf-8")
        before = memory_file.read_text(encoding="utf-8")

        service, _ = make_service(tmp_path)
        service.get("Lisbon, PT", scope="daily")     # the "trip"

        assert memory_file.read_text(encoding="utf-8") == before
        assert json.loads(memory_file.read_text(encoding="utf-8"))[
            "user_location"
        ]["text"] == "Whitby, ON, Canada"
