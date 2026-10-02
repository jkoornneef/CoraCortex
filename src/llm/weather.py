"""Weather forecasts with per-scope caching and location resolution.

Backs the ``get_weather`` agent tool and doubles as the public API for
plugins, orchestrators, and the web API — the same split as
:mod:`src.llm.currency`.

Why this exists
---------------
"Will it rain tomorrow?" and "what should I pack for Lisbon?" are questions
the model cannot answer, and left alone it will confabulate a plausible
forecast.  CoraCortex already plans trips (:mod:`road_trip_planner`), and a
flight tomorrow wants weather at **both** ends of the journey.

One request, not three
----------------------
Open-Meteo's ``current=``, ``hourly=`` and ``daily=`` are parameters on the
*same* endpoint, and the JSON response carries all three together.  So a
single call yields current conditions, the next 48 hours, and a 7-day
outlook.

That fact shapes the cache.  A naive split-TTL implementation would be
theatrical: with one bundle the *shortest* TTL governs the refetch and the
other two are decorative.  Instead this module stores one bundle with three
timestamps and reports a **per-scope age**, so a caller can honestly say
"the 7-day outlook is from this morning" while the current reading is
minutes old.  See ``docs/CURRENCY-WEATHER-SKILLS.md`` §7.2.

WMO codes
---------
The API returns numeric weather codes and explicitly documents that the
client must map them.  We do, so the model receives English text rather than
an integer it would have to interpret (and would probably get wrong).

Home location
-------------
Resolution walks config → memory → locale, and **validates** each step.
A live ``memory.json`` can legitimately hold ``latitude: 0.0`` with empty
``text`` — coordinates of null island in the Gulf of Guinea.  Accepting
those would silently return nonsense for the bare "what's the weather?"
question, so they are rejected and the chain continues.

``memory.json`` is read **only**.  The LLM updates the user's home location
through the normal memory review; nothing in this module writes it.  A
caching layer that helpfully "remembers the last location queried" would
persist a trip destination as home and corrupt every later answer.

Failure policy
--------------
Identical to :mod:`src.llm.currency`: serve stale with a real age when a
refresh fails, and raise only when there is no cache to fall back on.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

logger = logging.getLogger(__name__)


class WeatherError(ValueError):
    """Raised when a forecast cannot be obtained or a location unresolvable.

    Subclasses ``ValueError`` so callers already handling ``ConversionError``
    or ``RateError`` keep working unchanged.
    """


# ---------------------------------------------------------------------------
# WMO weather interpretation codes
# ---------------------------------------------------------------------------
#
# Copied from the Open-Meteo documentation table.  Kept as data rather than
# computed, because these are published definitions, not derived values.

WMO_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Heavy thunderstorm with hail",
}

_UNKNOWN_WEATHER = "Unknown conditions"

# Cache file schema version.  Unknown versions are ignored and refetched
# rather than migrated: a refetch is one HTTPS call, and a wrong-shape
# migration is a second thing to get wrong.
_CACHE_VERSION = 1

# The three scopes a forecast is cached under.  Each carries its own age so
# one fetch can be reported honestly against three different TTLs.
SCOPES = ("current", "hourly", "daily")

# Hourly points are sliced to today + tomorrow.
HOURS_COVERED = 48


def describe_code(code: Any) -> str:
    """Map a WMO weather code to English text.

    An unknown or missing code yields a neutral phrase rather than raising —
    a missing description must not cost the caller the whole forecast, and
    "Unknown conditions" is a fair thing to show.
    """
    try:
        return WMO_CODES.get(int(code), _UNKNOWN_WEATHER)
    except (TypeError, ValueError):
        return _UNKNOWN_WEATHER


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    """Current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _age_hours(stamp: str) -> float:
    """Hours between *stamp* and now.

    Returns ``inf`` for a missing or unparseable stamp, so a corrupt
    timestamp is treated as maximally stale and therefore refetched — the
    safe direction to fail in.
    """
    if not stamp:
        return float("inf")
    try:
        parsed = datetime.fromisoformat(stamp)
    except (TypeError, ValueError):
        return float("inf")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    delta = datetime.now(timezone.utc) - parsed
    return max(0.0, delta.total_seconds() / 3600.0)


def _f(value: Any, default: float = 0.0) -> float:
    """Coerce a provider value to float, substituting *default*.

    Open-Meteo returns ``null`` for some cells (notably precipitation
    probability in regions without ensemble data), and a missing number must
    not abort a forecast that is otherwise perfectly good.
    """
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    # NaN/inf are not useful weather values.
    if result != result or result in (float("inf"), float("-inf")):
        return default
    return result


def _i(value: Any, default: int = 0) -> int:
    """Coerce a provider value to int, substituting *default*."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CurrentConditions:
    """Conditions right now."""

    time: str
    temperature: float
    apparent_temperature: float
    weather_code: int
    description: str
    wind_speed: float
    wind_direction: float
    precipitation: float
    humidity: float
    is_day: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "time": self.time,
            "temperature": self.temperature,
            "feels_like": self.apparent_temperature,
            "conditions": self.description,
            "weather_code": self.weather_code,
            "wind_speed": self.wind_speed,
            "wind_direction": self.wind_direction,
            "precipitation": self.precipitation,
            "humidity": self.humidity,
            "is_day": self.is_day,
        }


@dataclass(frozen=True)
class HourlyPoint:
    """One hour of the outlook."""

    time: str
    temperature: float
    weather_code: int
    description: str
    precipitation_probability: int
    precipitation: float
    is_day: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "time": self.time,
            "temperature": self.temperature,
            "conditions": self.description,
            "weather_code": self.weather_code,
            "precipitation_probability": self.precipitation_probability,
            "precipitation": self.precipitation,
            "is_day": self.is_day,
        }


@dataclass(frozen=True)
class DailyPoint:
    """One day of the outlook.

    ``sunrise``/``sunset`` are carried so "evening" is derivable without a
    second lookup — the day/evening split the brief asked for falls straight
    out of these two fields.
    """

    date: str
    weather_code: int
    description: str
    temp_max: float
    temp_min: float
    sunrise: str
    sunset: str
    precipitation_probability_max: int
    wind_speed_max: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "date": self.date,
            "conditions": self.description,
            "weather_code": self.weather_code,
            "temp_max": self.temp_max,
            "temp_min": self.temp_min,
            "sunrise": self.sunrise,
            "sunset": self.sunset,
            "precipitation_probability_max": self.precipitation_probability_max,
            "wind_speed_max": self.wind_speed_max,
        }


@dataclass(frozen=True)
class Forecast:
    """A full forecast for one location, with per-scope provenance.

    The three ``fetched_*`` fields are the mechanism behind option B: one
    fetch stamps all three, but each scope can be *reported* against its own
    TTL via :meth:`scope_age_hours`.
    """

    location: str
    latitude: float
    longitude: float
    timezone: str
    current: CurrentConditions
    hourly: list[HourlyPoint]
    daily: list[DailyPoint]
    fetched_at: str
    fetched_current: str
    fetched_hourly: str
    fetched_daily: str

    # -- provenance ------------------------------------------------------

    def age_hours(self) -> float:
        """Age of the whole bundle, using the oldest of the three stamps.

        The *oldest* rather than the newest, because a bundle is only as
        current as its least-fresh part — and using the newest would let a
        mixed-age bundle claim to be fresh.
        """
        return max(
            _age_hours(self.fetched_current),
            _age_hours(self.fetched_hourly),
            _age_hours(self.fetched_daily),
        )

    def scope_age_hours(self, scope: str) -> float:
        """Age of a single scope in hours; ``inf`` for an unknown scope."""
        stamp = {
            "current": self.fetched_current,
            "hourly": self.fetched_hourly,
            "daily": self.fetched_daily,
        }.get(scope)
        return _age_hours(stamp) if stamp else float("inf")

    def is_stale(self, ttl_hours: float) -> bool:
        """True when any scope is older than *ttl_hours*.

        A non-positive TTL always reports stale, so ``current_ttl_hours: 0``
        is a way to force a refetch on every call.
        """
        if ttl_hours <= 0:
            return True
        return self.age_hours() > ttl_hours

    # -- serialisation ---------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "location": self.location,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "timezone": self.timezone,
            "current": self.current.to_dict(),
            "hourly": [p.to_dict() for p in self.hourly],
            "daily": [p.to_dict() for p in self.daily],
            "fetched_at": self.fetched_at,
            "fetched_current": self.fetched_current,
            "fetched_hourly": self.fetched_hourly,
            "fetched_daily": self.fetched_daily,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Forecast":
        """Rebuild a forecast from a cache entry.

        Raises ``ValueError`` on anything malformed so the caller can treat
        a corrupt entry as a cache miss rather than propagating.
        """
        if not isinstance(data, dict):
            raise ValueError("forecast entry is not an object")

        location = str(data.get("location", "")).strip()
        if not location:
            raise ValueError("forecast entry has no location")

        raw_current = data.get("current")
        if not isinstance(raw_current, dict):
            raise ValueError("forecast entry has no current conditions")

        current = CurrentConditions(
            time=str(raw_current.get("time", "")),
            temperature=_f(raw_current.get("temperature")),
            apparent_temperature=_f(raw_current.get("feels_like")),
            weather_code=_i(raw_current.get("weather_code"), -1),
            description=describe_code(raw_current.get("weather_code")),
            wind_speed=_f(raw_current.get("wind_speed")),
            wind_direction=_f(raw_current.get("wind_direction")),
            precipitation=_f(raw_current.get("precipitation")),
            humidity=_f(raw_current.get("humidity")),
            is_day=bool(raw_current.get("is_day", True)),
        )

        hourly = [
            HourlyPoint(
                time=str(p.get("time", "")),
                temperature=_f(p.get("temperature")),
                weather_code=_i(p.get("weather_code"), -1),
                description=describe_code(p.get("weather_code")),
                precipitation_probability=_i(
                    p.get("precipitation_probability")
                ),
                precipitation=_f(p.get("precipitation")),
                is_day=bool(p.get("is_day", True)),
            )
            for p in (data.get("hourly") or [])
            if isinstance(p, dict)
        ]
        daily = [
            DailyPoint(
                date=str(p.get("date", "")),
                weather_code=_i(p.get("weather_code"), -1),
                description=describe_code(p.get("weather_code")),
                temp_max=_f(p.get("temp_max")),
                temp_min=_f(p.get("temp_min")),
                sunrise=str(p.get("sunrise", "")),
                sunset=str(p.get("sunset", "")),
                precipitation_probability_max=_i(
                    p.get("precipitation_probability_max")
                ),
                wind_speed_max=_f(p.get("wind_speed_max")),
            )
            for p in (data.get("daily") or [])
            if isinstance(p, dict)
        ]

        if not daily and not hourly:
            raise ValueError("forecast entry has no outlook")

        stamp = str(data.get("fetched_at", ""))
        return cls(
            location=location,
            latitude=_f(data.get("latitude")),
            longitude=_f(data.get("longitude")),
            timezone=str(data.get("timezone", "")),
            current=current,
            hourly=hourly,
            daily=daily,
            fetched_at=stamp,
            # Fall back to the bundle stamp when a per-scope stamp is absent,
            # so an entry written by an older version still has a usable age.
            fetched_current=str(data.get("fetched_current") or stamp),
            fetched_hourly=str(data.get("fetched_hourly") or stamp),
            fetched_daily=str(data.get("fetched_daily") or stamp),
        )

    # -- convenience views -----------------------------------------------

    def for_scope(self, scope: str) -> dict[str, Any]:
        """Return just the requested scope, plus shared provenance.

        Keeps a ``scope: current`` call from dumping 48 hourly points and 7
        daily points into the model's context.
        """
        base = {
            "location": self.location,
            "timezone": self.timezone,
            "fetched_at": self.fetched_at,
        }
        if scope == "current":
            return {**base, "current": self.current.to_dict()}
        if scope == "hourly":
            return {
                **base,
                "hourly": [p.to_dict() for p in self.hourly],
                "count": len(self.hourly),
            }
        if scope == "daily":
            return {
                **base,
                "daily": [p.to_dict() for p in self.daily],
                "count": len(self.daily),
            }
        return self.to_dict()


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------


def _normalise_key(location: str) -> str:
    """Normalise a location into a cache key.

    Case- and whitespace-insensitive, so "lisbon", "Lisbon" and " Lisbon "
    are one entry rather than three.  Inner whitespace is collapsed too:
    "New   York" and "New York" should not fork the cache.
    """
    return re.sub(r"\s+", " ", str(location).strip().lower())


class _WeatherCache:
    """JSON-file cache of forecasts, one entry per location.

    Reads never raise: a missing, corrupt, or unreadable file degrades to an
    empty cache, because a cache problem must not prevent a live fetch.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def _load(self) -> dict[str, Any]:
        if not self._path.exists():
            return {}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.warning("Weather cache %s unreadable (%s); starting fresh",
                           self._path, exc)
            return {}
        if not isinstance(data, dict) or data.get("version") != _CACHE_VERSION:
            return {}
        entries = data.get("entries")
        return entries if isinstance(entries, dict) else {}

    def get(self, location: str) -> Forecast | None:
        """Return the cached forecast for *location*, or ``None`` on any problem."""
        key = _normalise_key(location)
        with self._lock:
            entry = self._load().get(key)
        if entry is None:
            return None
        try:
            return Forecast.from_dict(entry)
        except (ValueError, TypeError) as exc:
            logger.warning("Weather cache entry for %r is malformed (%s); "
                           "refetching", location, exc)
            return None

    def put(self, forecast: Forecast, *, alias: str | None = None) -> bool:
        """Store *forecast*, merging into any existing entries.

        *alias* is the string the caller actually asked for.  Geocoding
        rewrites "Whitby, ON, Canada" to "Whitby, Canada", so without an
        alias the entry would be filed under a key the next identical
        request never looks up — and every repeat question would re-geocode
        and re-fetch.  Storing both keys costs a few bytes and removes a
        network round-trip per repeat.
        """
        from src.helper.atomic_write import atomic_write_text

        payload = forecast.to_dict()
        with self._lock:
            entries = self._load()
            entries[_normalise_key(forecast.location)] = payload
            alias_key = _normalise_key(alias) if alias else ""
            if alias_key and alias_key not in entries:
                entries[alias_key] = payload
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_text(
                    self._path,
                    json.dumps(
                        {"version": _CACHE_VERSION, "entries": entries},
                        indent=2,
                    ),
                )
                return True
            except OSError as exc:
                logger.warning("Could not write weather cache %s: %s",
                               self._path, exc)
                return False

    def locations(self) -> list[str]:
        """Every location currently cached, sorted."""
        with self._lock:
            return sorted(self._load())


# ---------------------------------------------------------------------------
# Open-Meteo provider
# ---------------------------------------------------------------------------

# The variables worth fetching.  Chosen so one request covers every view the
# brief asked for without over-fetching: current conditions, a usable
# 48-hour hourly outlook, and a 7-day day/evening summary.
_HOURLY_VARS = (
    "temperature_2m",
    "precipitation_probability",
    "precipitation",
    "weather_code",
    "is_day",
)
_CURRENT_VARS = (
    "temperature_2m",
    "apparent_temperature",
    "precipitation",
    "weather_code",
    "wind_speed_10m",
    "wind_direction_10m",
    "relative_humidity_2m",
    "is_day",
)
_DAILY_VARS = (
    "weather_code",
    "temperature_2m_max",
    "temperature_2m_min",
    "sunrise",
    "sunset",
    "precipitation_probability_max",
    "wind_speed_10m_max",
)


class OpenMeteoProvider:
    """Fetches forecasts and geocodes locations.  No API key required.

    One request carries ``current``, ``hourly`` and ``daily`` together — the
    property the per-scope cache in this module is built around.
    """

    name = "open_meteo"

    def __init__(
        self,
        base_url: str = "https://api.open-meteo.com/v1",
        geocode_url: str = "https://geocoding-api.open-meteo.com/v1",
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._geocode_url = geocode_url.rstrip("/")

    def geocode(self, query: str, *, timeout: int) -> tuple[float, float, str]:
        """Resolve a place name to ``(latitude, longitude, display_name)``.

        The query is stripped first: ``memory.json`` sample text carries a
        trailing space, and an unstripped query can be rejected by the API.
        """
        import httpx

        cleaned = re.sub(r"\s+", " ", str(query or "").strip())
        if not cleaned:
            raise WeatherError("location is empty")

        try:
            response = httpx.get(
                f"{self._geocode_url}/search",
                params={"name": cleaned, "count": 1, "format": "json"},
                timeout=timeout,
                headers={"User-Agent": "CoraCortex/1.0"},
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError as exc:
            raise WeatherError(f"geocoding failed: {exc}") from exc
        except ValueError as exc:
            raise WeatherError(f"geocoding returned malformed data: {exc}") from exc

        results = (payload or {}).get("results") or []
        if not results:
            raise WeatherError(f"could not find a place matching {cleaned!r}")

        best = results[0]
        lat, lon = _f(best.get("latitude")), _f(best.get("longitude"))
        if (lat, lon) == (0.0, 0.0):
            # Null island is never a real forecast; treat it as unresolvable
            # so the caller can fall through to the next resolution step.
            raise WeatherError(f"geocoding {cleaned!r} returned no usable coordinates")

        name = ", ".join(
            part for part in (best.get("name"), best.get("country")) if part
        ) or cleaned
        return lat, lon, name

    def fetch(
        self,
        latitude: float,
        longitude: float,
        *,
        display_name: str,
        timeout: int,
        days: int = 7,
        temperature_unit: str = "celsius",
    ) -> Forecast:
        """Fetch one forecast covering current, hourly, and daily scopes."""
        import httpx

        params: dict[str, Any] = {
            "latitude": latitude,
            "longitude": longitude,
            # "auto" lets the API resolve the timezone from the coordinates,
            # so "today" and "tomorrow" are correct without the caller
            # supplying a zone.
            "timezone": "auto",
            "forecast_days": days,
            "temperature_unit": temperature_unit,
            "wind_speed_unit": "kmh",
            "precipitation_unit": "mm",
            "current": ",".join(_CURRENT_VARS),
            "hourly": ",".join(_HOURLY_VARS),
            "daily": ",".join(_DAILY_VARS),
        }

        try:
            response = httpx.get(
                f"{self._base_url}/forecast",
                params=params,
                timeout=timeout,
                headers={"User-Agent": "CoraCortex/1.0"},
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError as exc:
            raise WeatherError(f"forecast request failed: {exc}") from exc
        except ValueError as exc:
            raise WeatherError(f"forecast returned malformed data: {exc}") from exc

        if not isinstance(payload, dict):
            raise WeatherError("forecast response was not an object")
        if payload.get("error"):
            raise WeatherError(
                f"forecast API error: {payload.get('reason', 'unknown')}"
            )

        current_block = payload.get("current")
        if not isinstance(current_block, dict):
            raise WeatherError("forecast response carried no current conditions")

        current = CurrentConditions(
            time=str(current_block.get("time", "")),
            temperature=_f(current_block.get("temperature_2m")),
            apparent_temperature=_f(current_block.get("apparent_temperature")),
            weather_code=_i(current_block.get("weather_code"), -1),
            description=describe_code(current_block.get("weather_code")),
            wind_speed=_f(current_block.get("wind_speed_10m")),
            wind_direction=_f(current_block.get("wind_direction_10m")),
            precipitation=_f(current_block.get("precipitation")),
            humidity=_f(current_block.get("relative_humidity_2m")),
            is_day=bool(_i(current_block.get("is_day"), 1)),
        )

        hourly = self._parse_hourly(payload.get("hourly") or {})
        daily = self._parse_daily(payload.get("daily") or {})

        if not hourly and not daily:
            raise WeatherError("forecast response carried no outlook")

        stamp = _now_iso()
        return Forecast(
            location=display_name,
            latitude=_f(payload.get("latitude"), latitude),
            longitude=_f(payload.get("longitude"), longitude),
            timezone=str(payload.get("timezone", "")),
            current=current,
            hourly=hourly,
            daily=daily,
            # One fetch stamps all three scopes.  They are separate fields so
            # each can later be *reported* against its own TTL.
            fetched_at=stamp,
            fetched_current=stamp,
            fetched_hourly=stamp,
            fetched_daily=stamp,
        )

    # -- parsing ---------------------------------------------------------

    @staticmethod
    def _parse_hourly(block: dict) -> list[HourlyPoint]:
        """Zip the columnar ``hourly`` block into points.

        Open-Meteo returns parallel arrays keyed by variable, not rows, so
        the length is taken from ``time`` and every other array is indexed
        defensively — a short array must not raise.
        """
        times = block.get("time") or []
        if not isinstance(times, list) or not times:
            return []

        def column(name: str) -> list:
            values = block.get(name)
            return values if isinstance(values, list) else []

        temps = column("temperature_2m")
        probs = column("precipitation_probability")
        precips = column("precipitation")
        codes = column("weather_code")
        days = column("is_day")

        points: list[HourlyPoint] = []
        for index, stamp in enumerate(times[:HOURS_COVERED]):
            if not isinstance(stamp, str):
                continue
            code = codes[index] if index < len(codes) else None
            points.append(HourlyPoint(
                time=stamp,
                temperature=_f(temps[index]) if index < len(temps) else 0.0,
                weather_code=_i(code, -1),
                description=describe_code(code),
                precipitation_probability=(
                    _i(probs[index]) if index < len(probs) else 0
                ),
                precipitation=(
                    _f(precips[index]) if index < len(precips) else 0.0
                ),
                is_day=bool(_i(days[index], 1)) if index < len(days) else True,
            ))
        return points

    @staticmethod
    def _parse_daily(block: dict) -> list[DailyPoint]:
        """Zip the columnar ``daily`` block into points."""
        dates = block.get("time") or []
        if not isinstance(dates, list) or not dates:
            return []

        def column(name: str) -> list:
            values = block.get(name)
            return values if isinstance(values, list) else []

        codes = column("weather_code")
        highs = column("temperature_2m_max")
        lows = column("temperature_2m_min")
        sunrises = column("sunrise")
        sunsets = column("sunset")
        probs = column("precipitation_probability_max")
        winds = column("wind_speed_10m_max")

        points: list[DailyPoint] = []
        for index, date in enumerate(dates):
            if not isinstance(date, str):
                continue
            code = codes[index] if index < len(codes) else None
            points.append(DailyPoint(
                date=date,
                weather_code=_i(code, -1),
                description=describe_code(code),
                temp_max=_f(highs[index]) if index < len(highs) else 0.0,
                temp_min=_f(lows[index]) if index < len(lows) else 0.0,
                sunrise=(
                    str(sunrises[index]) if index < len(sunrises) else ""
                ),
                sunset=str(sunsets[index]) if index < len(sunsets) else "",
                precipitation_probability_max=(
                    _i(probs[index]) if index < len(probs) else 0
                ),
                wind_speed_max=(
                    _f(winds[index]) if index < len(winds) else 0.0
                ),
            ))
        return points


# ---------------------------------------------------------------------------
# Service — the public API
# ---------------------------------------------------------------------------


class WeatherService:
    """Cached weather access for one or many locations.

    The public surface.  A plugin or orchestrator constructs one and calls
    :meth:`get` directly — no LLM, no tool round-trip::

        weather = WeatherService(config)
        lisbon = weather.get("Lisbon, PT")
        toronto = weather.get()            # home location
    """

    def __init__(self, config: Any) -> None:
        self._config = config
        self._cache = _WeatherCache(config.data_file)
        self._provider = OpenMeteoProvider(
            base_url=getattr(config, "base_url", "https://api.open-meteo.com/v1"),
            geocode_url=getattr(
                config, "geocode_url", "https://geocoding-api.open-meteo.com/v1"
            ),
        )
        self._lock = threading.Lock()

    # -- config helpers --------------------------------------------------

    def _timeout(self) -> int:
        return int(getattr(self._config, "timeout", 10))

    def _ttl_for(self, scope: str) -> float:
        """TTL for *scope*, from config.

        A scope-specific setting wins; ``current`` falls back to the generic
        ``cache_ttl_hours`` so a deployment that sets only the one generic
        knob still gets sane behaviour for every scope.
        """
        specific = getattr(self._config, f"{scope}_ttl_hours", None)
        if specific is not None:
            return float(specific)
        return float(getattr(self._config, "cache_ttl_hours", 12))

    def _ttl(self) -> float:
        """Bundle TTL — the *shortest* scope TTL.

        A bundle is only as fresh as its least-fresh scope, so this is what
        governs when to refetch.  The longer per-scope TTLs are for
        *reporting* (how old is the 7-day outlook), not for scheduling.
        """
        return min(self._ttl_for(scope) for scope in SCOPES)

    # -- location resolution ---------------------------------------------

    def resolve_home(self, memory: Callable[[], Any] | None = None) -> tuple[float, float, str]:
        """Resolve the home location to coordinates and a display name.

        Walks the validated chain (see the module docstring):

        1. ``weather.home_location`` in config
        2. ``memory.json`` ``user_location`` with usable coordinates
        3. ``memory.json`` ``user_location`` text (geocoded)
        4. ``locale.country`` (geocoded)

        Coordinates of exactly ``0.0/0.0`` are rejected — that is null island,
        and it appears in real ``memory.json`` files before the user has told
        us where they are.

        Raises ``WeatherError`` when nothing in the chain resolves, because
        a forecast for the wrong place is worse than no forecast.
        """
        configured = str(getattr(self._config, "home_location", "") or "").strip()
        if configured:
            return self._provider.geocode(configured, timeout=self._timeout())

        if memory is not None:
            try:
                raw = memory()
            except Exception as exc:  # a memory read must not break a forecast
                logger.warning("Home location lookup failed: %s", exc)
                raw = None

            if isinstance(raw, dict):
                lat, lon = _f(raw.get("latitude")), _f(raw.get("longitude"))
                text = str(raw.get("text") or "").strip()
                # Real coordinates: use them and skip geocoding entirely.
                # A full street address geocodes ambiguously, and this saves
                # a round-trip.
                if text and (lat, lon) != (0.0, 0.0):
                    return lat, lon, text
                if text:
                    return self._provider.geocode(text, timeout=self._timeout())

        country = str(getattr(self._config, "fallback_country", "") or "").strip()
        if country:
            return self._provider.geocode(country, timeout=self._timeout())

        raise WeatherError(
            "no home location configured — set "
            "capabilities_plugins.weather.home_location (or "
            "fallback_country) in config/capabilities_plugins.yaml, or "
            "memory.json['user_location']"
        )

    # -- public API ------------------------------------------------------

    def get(
        self,
        location: str | None = None,
        *,
        scope: str = "full",
        force_refresh: bool = False,
        memory: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        """Return weather for *location*, or the home location when omitted.

        Parameters
        ----------
        location:
            Place as ``"City"`` or ``"City, CC"``.  ``None`` resolves home.
        scope:
            ``current`` | ``hourly`` | ``daily`` | ``full``.  Anything
            unrecognised is treated as ``full``, matching the tool schema's
            enum but tolerating a model that invents a fifth value.
        force_refresh:
            Skip the cache and refetch.
        memory:
            Callable returning the ``user_location`` dict, used only when
            *location* is ``None``.

        Returns a dict with the requested scope plus provenance: ``cached``,
        ``stale``, ``fetched_at``, ``age_hours``, and per-scope
        ``scope_age_hours``.

        Raises ``WeatherError`` when the location cannot be resolved, and
        when a refresh fails and there is no cache to serve.
        """
        if scope not in SCOPES + ("full",):
            logger.info("Unknown weather scope %r; using 'full'", scope)
            scope = "full"

        resolved_name = (str(location).strip() if location else None)
        home_coords: tuple[float, float, str] | None = None

        if resolved_name:
            cache_key = resolved_name
        else:
            # Resolving home may need the network, so it is deferred until we
            # know the cache cannot answer.
            cache_key = None

        cached: Forecast | None = None
        if cache_key is not None:
            cached = self._cache.get(cache_key)
            if cached is not None and not force_refresh \
                    and not cached.is_stale(self._ttl()):
                return self._decorate(cached, scope, cached=True)

        if not resolved_name:
            home_coords = self.resolve_home(memory)
            resolved_name = home_coords[2]
            cached = self._cache.get(resolved_name)
            if cached is not None and not force_refresh \
                    and not cached.is_stale(self._ttl()):
                return self._decorate(cached, scope, cached=True)

        ttl = self._ttl()
        try:
            if home_coords is not None:
                lat, lon, name = home_coords
            else:
                lat, lon, name = self._provider.geocode(
                    resolved_name, timeout=self._timeout()
                )

            forecast = self._provider.fetch(
                lat,
                lon,
                display_name=name,
                timeout=self._timeout(),
                days=int(getattr(self._config, "forecast_days", 7)),
                temperature_unit=str(
                    getattr(self._config, "temperature_unit", "celsius")
                ),
            )
        except WeatherError:
            # A failed refresh is survivable when a cache entry can answer.
            if cached is None:
                raise
            logger.warning(
                "Weather refresh failed for %r; serving cached forecast "
                "(age %.1fh)", resolved_name, cached.age_hours(),
            )
            return self._decorate(cached, scope, cached=True, forced_stale=True)

        with self._lock:
            self._cache.put(forecast, alias=location)

        return self._decorate(forecast, scope, cached=False)

    # -- internals -------------------------------------------------------

    def _decorate(
        self,
        forecast: Forecast,
        scope: str,
        *,
        cached: bool,
        forced_stale: bool = False,
    ) -> dict[str, Any]:
        """Attach provenance to a scoped result.

        Per-scope ages are reported against each scope's own TTL, which is
        the whole point of the three-timestamp design: the caller can say
        "the 7-day outlook is from this morning" while the current reading is
        minutes old.
        """
        result = forecast.for_scope(scope)
        ages = {s: round(forecast.scope_age_hours(s), 2) for s in SCOPES}
        result.update({
            "scope": scope,
            "fetched_at": forecast.fetched_at,
            "age_hours": round(forecast.age_hours(), 2),
            "scope_age_hours": ages,
            "cached": cached,
            "stale": bool(forced_stale) or forecast.is_stale(self._ttl()),
        })
        return result

    def cached_locations(self) -> list[str]:
        """Every location currently in the on-disk cache, sorted."""
        return self._cache.locations()

    def cache_path(self) -> Path:
        """Location of the on-disk weather cache."""
        return self._cache.path


# ---------------------------------------------------------------------------
# Module-level convenience API
# ---------------------------------------------------------------------------

# A lazily-built default service, so a caller that just wants a number does
# not have to wire a config object.  Built on first use so importing this
# module stays cheap and does no I/O.
_SERVICE: WeatherService | None = None
_SERVICE_LOCK = threading.Lock()


def get_service(config: Any = None) -> WeatherService:
    """Return the shared service, building it from *config* if given."""
    global _SERVICE
    if config is None:
        with _SERVICE_LOCK:
            if _SERVICE is None:
                from src.config import AppConfig

                _SERVICE = WeatherService(AppConfig.from_file().weather)
            return _SERVICE

    with _SERVICE_LOCK:
        _SERVICE = WeatherService(config)
    return _SERVICE


def get_forecast(
    location: str | None = None,
    *,
    scope: str = "full",
    config: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Return a weather forecast, optionally for a named location.

    The one-liner entry point for plugins and orchestrators::

        from src.llm.weather import get_forecast
        here = get_forecast()
        there = get_forecast("Reykjavik, IS", scope="daily")

    ``location=None`` uses the home location.  Returns a JSON-serialisable
    dict; raises ``WeatherError`` on an unresolvable location.
    """
    return get_service(config).get(location, scope=scope, **kwargs)
