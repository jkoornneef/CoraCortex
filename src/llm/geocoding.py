"""Place resolution — addresses, businesses, and towns to coordinates.

Sits under the road-trip planner: verification and planning both need to turn
a string a human wrote ("El Panadero Restaurant", "12167 Apopka Vinelnd Rd,
Orlando, FL 32836", "I-80 exit 6") into a coordinate the router can use.

Why this is separate from :mod:`src.llm.weather`
-------------------------------------------------
The weather module geocodes **city names** through Open-Meteo, which is a
forecast API with a small name lookup bolted on. That is the wrong tool here:
a road trip is anchored to *specific places* — a Costco, a travel plaza, a
hotel — and "Orlando" is far too coarse to verify a stop against. This module
resolves addresses and points of interest as first-class results.

Why Nominatim
-------------
It is OpenStreetMap's geocoder: free, no API key, and — critically — it
resolves the things a road trip is actually made of, including businesses and
street addresses. That matters because the alternative geocoders we surveyed
either stop at city level or need a paid key.

Usage policy, and why the throttle is not optional
--------------------------------------------------
Nominatim's public instance asks for **at most one request per second** and a
**real User-Agent** identifying the application. Both are enforced by
:class:`_RateLimiter` rather than left to the caller's discretion. Verifying a
40-row plan is ~80 lookups, so a full run genuinely does take over a minute;
:func:`estimate_lookup_seconds` lets a caller warn about that before starting
rather than appearing to hang.

The alternative to respecting this is self-hosting Nominatim, which is the
documented path for volume and is a config change (``base_url``) when it is
needed.

Detour, not just distance
-------------------------
This module also answers "how far is that from the route?" — the number that
decides whether a stop is worth taking. See :meth:`GeoService.detour`.
Without it the planner can only say a place exists, not whether reaching it
costs ten minutes or an hour, which is the question a driver is actually
asking about a side trip.

Cache
-----
A road trip resolves the same place names repeatedly — across days of
planning, and again on the way back. ``data/geo_cache.json`` follows the same
versioned-envelope pattern as the FX and route caches: reads never raise, a
corrupt file degrades to a miss, and an unknown schema version is refetched
rather than migrated.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from src.llm.routing import RouteService

logger = logging.getLogger(__name__)


class GeoError(ValueError):
    """Raised when a place cannot be resolved.

    Subclasses ``ValueError`` so callers already handling ``RouteError`` or
    ``WeatherError`` keep working unchanged.
    """


# Cache file schema version.  Unknown versions are ignored and refetched
# rather than migrated — a refetch is one request, a wrong-shape migration is a
# second thing to get wrong.
#
# v2 added ``address`` and ``importance``.  The bump is not cosmetic: those two
# fields are what let a caller VERIFY a result against the query, and a v1
# entry has neither.  Serving one would let a confidently-wrong answer through
# the check for up to a month (cache_ttl_hours is 720), which is longer than
# any trip.  Refetching is the only safe response to an unverifiable entry.
#
# v3 added ``place_class``.  Same argument, and the failure is quieter: a v2
# entry deserialises with ``place_class == ""``, so ``Place.is_lodging``
# answers False for a real hotel — and a trip whose destination *is* a hotel
# would then be offered a different one.  A missing field must not read as a
# confident "no".
_CACHE_VERSION = 3

# Nominatim's public-instance policy.  Both are requests per second / a
# User-Agent that identifies the app; neither is a suggestion.
_MIN_INTERVAL_S = 1.0
_USER_AGENT = "CoraCortex/1.0 (road-trip planner; +https://github.com/coracortex)"

# Coordinate bounds, and the same ~11 m cache-key rounding as the route cache:
# a raw float makes a useless key, since every jitter is a new entry.
_MAX_LAT = 90.0
_MAX_LON = 180.0
_COORD_PRECISION = 4

# Longest offending value echoed into an error message.  These messages reach
# the model's context, so an LLM-authored 4 KB string must not be reflected in
# full — context bloat and a mild prompt-injection vector.
MAX_ECHO = 60

# Null island is never a real place; a provider returning it has failed, not
# answered.
_NULL_ISLAND = (0.0, 0.0)


def _opt_dict(value: Any) -> dict[str, Any] | None:
    """Coerce to a dict, or ``None`` when absent or not a mapping.

    Cache entries written before a field existed simply do not carry it, so a
    missing value is normal here rather than corruption.
    """
    return dict(value) if isinstance(value, dict) else None


def _opt_float(value: Any) -> float | None:
    """Coerce to float, or ``None`` when absent or unusable.

    Keeps "no score" distinct from "score of zero", which matters because a
    missing ``importance`` must not be read as an unimportant place.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if result != result else result


def _echo(value: Any) -> str:
    """Return a bounded, safe rendering of *value* for error messages."""
    text = str(value)
    if len(text) <= MAX_ECHO:
        return text
    return f"{text[:MAX_ECHO]}... ({len(text)} chars)"


def _normalise_key(query: str) -> str:
    """Case- and whitespace-insensitive cache key.

    Inner whitespace is collapsed too, so "Port  St   Lucie" and
    "Port St Lucie" are one entry rather than three.
    """
    return re.sub(r"\s+", " ", str(query or "").strip().lower())


def _coord_key(lat: float, lon: float) -> str:
    """Cache-key fragment for a coordinate, rounded to ~11 m."""
    return f"{round(lat, _COORD_PRECISION)},{round(lon, _COORD_PRECISION)}"


def _now_iso() -> str:
    """Current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _age_hours(stamp: str) -> float:
    """Hours between *stamp* and now; ``inf`` when unparseable.

    Failing toward ``inf`` means an unparseable stamp is treated as maximally
    stale and therefore refetched — the safe direction.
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


def estimate_lookup_seconds(count: int, interval_s: float = _MIN_INTERVAL_S) -> float:
    """Rough seconds to resolve *count* places against a throttled provider.

    Offered so a caller can say "this will take about a minute" instead of
    appearing to hang.  Verification of a 40-row plan is ~80 lookups, which at
    one per second is genuinely slow — that is the price of a free, keyless,
    policy-compliant geocoder, and self-hosting is the escape hatch.
    """
    return max(0, int(count) - 1) * max(0.0, interval_s)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

#: OSM ``element`` values that mean "you can sleep here".  From
#: https://wiki.openstreetmap.org/wiki/Key:amenity (lodging subtree) plus
#: ``tourism``'s camp/campsite values.
#:
#: ⚠️ ``guest_house`` included but ``holiday_home``/``hostel``-alikes are
#: handled by exact tag only — a broad "contains 'hotel'" match would also
#: catch "hotel_shuttle", which is a service, not a place to sleep.
_LODGING_CLASSES = frozenset({
    "hotel", "motel", "hostel", "guest_house", "bed_and_breakfast",
    "camp_site", "campground", "caravan_site", "motorway_service_area",
    "alpine_hut", "wilderness_hut", "cabin",
})


@dataclass(frozen=True)
class Place:
    """One resolved place.

    ``kind`` is what makes this useful for verification rather than just
    routing: "Golden Corral" must resolve as a ``poi``, not as a town, or the
    comparison against a planned stop is meaningless.

    Attributes
    ----------
    lat, lon:
        WGS84 coordinates.
    display_name:
        Human-readable full name, for echoing back to the user.
    kind:
        Coarse classification — ``address``, ``poi``, ``city``, or ``unknown``.
        Derived from the provider's own classification where one exists.
    osm_type / osm_id:
        Provider identity, kept so a place can be referred to unambiguously
        later ("that Costco on Route 2") without re-resolving the name.
    category:
        The POI's own category when the provider supplies one
        (``restaurant``, ``fuel``, ``hotel``), which is what lets the exit
    address:
        Provider address components (``state``, ``country``, ``city``, ...)
        when the response supplies them.  Kept whole rather than reduced to
        a couple of fields because it is what lets a caller *verify* a result
        against what it asked for: Nominatim answers "Savannah GA" with a
        street in Ontario, Canada, and ``address["state"]`` is the only field
        that makes the mismatch visible.
    importance:
        Provider relevance score, when supplied.  Nominatim scores a city
        around 0.6 and a residential street around 0.05, which is a cheap
        way to notice a "city" query that returned a driveway.
    """

    lat: float
    lon: float
    display_name: str
    kind: str = "unknown"
    osm_type: str = ""
    osm_id: str = ""
    category: str = ""
    #: The OSM ``element`` — the *precise* tag, before :meth:`_classify`
    #: collapses it.  ``kind`` answers "is this a POI or a town?";
    #: ``place_class`` answers "what kind of POI?" — the difference between a
    #: ``hotel`` and an ``attraction``, both of which are ``kind == "poi"`` and
    #: both of which carry ``category == "tourism"``.
    #:
    #: This is what makes "is the destination somewhere to sleep?" a question
    #: CODE can answer.  Without it the planner has to guess from the name,
    #: which is exactly the failure mode this project is trying to remove: a
    #: trip to a named hotel must not be offered another hotel.
    place_class: str = ""
    address: dict[str, Any] | None = None
    importance: float | None = None

    @property
    def is_poi(self) -> bool:
        return self.kind == "poi"

    @property
    def is_lodging(self) -> bool:
        """Does this place provide somewhere to sleep?

        True for hotels, motels, hostels, guesthouses and campgrounds — the
        cases where a trip arriving here **is** the accommodation, so offering
        to find somewhere to stay would be nonsense.

        ⚠️ Deliberately narrow.  A name like "Hilton" or a category of
        ``tourism`` is **not** evidence: a "Hilton Garden Inn" and a "Hilton
        Theatre" are both ``tourism``, and a misfire here either invents a need
        or suppresses a real one.  Only an explicit OSM lodging tag counts, and
        an unknown answer stays unknown rather than defaulting to False.
        """
        return self.place_class in _LODGING_CLASSES

    @property
    def key(self) -> str:
        """Cache-key fragment identifying this place by coordinate."""
        return _coord_key(self.lat, self.lon)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lat": self.lat,
            "lon": self.lon,
            "display_name": self.display_name,
            "kind": self.kind,
            "osm_type": self.osm_type,
            "osm_id": self.osm_id,
            "category": self.category,
            "place_class": self.place_class,
            "address": self.address,
            "importance": self.importance,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Place":
        """Rebuild from a cache entry, raising ``ValueError`` when malformed.

        Strict on purpose: the caller treats a raised ``ValueError`` as a cache
        miss, which is only correct if corruption cannot masquerade as data.
        """
        if not isinstance(data, dict):
            raise ValueError("place entry is not an object")
        try:
            lat = float(data.get("lat"))
            lon = float(data.get("lon"))
        except (TypeError, ValueError):
            raise ValueError("place entry has no usable coordinates") from None
        if lat != lat or lon != lon:
            raise ValueError("place entry coordinates are NaN")
        if not -_MAX_LAT <= lat <= _MAX_LAT or not -_MAX_LON <= lon <= _MAX_LON:
            raise ValueError("place entry coordinates are out of range")
        return cls(
            lat=lat,
            lon=lon,
            display_name=str(data.get("display_name", "") or ""),
            kind=str(data.get("kind", "unknown") or "unknown"),
            osm_type=str(data.get("osm_type", "") or ""),
            osm_id=str(data.get("osm_id", "") or ""),
            category=str(data.get("category", "") or ""),
            place_class=str(data.get("place_class", "") or ""),
            address=_opt_dict(data.get("address")),
            importance=_opt_float(data.get("importance")),
        )


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------


class _RateLimiter:
    """Enforces a minimum interval between provider calls.

    Nominatim's policy is one request per second against the public instance.
    This is a correctness requirement for using the service, not a
    performance tweak, so it lives in the provider path rather than being left
    to callers.

    Thread-safe and monotonic-clock based, so a wall-clock adjustment cannot
    let a burst through.
    """

    def __init__(self, min_interval_s: float = _MIN_INTERVAL_S) -> None:
        self._min = max(0.0, float(min_interval_s))
        self._last = 0.0
        self._lock = threading.Lock()

    def wait(self) -> float:
        """Block until the next call is allowed; return seconds slept."""
        if self._min <= 0:
            return 0.0
        with self._lock:
            now = time.monotonic()
            gap = self._min - (now - self._last)
            if gap > 0:
                time.sleep(gap)
                now = time.monotonic()
            self._last = now
            return max(0.0, gap)


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------


class _PlaceCache:
    """JSON-file cache of resolved places, keyed by normalised query.

    Reads never raise: a missing, corrupt, or unreadable file degrades to an
    empty cache, because a cache problem must not prevent a live lookup.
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
            logger.warning(
                "Geo cache %s unreadable (%s); starting fresh", self._path, exc
            )
            return {}
        if not isinstance(data, dict) or data.get("version") != _CACHE_VERSION:
            return {}
        entries = data.get("entries")
        return entries if isinstance(entries, dict) else {}

    def get(self, query: str) -> list[Place] | None:
        """Return cached places for *query*, or ``None`` on any problem.

        A list because a search may legitimately return several candidates,
        and caching only the top one would discard the alternatives a caller
        may want to show ("Kingston, Ontario" vs "Kingston, Tennessee").
        """
        key = _normalise_key(query)
        with self._lock:
            entry = self._load().get(key)
        if not isinstance(entry, list):
            return None
        try:
            return [Place.from_dict(item) for item in entry]
        except (ValueError, TypeError) as exc:
            logger.warning(
                "Geo cache entry for %s is malformed (%s); refetching", key, exc
            )
            return None

    def put(self, query: str, places: Sequence[Place]) -> bool:
        """Store *places* for *query*; ``False`` on an I/O failure."""
        from src.helper.atomic_write import atomic_write_text

        key = _normalise_key(query)
        with self._lock:
            entries = self._load()
            entries[key] = [p.to_dict() for p in places]
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_text(
                    self._path,
                    json.dumps(
                        {"version": _CACHE_VERSION, "entries": entries}, indent=2
                    ),
                )
                return True
            except OSError as exc:
                logger.warning("Could not write geo cache %s: %s", self._path, exc)
                return False


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------


class PlaceProvider:
    """Base class for a place-resolution provider.

    A provider's job is narrow: resolve a query to places.  All the cache,
    throttling, and policy lives in :class:`GeoService`, so adding a provider
    is a single small class.
    """

    name: str = "base"

    def search(self, query: str, *, timeout: int, limit: int) -> list[Place]:
        """Return places matching *query*, best first.

        Must raise :class:`GeoError` on failure.  Returning an empty list for a
        failure would be indistinguishable from "no such place", and those two
        need different responses from a caller.
        """
        raise NotImplementedError

    def reverse(self, lat: float, lon: float, *, timeout: int) -> Place:
        """Return the closest named place to a coordinate when supported."""
        raise NotImplementedError


class NominatimProvider(PlaceProvider):
    """Nominatim — OpenStreetMap's geocoder.  Free, no API key.

    Chosen because it resolves the things a road trip is made of: full street
    addresses, businesses by name, and towns.  Most alternatives either stop
    at city level or require a paid key.

    Honours Nominatim's public-instance policy — one request per second and an
    identifying User-Agent — via :class:`_RateLimiter` and a constant
    ``User-Agent``.  Self-host for volume; that is a ``base_url`` change.

    Results carry the provider's own classification (``address``, ``building``,
    ``highway``, …), which :meth:`_classify` maps onto the coarse
    :attr:`Place.kind` this codebase reasons in.
    """

    name = "nominatim"

    def __init__(
        self,
        base_url: str = "https://nominatim.openstreetmap.org",
        *,
        min_interval_s: float = _MIN_INTERVAL_S,
        user_agent: str = _USER_AGENT,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._limiter = _RateLimiter(min_interval_s)
        self._user_agent = user_agent

    def search(self, query: str, *, timeout: int, limit: int) -> list[Place]:
        import httpx

        cleaned = re.sub(r"\s+", " ", str(query or "").strip())
        if not cleaned:
            raise GeoError("place query is empty")

        self._limiter.wait()
        try:
            response = httpx.get(
                f"{self._base_url}/search",
                params={
                    "q": cleaned,
                    "format": "jsonv2",
                    "limit": max(1, int(limit)),
                    # addressdetails gives the components verification uses to
                    # sanity-check a place against a route.
                    "addressdetails": 1,
                },
                timeout=timeout,
                headers={"User-Agent": self._user_agent},
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError as exc:
            raise GeoError(f"{self.name}: request failed: {exc}") from exc
        except ValueError as exc:
            raise GeoError(f"{self.name}: malformed response: {exc}") from exc

        if not isinstance(payload, list):
            raise GeoError(f"{self.name}: response was not a list")

        found: list[Place] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            place = self._to_place(item, cleaned)
            if place is not None:
                found.append(place)
        if not found:
            raise GeoError(
                f"could not resolve {_echo(cleaned)!r} — no match"
            )
        return found

    def reverse(self, lat: float, lon: float, *, timeout: int) -> Place:
        import httpx

        if not -_MAX_LAT <= lat <= _MAX_LAT or not -_MAX_LON <= lon <= _MAX_LON:
            raise GeoError("reverse-geocode coordinates are out of range")
        self._limiter.wait()
        try:
            response = httpx.get(
                f"{self._base_url}/reverse",
                params={
                    "lat": lat,
                    "lon": lon,
                    "format": "jsonv2",
                    "addressdetails": 1,
                },
                timeout=timeout,
                headers={"User-Agent": self._user_agent},
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError as exc:
            raise GeoError(f"{self.name}: reverse request failed: {exc}") from exc
        except ValueError as exc:
            raise GeoError(f"{self.name}: malformed reverse response: {exc}") from exc

        if not isinstance(payload, dict):
            raise GeoError(f"{self.name}: reverse response was not an object")
        place = self._to_place(payload, f"{lat:.5f}, {lon:.5f}")
        if place is None:
            raise GeoError(f"{self.name}: reverse response had no usable location")
        return place

    @staticmethod
    def _to_place(item: dict, query: str) -> Place | None:
        """Convert one Nominatim result into a :class:`Place`.

        Nominatim's ``jsonv2`` output carries no ``osm_type`` field: the element
        type lives in ``type`` (``restaurant``, ``house``, ``city``…) and the
        OSM tag group in ``category`` (``amenity``, ``building``…).  Other
        Nominatim responses use ``osm_type``/``class`` instead, so both
        spellings are accepted.

        Reading only ``osm_type`` would classify *every* result as ``unknown``,
        which is not cosmetic — it makes a named restaurant indistinguishable
        from a town, and that distinction is what verification depends on.
        """
        try:
            lat = float(item.get("lat"))
            lon = float(item.get("lon"))
        except (TypeError, ValueError):
            return None
        if (lat, lon) == _NULL_ISLAND:
            # Null island is a failure, not an answer.
            return None
        if not -_MAX_LAT <= lat <= _MAX_LAT or not -_MAX_LON <= lon <= _MAX_LON:
            return None

        element = str(item.get("type", "") or "")
        category = str(item.get("category", "") or "")
        osm_type = str(item.get("osm_type", "") or "")
        osm_id = str(item.get("osm_id", "") or "")

        return Place(
            lat=lat,
            lon=lon,
            display_name=str(item.get("display_name", "") or query),
            kind=NominatimProvider._classify(osm_type, element, category),
            osm_type=osm_type or element,
            osm_id=osm_id,
            category=category or str(item.get("class", "") or ""),
            # The precise tag, kept rather than folded into ``kind`` — see
            # ``Place.is_lodging``.  ``_classify`` needs it, but it is the
            # element that distinguishes a hotel from an attraction, and that
            # distinction dies the moment it becomes "poi".
            place_class=element,
            # Kept so a caller can CHECK a result against what it asked
            # for: Nominatim answers "Savannah GA" with a street in Ontario,
            # and address["state"] is the only field exposing that.
            address=_opt_dict(item.get("address")),
            importance=_opt_float(item.get("importance")),
        )

    @staticmethod
    def _classify(osm_type: str, element: str = "", category: str = "") -> str:
        """Map a Nominatim result onto this codebase's coarse :attr:`Place.kind`.

        The distinction that matters for verification is ``poi`` versus
        everything else: a named business must not be resolved as though it
        were a town, or comparing it against a planned stop is meaningless.

        ``element`` is Nominatim's ``type`` and ``category`` its tag group.
        Settlements are checked **first** because a ``city`` element is the one
        case that must never be mistaken for a business — and OSM tags some
        cities as ``node``/``relation``, which the later rules would call a POI.
        """
        element = (element or "").lower()
        category = (category or "").lower()
        osm_type = (osm_type or "").lower()

        if element in ("city", "town", "village", "hamlet", "municipality",
                       "suburb", "county", "state", "administrative",
                       "state_district", "region", "borough"):
            return "city"
        if element in ("house", "house_number", "building", "residential",
                       "residential_building", "farm", "hut", "dormitory"):
            return "address"
        if element == "highway" or category == "highway":
            return "road"
        if element in ("restaurant", "cafe", "fast_food", "bar", "pub",
                       "hotel", "motel", "hostel", "guest_house", "supermarket",
                       "convenience", "fuel", "gas_station", "charging_station",
                       "parking", "pharmacy", "bank", "shop", "mall",
                       "department_store", "attraction", "museum", "art_gallery",
                       "camp_site", "caravan_site", "picnic_site", "sports_centre"):
            return "poi"
        if osm_type in ("node", "way", "relation"):
            return "poi"
        if osm_type in ("house", "building", "residential", "farm"):
            return "address"
        if osm_type in ("city", "town", "village", "hamlet", "municipality",
                        "suburb", "county", "state", "administrative"):
            return "city"
        if osm_type == "highway":
            return "road"
        return "unknown"


class OpenMeteoGeoProvider(PlaceProvider):
    """Open-Meteo's city geocoder — a fallback, and a cheap one.

    The repo already depends on it for weather, so it costs nothing to reuse
    and it is the faster of the two.  But it resolves **town names only**: it
    cannot find "El Panadero Restaurant" or a street address.  Kept as the
    failover so a Nominatim outage does not stop town-level resolution, and so
    a route's endpoints ("Whitby" → "Fort Lauderdale") still work.
    """

    name = "open_meteo"

    def __init__(self, base_url: str = "https://geocoding-api.open-meteo.com/v1") -> None:
        self._base_url = base_url.rstrip("/")

    def search(self, query: str, *, timeout: int, limit: int) -> list[Place]:
        import httpx

        cleaned = re.sub(r"\s+", " ", str(query or "").strip())
        if not cleaned:
            raise GeoError("place query is empty")

        try:
            response = httpx.get(
                f"{self._base_url}/search",
                params={"name": cleaned, "count": max(1, int(limit)),
                        "format": "json"},
                timeout=timeout,
                headers={"User-Agent": "CoraCortex/1.0"},
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError as exc:
            raise GeoError(f"{self.name}: request failed: {exc}") from exc
        except ValueError as exc:
            raise GeoError(f"{self.name}: malformed response: {exc}") from exc

        results = (payload or {}).get("results") or []
        found: list[Place] = []
        for item in results:
            if not isinstance(item, dict):
                continue
            try:
                lat = float(item.get("latitude"))
                lon = float(item.get("longitude"))
            except (TypeError, ValueError):
                continue
            if (lat, lon) == _NULL_ISLAND:
                continue
            found.append(
                Place(
                    lat=lat,
                    lon=lon,
                    display_name=", ".join(
                        part for part in (item.get("name"), item.get("country")) if part
                    )
                    or cleaned,
                    # This provider only knows places, never buildings.
                    kind="city",
                )
            )
        if not found:
            raise GeoError(f"could not resolve {_echo(cleaned)!r} — no match")
        return found


_PROVIDER_TYPES: dict[str, type[PlaceProvider]] = {
    "nominatim": NominatimProvider,
    "open_meteo": OpenMeteoGeoProvider,
}


def create_provider(name: str, cfg: dict) -> PlaceProvider:
    """Instantiate a provider by name from its config block.

    Raises ``ValueError`` for an unknown name, so a typo surfaces at
    construction rather than silently disabling place resolution.
    """
    cls = _PROVIDER_TYPES.get(name)
    if cls is None:
        raise ValueError(
            f"Unknown geocoding provider: {name!r}. "
            f"Available: {', '.join(sorted(_PROVIDER_TYPES))}"
        )
    if name == "nominatim":
        return NominatimProvider(
            base_url=cfg.get("base_url") or "https://nominatim.openstreetmap.org",
            min_interval_s=float(
                cfg.get("min_interval_s", _MIN_INTERVAL_S)
            ),
            user_agent=str(cfg.get("user_agent") or _USER_AGENT),
        )
    return OpenMeteoGeoProvider(
        base_url=cfg.get("base_url") or "https://geocoding-api.open-meteo.com/v1"
    )


# ---------------------------------------------------------------------------
# Service -- the public API
# ---------------------------------------------------------------------------


class GeoService:
    """Cached, throttled, failover-capable place resolution.

    The public surface.  A plugin or orchestrator constructs one (or uses
    :func:`get_service`) and calls :meth:`resolve`, :meth:`search`, or
    :meth:`detour` directly — no LLM, no tool round-trip.

    Parameters
    ----------
    config:
        A ``GeoConfig`` (or any object with the same attributes).
    """

    def __init__(self, config: Any) -> None:
        self._config = config
        self._cache = _PlaceCache(config.data_file)
        self._providers: dict[str, PlaceProvider] = {}
        self._disabled: set[str] = set()
        self._lock = threading.Lock()
        self._build_providers()

    # -- construction ---------------------------------------------------

    def _build_providers(self) -> None:
        """Instantiate the configured providers in failover order.

        A provider with ``enabled: false`` is skipped, as is one that cannot
        be constructed.  Skipping rather than raising means a typo costs you
        that provider, not the whole skill.
        """
        providers_cfg: dict = getattr(self._config, "providers", None) or {}
        for name in getattr(self._config, "failover_order", None) or []:
            cfg = providers_cfg.get(name) or {}
            if not cfg.get("enabled", True):
                logger.info("Geocoding provider %s: disabled in config", name)
                self._disabled.add(name)
                continue
            try:
                self._providers[name] = create_provider(name, cfg)
                logger.info("Geocoding provider %s: ready", name)
            except (ValueError, KeyError) as exc:
                logger.warning("Geocoding provider %s: %s", name, exc)
                self._disabled.add(name)

    @property
    def available_providers(self) -> list[str]:
        """Names of providers that are configured and not disabled."""
        return [
            name
            for name in getattr(self._config, "failover_order", None) or []
            if name in self._providers and name not in self._disabled
        ]

    # -- fetching --------------------------------------------------------

    def _search_with_failover(self, query: str, limit: int) -> list[Place]:
        """Try each provider in order and return the first non-empty result."""
        errors: list[str] = []
        for name in getattr(self._config, "failover_order", None) or []:
            if name in self._disabled:
                continue
            provider = self._providers.get(name)
            if provider is None:
                continue
            try:
                found = provider.search(
                    query,
                    timeout=int(getattr(self._config, "timeout", 10)),
                    limit=limit,
                )
            except GeoError as exc:
                # A hard error disables the provider for this process: there is
                # no point retrying a dead endpoint on every call.
                self._disabled.add(name)
                errors.append(f"{name}: {exc}")
                logger.warning("Geocoding provider %s failed: %s", name, exc)
                continue
            if found:
                return found
        detail = "; ".join(errors) if errors else "no providers available"
        raise GeoError(f"could not resolve {_echo(query)!r} — {detail}")

    # -- public API ------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        limit: int = 1,
        force_refresh: bool = False,
    ) -> list[Place]:
        """Return places matching *query*, best first.

        Cached aggressively: a road trip resolves the same names repeatedly —
        across days of planning, and again on the return leg — and the cache
        is what keeps a verification pass over a 40-row plan from re-fetching
        everything on the way back.
        """
        cleaned = re.sub(r"\s+", " ", str(query or "").strip())
        if not cleaned:
            raise GeoError("place query is empty")

        if not force_refresh:
            cached = self._cache.get(cleaned)
            if cached is not None:
                # A cached empty list would be a miss; the cache stores only
                # successful lookups, so any hit is usable.
                if cached:
                    return cached[:limit] if limit else cached

        found = self._search_with_failover(cleaned, limit)
        self._cache.put(cleaned, found)
        return found[:limit] if limit else found

    def reverse(self, lat: float, lon: float, *, force_refresh: bool = False) -> Place:
        """Return a cached reverse lookup from a provider that supports it."""
        if (
            isinstance(lat, bool)
            or isinstance(lon, bool)
            or not isinstance(lat, (int, float))
            or not isinstance(lon, (int, float))
            or not -_MAX_LAT <= lat <= _MAX_LAT
            or not -_MAX_LON <= lon <= _MAX_LON
        ):
            raise GeoError("reverse-geocode coordinates are out of range")
        key = f"reverse:{_coord_key(float(lat), float(lon))}"
        if not force_refresh:
            cached = self._cache.get(key)
            if cached:
                return cached[0]

        errors: list[str] = []
        for name in getattr(self._config, "failover_order", None) or []:
            if name in self._disabled:
                continue
            provider = self._providers.get(name)
            reverse = getattr(provider, "reverse", None)
            if provider is None or not callable(reverse):
                continue
            try:
                place = reverse(
                    float(lat),
                    float(lon),
                    timeout=int(getattr(self._config, "timeout", 10)),
                )
            except NotImplementedError:
                continue
            except GeoError as exc:
                errors.append(f"{name}: {exc}")
                continue
            if isinstance(place, Place):
                self._cache.put(key, [place])
                return place
            errors.append(f"{name}: reverse lookup returned no place")

        detail = "; ".join(errors) if errors else "no reverse-capable providers available"
        raise GeoError(f"could not reverse-resolve {key!r} — {detail}")

    def resolve(self, query: str, *, force_refresh: bool = False) -> Place:
        """Return the single best place matching *query*.

        Raises :class:`GeoError` when nothing matches, rather than returning a
        plausible-looking default: an unresolved stop must be visible as
        unresolved, because a silently wrong coordinate produces a confidently
        wrong verification result.
        """
        found = self.search(query, limit=1, force_refresh=force_refresh)
        if not found:
            raise GeoError(f"could not resolve {_echo(query)!r}")
        return found[0]

    def detour(
        self,
        route: Any,
        place: Place,
        *,
        profile: str = "driving",
        routing_service: Any = None,
    ) -> dict[str, Any]:
        """How far is *place* off *route*, and what would reaching it cost?

        This is the number that decides whether a stop is worth taking, and the
        reason it lives here rather than in the planner: a side trip is only
        acceptable if its cost is known. "Ellis Bros was about 10 minutes off the
        path" is exactly the judgement a driver is making.

        Returns the extra distance and time relative to the route, plus the
        on-route point the detour branches from, so the planner can say *where*
        the exit happens rather than only how far off it is.

        Note this routes *from the route's endpoints to the place*, which is a
        good approximation for a spur off the corridor but not exact: a true
        cost would split the surrounding leg at the nearest point and route
        origin→place→destination. That refinement is available when a caller
        needs it; this form answers the common "is that a ten-minute detour or
        an hour?" question without it.
        """
        if routing_service is None:
            # Imported lazily so this module has no import-time dependency on
            # the routing service, and so tests can pass a stub.  Constructed
            # from this service's own config so the two stay consistent about
            # cache location and failover.
            from src.config import AppConfig

            routing_service = RouteService(AppConfig.from_file().routing)

        origin = route.origin()
        destination = route.destination()
        if origin is None or destination is None:
            return {
                "extra_distance_m": None,
                "extra_duration_s": None,
                "error": "route has no endpoints",
            }

        try:
            # Route the same journey with the place as a via point, so the
            # difference against the original route IS the detour cost.
            via_route = routing_service.route(
                (origin.lat, origin.lon),
                (destination.lat, destination.lon),
                via=[(place.lat, place.lon)],
                profile=profile,
            )
        except Exception as exc:  # noqa: BLE001 — degrade, never fail the plan
            logger.info("Detour lookup failed for %s: %s", place.display_name, exc)
            return {
                "extra_distance_m": None,
                "extra_duration_s": None,
                "error": str(exc),
            }

        extra_distance = via_route.total_distance_m - route.total_distance_m
        extra_duration = via_route.total_duration_s - route.total_duration_s
        return {
            "extra_distance_m": max(0.0, extra_distance),
            "extra_duration_s": max(0.0, extra_duration),
            "detour_route": via_route,
            "error": None,
        }


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_SERVICE: GeoService | None = None
_SERVICE_LOCK = threading.Lock()


def get_service(config: Any = None) -> GeoService:
    """Return the shared service, building it from *config* if given.

    Mirrors :func:`src.llm.routing.get_service`.  The same caution applies:
    the zero-arg path reads the real ``config/app.yaml`` and writes the real
    place cache, so **tests must inject a provider rather than rely on this**.
    Prefer constructing a :class:`GeoService` pointed at ``tmp_path``.
    """
    global _SERVICE
    if config is None:
        with _SERVICE_LOCK:
            if _SERVICE is None:
                from src.config import AppConfig

                _SERVICE = GeoService(AppConfig.from_file().geocoding)
            return _SERVICE
    return GeoService(config)


def set_service(service: GeoService | None) -> None:
    """Test seam: install *service*, or reset to ``None`` with ``None``."""
    global _SERVICE
    with _SERVICE_LOCK:
        _SERVICE = service
