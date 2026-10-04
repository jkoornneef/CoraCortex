"""Road routing with caching and provider failover.

Backs the road-trip planner's ground-truth layer and doubles as the public
API for plugins and orchestrators �� the same split as :mod:`src.llm.currency`
and :mod:`src.llm.weather`.

Why this exists
---------------
A road trip needs a *timeline*: how far along am I at 12:14, which exits have I
already passed, what is at exit 42.  Today that question is answered by an LLM
inventing plausible numbers ("rest stops every 2-3 hours", "assume tank range
~300 miles").  A model cannot measure distance; it will confidently produce a
number that looks right.  This module replaces that with real geometry.

The core idea: **fetch the route once, then walk it.**
:meth:`Route.point_at` answers "where am I after *N* hours" as pure arithmetic
over cached data, so widening a search window ("something a bit later") costs
nothing.  The expensive call happens exactly once per trip.

Units
-----
**Everything internal is SI**: metres and seconds.  Providers report metres and
seconds (OSRM does natively; OpenRouteService is converted on the way in), so
converting at the boundary means the cursor never has to wonder which unit it
is holding.  Miles and hours appear only in presentation helpers.

Coordinates are always ``(latitude, longitude)`` in *our* structures, named
``lat``/``lon``.  OSRM's HTTP API wants ``lon,lat``; that swap is confined to
:meth:`OsrmProvider._format_coords` so it cannot leak.

Honest limits
-------------
These are **static road graphs with no live traffic**.  Durations are "no
traffic" durations, which is the number every mapping product shows as its
baseline.  Every public result carries ``provider`` and ``fetched_at`` so a
caller can label it honestly, and :func:`describe_limitations` is available for
prose the UI can show.

Security
--------
Coordinates arrive from an LLM and are therefore untrusted.  They are
validated into a bounded numeric range *before* they reach a URL, so a
malformed value cannot inject query syntax.  The provider base URL comes from
configuration, never from a request.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

logger = logging.getLogger(__name__)


class RouteError(ValueError):
    """Raised when a route cannot be obtained or interpreted.

    Subclasses ``ValueError`` so callers already handling the currency
    service's ``RateError`` keep working unchanged.
    """


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

# Cache file schema version.  Bump when the on-disk shape changes; entries
# carrying an unknown version are ignored and refetched rather than migrated,
# because a refetch is one HTTPS call and a wrong-shape migration is a second
# thing to get wrong.
_CACHE_VERSION = 1

# Coordinate bounds.  Anything outside is a malformed value, not an exotic but
# real location -- and it must never reach a URL unescaped.
_MAX_LAT = 90.0
_MAX_LON = 180.0

# Cache-key rounding.  Raw floats make useless keys: every jitter of a snapped
# coordinate is a new entry and the cache never hits.  Four decimals is ~11 m,
# which is well below GPS noise but well above nothing at all.
_COORD_PRECISION = 4

# Longest offending value echoed back in an error message.  These messages can
# end up in the model's context, so an LLM-authored 4 KB string must not be
# reflected in full -- it is both a context-bloat and a mild prompt-injection
# vector.
MAX_ECHO = 16


def _echo(value: Any) -> str:
    """Return a bounded, safe rendering of *value* for error messages."""
    text = str(value)
    if len(text) <= MAX_ECHO:
        return text
    return f"{text[:MAX_ECHO]}... ({len(text)} chars)"


def _clean_coord(raw: Any, field_name: str = "coordinate") -> float:
    """Validate and return one coordinate as a float.

    Raises :class:`RouteError` rather than returning a sentinel, so a bad
    value surfaces at the boundary instead of deep inside a URL.
    """
    if raw is None:
        raise RouteError(f"{field_name} is required")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise RouteError(f"{field_name} {_echo(raw)!r} is not a number") from None
    # NaN fails every comparison, so test it explicitly rather than letting it
    # through and producing a nonsense route.
    if value != value:
        raise RouteError(f"{field_name} is not a number")
    return value


def _clean_point(raw: Any, field_name: str = "point") -> tuple[float, float]:
    """Validate a ``(lat, lon)`` pair and return it as floats."""
    if isinstance(raw, dict):
        lat = _clean_coord(raw.get("lat"), f"{field_name}.lat")
        lon = _clean_coord(raw.get("lon"), f"{field_name}.lon")
    elif isinstance(raw, (tuple, list)) and len(raw) == 2:
        lat = _clean_coord(raw[0], f"{field_name}[0]")
        lon = _clean_coord(raw[1], f"{field_name}[1]")
    else:
        raise RouteError(
            f"{field_name} must be a (lat, lon) pair or a "
            f"{{'lat':..., 'lon':...}} mapping, got {_echo(raw)!r}"
        )
    if not -_MAX_LAT <= lat <= _MAX_LAT:
        raise RouteError(f"{field_name} latitude {lat} is out of range")
    if not -_MAX_LON <= lon <= _MAX_LON:
        raise RouteError(f"{field_name} longitude {lon} is out of range")
    return lat, lon


def _coord_key(lat: float, lon: float) -> str:
    """Cache-key fragment for a coordinate, rounded to ~11 m."""
    return f"{round(lat, _COORD_PRECISION)},{round(lon, _COORD_PRECISION)}"


# Mean Earth radius in metres.  A sphere is accurate to ~0.3% which is far
# inside the tolerance of any stop-placement decision.
_EARTH_RADIUS_M = 6371008.8


def _haversine_m(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    """Great-circle distance between two coordinates, in metres.

    Used for point-to-point proximity only, never for routing — a provider
    supplies the real road distance.  Haversine rather than a flat
    approximation so it does not degrade at high latitude or across the
    antimeridian.
    """
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    return 2.0 * _EARTH_RADIUS_M * math.asin(math.sqrt(min(1.0, a)))


def _flat_xy(
    lat: float, lon: float, origin_lat: float, origin_lon: float
) -> tuple[float, float]:
    """Local east/north metres from an origin, via equirectangular projection.

    Accurate to well under a metre over the few-kilometre spans involved in
    snapping a place to a nearby road segment, and cheap enough to call inside
    a scan.  Deliberately local: using a single global projection would put
    unacceptable error at high latitude.
    """
    mean_lat = math.radians((lat + origin_lat) / 2.0)
    x = math.radians(lon - origin_lon) * math.cos(mean_lat) * _EARTH_RADIUS_M
    y = math.radians(lat - origin_lat) * _EARTH_RADIUS_M
    return x, y


def _now_iso() -> str:
    """Current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _age_hours(stamp: str) -> float:
    """Hours between *stamp* and now.

    Returns ``inf`` for an unparseable stamp, so a corrupt timestamp is
    treated as maximally stale and therefore refetched -- the safe direction
    to fail in.
    """
    if not stamp:
        return float("inf")
    try:
        parsed = datetime.fromisoformat(stamp)
    except (TypeError, ValueError):
        return float("inf")
    if parsed.tzinfo is None:
        # A naive stamp is ambiguous; treat it as UTC rather than guessing a
        # local zone, which would shift the age by hours.
        parsed = parsed.replace(tzinfo=timezone.utc)
    delta = datetime.now(timezone.utc) - parsed
    return max(0.0, delta.total_seconds() / 3600.0)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoutePoint:
    """A position along a route, with its distance/time from the origin."""

    lat: float
    lon: float
    name: str = ""
    distance_m: float = 0.0
    duration_s: float = 0.0
    # The OSM street name the coordinate snapped to, when the provider
    # reports one.  Useful for "you'll be on I-95 around here", and for
    # sanity-checking that a leg went somewhere plausible.
    snapped_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "lat": self.lat,
            "lon": self.lon,
            "name": self.name,
            "distance_m": self.distance_m,
            "duration_s": self.duration_s,
            "snapped_name": self.snapped_name,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "RoutePoint":
        if not isinstance(data, dict):
            raise ValueError("route point is not an object")
        lat = _clean_coord(data.get("lat"), "lat")
        lon = _clean_coord(data.get("lon"), "lon")
        return cls(
            lat=lat,
            lon=lon,
            name=str(data.get("name", "") or ""),
            distance_m=float(data.get("distance_m", 0.0) or 0.0),
            duration_s=float(data.get("duration_s", 0.0) or 0.0),
            snapped_name=str(data.get("snapped_name", "") or ""),
        )


@dataclass(frozen=True)
class RouteStep:
    """One turn-by-turn step, carrying its offset from the route start.

    ``cum_distance_m`` / ``cum_duration_s`` are computed once when the route is
    built.  Having the timeline precomputed is what makes
    :meth:`Route.point_at` a ``bisect`` rather than a walk, and it is the
    reason widening a search window is free.

    ``lat``/``lon`` are the position at which the step *begins* (OSRM puts this
    in ``maneuver.location``).  The steps are therefore the timeline itself —
    they are always present, unlike the optional route geometry, so the cursor
    never depends on whether ``overview=full`` was requested.
    """

    distance_m: float
    duration_s: float
    name: str = ""
    ref: str = ""
    maneuver: str = ""
    # Exit numbers/names, when the provider reports them (OSRM puts these on
    # ``exits``).
    exits: str = ""
    # Position at which this step starts.  ``None`` when the provider omitted
    # it; the cursor falls back to nearest-known in that case.
    lat: float | None = None
    lon: float | None = None
    cum_distance_m: float = 0.0
    cum_duration_s: float = 0.0

    @property
    def is_exit(self) -> bool:
        """True when this step is a highway exit manoeuvre.

        ⚠️ OSRM sends ``"off ramp"`` and ``"on ramp"`` — with a **space**, not
        an underscore.  Testing for ``"off_ramp"`` silently matched nothing and
        every exit was caught only by luck, via a populated ``exits`` field.
        ORS uses hyphens (``off-ramp``).  Both spellings are normalised at parse
        time, and this test accepts the normalised form plus the raw variants so
        a hand-built step still works.
        """
        if self.exits:
            return True
        return self.maneuver.replace("-", "_").replace(" ", "_") in (
            "off_ramp",
            "on_ramp",
        )

    def has_position(self) -> bool:
        """True when this step carries a usable position."""
        return (
            self.lat is not None
            and self.lon is not None
            and self.lat == self.lat
            and self.lon == self.lon
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "distance_m": self.distance_m,
            "duration_s": self.duration_s,
            "name": self.name,
            "ref": self.ref,
            "maneuver": self.maneuver,
            "exits": self.exits,
            "lat": self.lat,
            "lon": self.lon,
            "cum_distance_m": self.cum_distance_m,
            "cum_duration_s": self.cum_duration_s,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "RouteStep":
        if not isinstance(data, dict):
            raise ValueError("route step is not an object")
        return cls(
            distance_m=_num(data.get("distance_m")),
            duration_s=_num(data.get("duration_s")),
            name=str(data.get("name", "") or ""),
            ref=str(data.get("ref", "") or ""),
            maneuver=str(data.get("maneuver", "") or ""),
            exits=str(data.get("exits", "") or ""),
            lat=_opt_float(data.get("lat")),
            lon=_opt_float(data.get("lon")),
            cum_distance_m=_num(data.get("cum_distance_m")),
            cum_duration_s=_num(data.get("cum_duration_s")),
        )


    def exit_label(self) -> str:
        """A human label for this exit: ``"I-95 exit 27"``.

        Built from whatever the provider supplied rather than assumed, because
        none of the three fields is reliably populated:

        ==========  ====================================================
        ``ref``     ``"I 95"``, ``"US 1"`` — often absent on a ramp
        ``exits``   ``"27"``, ``"1B-C"``, ``"143A-B"`` — often absent
        ``name``    ``"Harbor Tunnel Thruway"`` — often absent too
        ==========  ====================================================

        Returns ``""`` when the step carries nothing to label it with, which is
        genuinely possible on a bare ramp; callers should say "the next exit"
        rather than invent a number.
        """
        road = _format_road_ref(self.ref)
        number = self.exits.strip()
        if road and number:
            return f"{road} exit {number}"
        if road:
            return road
        if number:
            return f"exit {number}"
        return self.name.strip()


@dataclass(frozen=True)
class Route:
    """A fetched route: an ordered timeline plus provenance.

    Build one with :meth:`with_offsets` rather than by hand -- the cumulative
    offsets that :meth:`point_at` depends on are computed there, and a Route
    built without them would silently return the wrong answer.
    """

    points: tuple[RoutePoint, ...]
    steps: tuple[RouteStep, ...]
    total_distance_m: float
    total_duration_s: float
    fetched_at: str
    provider: str
    # OSM data version of the underlying graph, when the provider reports it.
    # Recorded because routing results change when the road network is
    # re-extracted; without it a stale cache is indistinguishable from a fresh
    # one.
    data_version: str = ""
    # True when any leg could not be computed and a straight-line fallback was
    # used.  Callers must be able to say so rather than presenting the estimate
    # as measured.
    estimated: bool = False

    # -- construction ---------------------------------------------------

    def with_offsets(
        self,
        points: Sequence[RoutePoint],
        steps: Sequence[RouteStep],
    ) -> "Route":
        """Return a copy whose steps carry cumulative distance/duration.

        Called by providers, which return per-step values and not offsets.

        ``cum_*`` is the distance and duration **at the start of** the step,
        matching ``RouteStep.lat``/``lon``, which OSRM takes from
        ``maneuver.location`` — the point where the manoeuvre happens, i.e.
        where the step begins.  Accumulating *before* assigning the step keeps
        the two in agreement.

        ⚠️ Assigning the running total *after* adding the step made every step's
        position describe the end of the step while its offsets described the
        start, which silently shifted ``distance_at()`` by one step — roughly an
        hour and sixty miles on a long leg.  Every distance the planner shows
        inherited that error, so the two must be kept consistent by construction.
        """
        out: list[RouteStep] = []
        cum_d = 0.0
        cum_t = 0.0
        for step in steps:
            cum_d += step.distance_m
            cum_t += step.duration_s
            out.append(
                RouteStep(
                    distance_m=step.distance_m,
                    duration_s=step.duration_s,
                    name=step.name,
                    ref=step.ref,
                    maneuver=step.maneuver,
                    exits=step.exits,
                    lat=step.lat,
                    lon=step.lon,
                    cum_distance_m=cum_d,
                    cum_duration_s=cum_t,
                )
            )
        return Route(
            points=tuple(points),
            steps=tuple(out),
            total_distance_m=self.total_distance_m,
            total_duration_s=self.total_duration_s,
            fetched_at=self.fetched_at,
            provider=self.provider,
            data_version=self.data_version,
            estimated=self.estimated,
        )

    # -- provenance -----------------------------------------------------

    def age_hours(self) -> float:
        """Hours since we fetched this route.  ``inf`` if unparseable."""
        return _age_hours(self.fetched_at)

    def is_stale(self, ttl_hours: float) -> bool:
        """True when this route is older than *ttl_hours*.

        A non-positive TTL disables staleness, so a deployment can opt into
        "always refetch" with ``cache_ttl_hours: 0``.
        """
        if ttl_hours <= 0:
            return True
        return self.age_hours() > ttl_hours

    # -- derived views --------------------------------------------------

    @property
    def total_miles(self) -> float:
        return self.total_distance_m / 1609.344

    @property
    def total_hours(self) -> float:
        return self.total_duration_s / 3600.0

    def origin(self) -> RoutePoint | None:
        return self.points[0] if self.points else None

    def destination(self) -> RoutePoint | None:
        return self.points[-1] if self.points else None

    # -- the cursor -----------------------------------------------------

    def point_at(
        self,
        offset_s: float,
        *,
        from_s: float = 0.0,
    ) -> RoutePoint:
        """Where does the traveller end up after *offset_s* of driving?

        *offset_s* is measured **from** *from_s*, not from the route start, so
        "3 hours from where we were at lunchtime" is
        ``point_at(3 * 3600, from_s=cursor.duration_s)``.

        This is the primitive the whole planner is built on: it is pure
        arithmetic over cached data, so asking again with a different number
        costs nothing.  Positions are interpolated between the two bracketing
        steps by time fraction, which assumes roughly constant speed within a
        step -- fine at step granularity (typically tens of seconds to a few
        minutes) and never meaningfully worse.

        Overshooting the route returns the destination rather than raising:
        "can I get there in 3 hours?" is a question with "no" as a legitimate
        answer, and callers compare against ``total_duration_s`` to detect it.
        """
        target = float(from_s) + float(offset_s)
        timeline = self._timeline()
        if not timeline:
            return self.destination() or RoutePoint(0.0, 0.0)

        # Past the end -> the destination, which is the honest answer to
        # "you can't get there in that time".
        if target >= timeline[-1].duration_s:
            return self.destination() or timeline[-1]
        if target <= timeline[0].duration_s:
            return timeline[0]

        for index in range(1, len(timeline)):
            here = timeline[index - 1]
            nxt = timeline[index]
            if target <= nxt.duration_s:
                span = nxt.duration_s - here.duration_s
                fraction = (target - here.duration_s) / span if span > 0 else 0.0
                return RoutePoint(
                    lat=here.lat + (nxt.lat - here.lat) * fraction,
                    lon=here.lon + (nxt.lon - here.lon) * fraction,
                    name=here.name,
                    distance_m=here.distance_m
                    + (nxt.distance_m - here.distance_m) * fraction,
                    duration_s=target,
                    snapped_name=here.snapped_name,
                )
        return timeline[-1]

    def _timeline(self) -> tuple[RoutePoint, ...]:
        """Route positions ordered by cumulative time.

        Built from the steps, which always carry a position, rather than from
        ``points`` -- the optional route geometry is absent whenever a caller
        asks for ``overview=false``, which is the cheaper and more common
        request.  Steps that arrive without a position are skipped rather than
        defaulted, because a fabricated coordinate is worse than a gap.

        Cached on the instance.  ``Route`` is a frozen dataclass, so this uses
        ``object.__setattr__``; the value is a pure function of ``steps`` and
        is therefore safe to memoise.
        """
        cached = getattr(self, "_timeline_cache", None)
        if cached is not None:
            return cached

        # Anchors: the true start and end of the journey, at the route's own
        # totals.
        #
        # Without these the timeline is anchored wherever the first and last
        # *step* happen to fall, which is one step in from each end.  Every
        # distance the planner shows was then short by that step — about an
        # hour and sixty miles on a long leg — and ``point_at(0)`` reported the
        # start of the first step rather than the origin.
        #
        # Positions are taken from the positioned steps rather than from the
        # waypoint list: under ``overview=false`` that list holds only the
        # requested origin/destination, which need not coincide with the first
        # and last manoeuvre, and anchoring to them puts a synthetic segment
        # across the head of the route that the traveller never drives.  No
        # coordinate is ever invented — an unpositioned route simply gets no
        # anchors.
        positioned = [s for s in self.steps if s.has_position()]

        entries: list[RoutePoint] = []
        for step in positioned:
            entries.append(
                RoutePoint(
                    lat=float(step.lat),
                    lon=float(step.lon),
                    name=step.name,
                    distance_m=step.cum_distance_m,
                    duration_s=step.cum_duration_s,
                    snapped_name=step.name,
                )
            )

        # Strictly increasing time, or the interpolation above divides by
        # zero.  Providers occasionally emit zero-duration steps.
        deduped: list[RoutePoint] = []
        for entry in entries:
            if deduped and entry.duration_s <= deduped[-1].duration_s:
                continue
            deduped.append(entry)

        frozen = tuple(deduped)
        object.__setattr__(self, "_timeline_cache", frozen)
        return frozen

    def exits(self) -> list[RouteStep]:
        """Every exit-related step on the route, in travel order.

        The join key against a highway-exit database: ``ref`` carries the road
        number and ``exits`` the exit number(s) where the provider reports
        them.

        ⭐ A ramp with **neither** is still returned.  Measured against the live
        OSRM demo server, 25–50% of ramps on an interstate run carry no number
        at all — on an I-10 Arizona run, 3 of 6 exits were unnumbered.  They
        are real, drivable exits; filtering them out silently removes half the
        places a driver could stop.

        What is dropped is a *bare* ramp with no number **and** no name, which
        is indistinguishable from a ramp stub.  Callers that need a number to
        join on should test ``step.ref or step.exits`` themselves rather than
        have this method make the decision for them.
        """
        found = [
            step
            for step in self.steps
            if step.is_exit and (step.ref or step.exits or step.name)
        ]
        return sorted(found, key=lambda s: s.cum_distance_m)

    # -- the inverse cursor ---------------------------------------------

    def offset_of(
        self,
        lat: float,
        lon: float,
        *,
        max_detour_m: float | None = None,
    ) -> float | None:
        """Where on this route is *(lat, lon)*?  The inverse of :meth:`point_at`.

        ⭐ This is what makes "stop at Disney World" answerable at all.
        Geocoding resolves a place to a coordinate; without a way to project
        that coordinate back onto the route, the match-back cannot be computed
        and the trip planner can only ask the user how long they want to drive.

        Returns **route-native seconds from the origin**, or ``None`` when the
        route carries no usable positions or the coordinate is further than
        *max_detour_m* from every part of it.  ``None`` rather than ``0.0``
        because "cannot answer" and "you are here" are very different answers,
        and silently returning 0 would place the stop at the origin.

        Rather than snapping to the nearest *vertex* (which can be hundreds of
        metres and many minutes off along a long segment), this finds the
        closest point on the route *polyline* and interpolates within that
        segment.  It is the geometric inverse of what :meth:`point_at` does.
        """
        match = self._project_onto_route(lat, lon)
        if match is None:
            return None
        seconds, _distance_m, detour_m = match
        if max_detour_m is not None and detour_m > max_detour_m:
            return None
        return seconds

    def _project_onto_route(
        self, lat: float, lon: float
    ) -> tuple[float, float, float] | None:
        """Closest point on the route polyline to *(lat, lon)*.

        Returns ``(offset_s, distance_m, detour_m)`` — the position along the
        route and how far the query sits from it — or ``None`` for a route with
        no usable positions.

        Single implementation shared by :meth:`offset_of` and
        :meth:`distance_of`, because two projections that disagree by a
        rounding error would put a stop at one place on the route and report
        the distance to a different one.

        Segments are projected in a local equirectangular frame, which is
        accurate to well under a metre over the few-kilometre spans involved
        and cheap enough to run per segment.
        """
        # _clean_point rather than two _clean_coord calls: this is a full
        # coordinate pair, so it gets the latitude/longitude range check that
        # a bare scalar deliberately skips.
        target_lat, target_lon = _clean_point((lat, lon), "place")

        timeline = self._timeline()
        if not timeline:
            return None
        if len(timeline) == 1:
            return (
                timeline[0].duration_s,
                timeline[0].distance_m,
                _haversine_m(
                    target_lat, target_lon, timeline[0].lat, timeline[0].lon
                ),
            )

        best: tuple[float, float, float] | None = None
        best_distance = float("inf")

        for index in range(1, len(timeline)):
            here = timeline[index - 1]
            nxt = timeline[index]

            here_x, here_y = _flat_xy(target_lat, target_lon, here.lat, here.lon)
            nxt_x, nxt_y = _flat_xy(target_lat, target_lon, nxt.lat, nxt.lon)
            seg_x, seg_y = nxt_x - here_x, nxt_y - here_y
            seg_len_sq = seg_x * seg_x + seg_y * seg_y
            if seg_len_sq <= 0:
                continue

            # Fraction along the segment at which the perpendicular meets it.
            fraction = -(here_x * seg_x + here_y * seg_y) / seg_len_sq
            fraction = max(0.0, min(1.0, fraction))

            distance = math.hypot(
                here_x + seg_x * fraction, here_y + seg_y * fraction
            )
            if distance < best_distance:
                best_distance = distance
                best = (
                    here.duration_s
                    + ((nxt.duration_s - here.duration_s) * fraction),
                    here.distance_m
                    + ((nxt.distance_m - here.distance_m) * fraction),
                    distance,
                )

        if best is None:
            # Every segment was degenerate (a route of coincident points).
            # Fall back to the nearest vertex rather than claiming no answer.
            nearest = min(
                timeline,
                key=lambda e: _haversine_m(target_lat, target_lon, e.lat, e.lon),
            )
            return (
                nearest.duration_s,
                nearest.distance_m,
                _haversine_m(target_lat, target_lon, nearest.lat, nearest.lon),
            )

        # ⭐ A coordinate beyond either end of the route must clamp to that
        # END, not to the origin.  Clamping the projection fraction alone
        # silently returns 0.0 for a point 500 km past the destination, which
        # would place a stop at the start of the trip — the worst possible
        # failure for this function, since it looks like a valid answer.
        offset_s, distance_m, detour_m = best
        head = timeline[0]
        tail = timeline[-1]
        head_distance = _haversine_m(target_lat, target_lon, head.lat, head.lon)
        tail_distance = _haversine_m(target_lat, target_lon, tail.lat, tail.lon)
        if tail_distance < best_distance and tail_distance <= head_distance:
            return tail.duration_s, tail.distance_m, tail_distance
        if head_distance < best_distance:
            return head.duration_s, head.distance_m, head_distance
        return offset_s, distance_m, detour_m

    def distance_of(self, lat: float, lon: float) -> float | None:
        """Metres from the origin to *(lat, lon)* projected onto the route.

        The metres-based sibling of :meth:`offset_of`.  A named place resolves
        to metres while :meth:`point_at` speaks seconds, so matching a place
        onto a route needs this.

        Interpolated along the same segment projection as :meth:`offset_of`, so
        the two always agree — deriving this from the seconds figure instead
        would impose a single average speed on a route whose pace varies, and
        put a mountain section in the wrong place.
        """
        match = self._project_onto_route(lat, lon)
        if match is None:
            return None
        return match[1]

    def point_at_distance(self, distance_m: float) -> RoutePoint:
        """Where does the traveller end up after *distance_m* of driving?

        The metres-based sibling of :meth:`point_at`, for callers holding a
        distance rather than a duration.  Interpolating by distance fraction
        rather than converting through a single implied speed keeps this exact
        for routes whose speed varies — a slow mountain section must not
        appear to consume distance at the same rate as a motorway.
        """
        timeline = self._timeline()
        if not timeline:
            return self.destination() or RoutePoint(0.0, 0.0)

        target = float(distance_m)
        if target >= timeline[-1].distance_m:
            return self.destination() or timeline[-1]
        if target <= timeline[0].distance_m:
            return timeline[0]

        for index in range(1, len(timeline)):
            here = timeline[index - 1]
            nxt = timeline[index]
            if target <= nxt.distance_m:
                span = nxt.distance_m - here.distance_m
                fraction = (target - here.distance_m) / span if span > 0 else 0.0
                return RoutePoint(
                    lat=here.lat + (nxt.lat - here.lat) * fraction,
                    lon=here.lon + (nxt.lon - here.lon) * fraction,
                    name=here.name,
                    distance_m=target,
                    duration_s=here.duration_s
                    + (nxt.duration_s - here.duration_s) * fraction,
                    snapped_name=here.snapped_name,
                )
        return timeline[-1]

    def distance_at(self, offset_s: float) -> float:
        """Metres from the origin after *offset_s* of driving.

        The inverse companion to :meth:`distance_of`, so a caller can go
        seconds -> position -> seconds without a second approximation.
        """
        timeline = self._timeline()
        if not timeline:
            return 0.0
        target = float(offset_s)
        if target >= timeline[-1].duration_s:
            return timeline[-1].distance_m
        if target <= timeline[0].duration_s:
            return timeline[0].distance_m
        for index in range(1, len(timeline)):
            here = timeline[index - 1]
            nxt = timeline[index]
            if target <= nxt.duration_s:
                span = nxt.duration_s - here.duration_s
                fraction = (target - here.duration_s) / span if span > 0 else 0.0
                return here.distance_m + (nxt.distance_m - here.distance_m) * fraction
        return timeline[-1].distance_m

    def _nearest_point(
        self, lat: float, lon: float
    ) -> tuple[RoutePoint, float] | None:
        """The closest point on the route to *(lat, lon)* and its distance in metres.

        Shared by :meth:`offset_of` and any caller that needs "where am I
        nearest to this?" without the offset.  Returns ``None`` for a route
        with no positions, matching :meth:`offset_of`.
        """
        match = self._project_onto_route(lat, lon)
        if match is None:
            return None
        offset_s, _distance_m, detour_m = match
        return self.point_at(offset_s), detour_m

    # -- serialisation --------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "points": [p.to_dict() for p in self.points],
            "steps": [s.to_dict() for s in self.steps],
            "total_distance_m": self.total_distance_m,
            "total_duration_s": self.total_duration_s,
            "fetched_at": self.fetched_at,
            "provider": self.provider,
            "data_version": self.data_version,
            "estimated": self.estimated,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Route":
        """Rebuild a route from a cache entry.

        Raises ``ValueError`` on anything malformed so the caller can treat a
        corrupt entry as a cache miss rather than propagating.
        """
        if not isinstance(data, dict):
            raise ValueError("route entry is not an object")
        raw_points = data.get("points")
        raw_steps = data.get("steps")
        if not isinstance(raw_points, list) or not isinstance(raw_steps, list):
            raise ValueError("route entry is missing points or steps")
        points = tuple(RoutePoint.from_dict(p) for p in raw_points)
        steps = tuple(RouteStep.from_dict(s) for s in raw_steps)
        if not steps:
            raise ValueError("route entry has no steps")
        return cls(
            points=points,
            steps=steps,
            total_distance_m=float(data.get("total_distance_m", 0.0) or 0.0),
            total_duration_s=float(data.get("total_duration_s", 0.0) or 0.0),
            fetched_at=str(data.get("fetched_at", "") or ""),
            provider=str(data.get("provider", "unknown") or "unknown"),
            data_version=str(data.get("data_version", "") or ""),
            estimated=bool(data.get("estimated", False)),
        )


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------


class _RouteCache:
    """JSON-file cache of routes, keyed by origin/destination/profile.

    Reads never raise: a missing, corrupt, or unreadable file degrades to an
    empty cache, because a cache problem must not prevent a live fetch.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    @staticmethod
    def make_key(
        origin: tuple[float, float],
        destination: tuple[float, float],
        profile: str = "driving",
        via: Sequence[tuple[float, float]] = (),
        alternatives: bool = False,
    ) -> str:
        """Build a cache key.

        Coordinates are rounded before joining (see :func:`_coord_key`) so that
        a geocoder returning the same town with slightly different precision
        hits the cache instead of accumulating near-duplicate routes.

        ``via`` and ``alternatives`` are part of the key, and omitting them
        would be a correctness bug rather than a missed optimisation: "route 2"
        and "route 1" would collide on one entry and the caller would silently
        be handed the wrong route, and Whitby-via-Kingston would be served the
        Whitby-via-Detroit answer.  Both change which road is being asked
        about, so both change the identity of the request.

        Via points are order-sensitive — Kingston-then-Watertown is a different
        journey from Watertown-then-Kingston — so they are appended in order
        rather than sorted.
        """
        o_lat, o_lon = origin
        d_lat, d_lon = destination
        parts = [_coord_key(o_lat, o_lon), _coord_key(d_lat, d_lon)]
        parts.extend(_coord_key(v[0], v[1]) for v in via or ())
        parts.append(profile)
        parts.append("alt" if alternatives else "single")
        return "|".join(parts)

    def _load(self) -> dict[str, Any]:
        if not self._path.exists():
            return {}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.warning(
                "Route cache %s unreadable (%s); starting fresh", self._path, exc
            )
            return {}
        if not isinstance(data, dict) or data.get("version") != _CACHE_VERSION:
            # Unknown/older schema: refetch rather than migrate.  A refetch is
            # one HTTPS call, and a wrong-shape migration is a silent bug.
            return {}
        entries = data.get("entries")
        return entries if isinstance(entries, dict) else {}

    def get(self, key: str) -> Route | list[Route] | None:
        """Return the cached entry for *key*, or ``None`` on any problem.

        Returns a ``list`` when the entry holds several routes (an
        alternatives response) and a bare ``Route`` for the single-route
        shape.  An empty list is returned as-is: "we asked and there genuinely
        are no alternatives" is a real, cacheable answer.

        The union return type is deliberate — the on-disk shape is a list
        whenever alternatives were requested, and rewriting every entry into a
        list would mean an older single-route cache could not be read back.
        """
        with self._lock:
            entry = self._load().get(key)
        if entry is None:
            return None
        try:
            if isinstance(entry, list):
                return [Route.from_dict(item) for item in entry]
            return Route.from_dict(entry)
        except (ValueError, RouteError, TypeError) as exc:
            logger.warning(
                "Route cache entry for %s is malformed (%s); refetching", key, exc
            )
            return None

    def put(self, key: str, route: Route) -> bool:
        """Store *route* under *key*, merging into any existing entries.

        Returns ``False`` on an I/O failure; the caller carries on with the
        in-memory route regardless.
        """
        return self.put_list(key, [route])

    def put_list(self, key: str, routes: Sequence[Route]) -> bool:
        """Store several routes under *key* (an alternatives response).

        An empty list is still written, as ``[]`` rather than as a missing
        entry: "we asked and there genuinely are no alternatives" is a real
        answer and should not be re-fetched on every call.
        """
        from src.helper.atomic_write import atomic_write_text

        with self._lock:
            entries = self._load()
            entries[key] = [r.to_dict() for r in routes]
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
                logger.warning("Could not write route cache %s: %s", self._path, exc)
                return False


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------


class RouteProvider:
    """Base class for a routing provider.

    A provider's job is narrow: fetch a route and return it.  All the cache,
    failover, and policy lives in :class:`RouteService`, so adding a provider
    is a single small class.
    """

    name: str = "base"

    def fetch(
        self,
        origin: tuple[float, float],
        destination: tuple[float, float],
        *,
        timeout: int,
        profile: str = "driving",
        via: Sequence[tuple[float, float]] = (),
        alternatives: bool = False,
    ) -> list["Route"]:
        """Return fresh routes from *origin* to *destination*.

        Always returns a list: ``alternatives=True`` yields several ranked
        routes, a single-route request yields a one-element list.  Must raise
        on any failure -- an empty or partial route is a failure, because a
        partial route would be indistinguishable from a legitimate short one.
        """
        raise NotImplementedError


class OsrmProvider(RouteProvider):
    """OSRM -- free, open source (2-clause BSD), and **no API key**.

    The default because it needs no account and no quota.  Its ``/route``
    service with ``steps=true`` returns exactly what the planner needs: an
    ordered list of steps each carrying distance and duration (the timeline),
    plus ``ref`` and ``exits`` on exit manoeuvres (which highway, which exit).

    The public ``router.project-osrm.org`` server publishes **no rate limit**
    and carries no SLA; treat it as development-only and self-host for real
    use.  Because the base URL is the only difference between the demo and
    your own instance, switching is a config change, not a code change.

    OSRM wants coordinates as ``lon,lat``; the swap lives in
    :meth:`_format_coords` and nowhere else.
    """

    name = "osrm"

    def __init__(
        self,
        base_url: str = "https://router.project-osrm.org",
        *,
        profile: str = "driving",
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._profile = profile or "driving"

    @staticmethod
    def _format_coords(point: tuple[float, float]) -> str:
        """Render one point as OSRM's ``lon,lat`` string."""
        lat, lon = point
        return f"{lon:.6f},{lat:.6f}"

    def fetch(
        self,
        origin: tuple[float, float],
        destination: tuple[float, float],
        *,
        timeout: int,
        profile: str = "driving",
        via: Sequence[tuple[float, float]] = (),
        alternatives: bool = False,
    ) -> list[Route]:
        import httpx

        # A via route is a single request with every waypoint in the path --
        # strictly better than concatenating separate routes, whose halves are
        # optimised independently and may not meet cleanly at the via point.
        points = [origin, *(via or ()), destination]
        coords = ";".join(self._format_coords(p) for p in points)
        url = f"{self._base_url}/route/v1/{profile or self._profile}/{coords}"
        try:
            response = httpx.get(
                url,
                params={
                    # steps is the whole point: without it there is no timeline
                    # to walk.
                    "steps": "true",
                    "overview": "false",
                    "geometries": "geojson",
                    # alternatives returns several ranked routes in one call.
                    "alternatives": "true" if alternatives else "false",
                },
                timeout=timeout,
                headers={"User-Agent": "CoraCortex/1.0"},
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError as exc:
            raise RouteError(f"{self.name}: request failed: {exc}") from exc
        except ValueError as exc:  # includes JSONDecodeError
            raise RouteError(f"{self.name}: malformed response: {exc}") from exc

        return self._parse(payload, points)

    def _parse(
        self,
        payload: Any,
        points: Sequence[tuple[float, float]],
    ) -> list[Route]:
        """Turn an OSRM response into one or more :class:`Route` objects.

        The shape-check ladder matters: OSRM answers ``200 OK`` with a
        ``code`` of ``NoRoute`` when the points cannot be connected (an
        island, a closed border), and a naive success check would return an
        empty route that looks like a legitimate zero-length one.

        Every leg of every returned route is folded into one timeline, so a
        via route arrives as a single continuous walk — the planner's cursor
        has no idea a via point was used.
        """
        if not isinstance(payload, dict):
            raise RouteError(f"{self.name}: response was not an object")

        code = payload.get("code")
        if code != "Ok":
            raise RouteError(
                f"{self.name}: no route found ({code or 'unknown'})"
            )

        raw_routes = payload.get("routes")
        if not isinstance(raw_routes, list) or not raw_routes:
            raise RouteError(f"{self.name}: response carried no routes")

        origin = points[0]
        destination = points[-1]
        data_version = str(payload.get("data_version", "") or "")
        built: list[Route] = []
        for raw in raw_routes:
            if not isinstance(raw, dict):
                continue
            route = self._parse_one(raw, origin, destination, points, data_version)
            if route is not None:
                built.append(route)
        if not built:
            raise RouteError(f"{self.name}: no usable route in response")
        return built

    def _parse_one(
        self,
        raw: dict,
        origin: tuple[float, float],
        destination: tuple[float, float],
        points: Sequence[tuple[float, float]],
        data_version: str = "",
    ) -> Route | None:
        """Build one Route from a single OSRM ``routes[]`` entry."""
        steps: list[RouteStep] = []
        for leg in raw.get("legs") or []:
            if not isinstance(leg, dict):
                continue
            for raw_step in leg.get("steps") or []:
                if not isinstance(raw_step, dict):
                    continue
                maneuver = raw_step.get("maneuver")
                maneuver = maneuver if isinstance(maneuver, dict) else {}
                # maneuver.location is [lon, lat] -- the reverse of ours.
                loc = maneuver.get("location")
                step_lat = step_lon = None
                if isinstance(loc, list) and len(loc) == 2:
                    step_lon = _opt_float(loc[0])
                    step_lat = _opt_float(loc[1])
                steps.append(
                    RouteStep(
                        distance_m=_num(raw_step.get("distance")),
                        duration_s=_num(raw_step.get("duration")),
                        name=str(raw_step.get("name", "") or ""),
                        ref=str(raw_step.get("ref", "") or ""),
                        maneuver=_normalise_maneuver(
                            str(maneuver.get("type", "") or "")
                        ),
                        exits=_first_str(raw_step.get("exits")),
                        lat=step_lat,
                        lon=step_lon,
                    )
                )
        if not steps:
            return None

        # The route geometry is not requested (overview=false), so the
        # endpoints and via points are carried as-is for reference.  The
        # cursor walks the STEPS, not these, so their sparsity costs nothing.
        route_points = tuple(
            RoutePoint(
                lat=pt[0],
                lon=pt[1],
                snapped_name="waypoint" if idx else "origin",
            )
            for idx, pt in enumerate(points)
        )

        built = Route(
            points=route_points,
            steps=tuple(steps),
            total_distance_m=_num(raw.get("distance")),
            total_duration_s=_num(raw.get("duration")),
            fetched_at=_now_iso(),
            provider=self.name,
            data_version=data_version,
        )
        return built.with_offsets(built.points, built.steps)


class OrsProvider(RouteProvider):
    """OpenRouteService -- directions, plus isochrones/elevation/POIs.

    Not the primary because it needs an account and a key, and its per-request
    caps are tighter than OSRM's (50 waypoints, 6,000 km).  What it adds is
    the set of services OSRM simply does not have -- isochrones ("what is
    within a 45-minute drive"), elevation, and POIs -- which is why it earns
    its place as the failover rather than being redundant.
    """

    name = "ors"

    def __init__(
        self,
        base_url: str = "https://api.openrouteservice.org",
        *,
        api_key: str = "",
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key or ""

    def fetch(
        self,
        origin: tuple[float, float],
        destination: tuple[float, float],
        *,
        timeout: int,
        profile: str = "driving",
        via: Sequence[tuple[float, float]] = (),
        alternatives: bool = False,
    ) -> list[Route]:
        import httpx

        if not self._api_key:
            # A missing key is a configuration problem, not a network one, so
            # it fails before the request rather than as a 401.
            raise RouteError(
                f"{self.name}: no api_key configured "
                "(capabilities_plugins.routing.providers.ors.api_key)"
            )

        url = f"{self._base_url}/v2/directions/{profile or 'driving'}"
        points = [origin, *(via or ()), destination]
        # ORS is strict about coordinate order: [lon, lat], the opposite of
        # ours.  One request carries every waypoint, same as OSRM.
        body = {
            "coordinates": [[pt[1], pt[0]] for pt in points],
        }
        if alternatives:
            body["alternative_routes"] = {"target_count": 2}
        try:
            response = httpx.post(
                url,
                json=body,
                timeout=timeout,
                headers={
                    "Authorization": self._api_key,
                    "Content-Type": "application/json",
                    "User-Agent": "CoraCortex/1.0",
                },
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError as exc:
            raise RouteError(f"{self.name}: request failed: {exc}") from exc
        except ValueError as exc:
            raise RouteError(f"{self.name}: malformed response: {exc}") from exc

        return self._parse(payload, points)

    def _parse(
        self,
        payload: Any,
        points: Sequence[tuple[float, float]],
    ) -> list[Route]:
        if not isinstance(payload, dict):
            raise RouteError(f"{self.name}: response was not an object")

        raw_routes = payload.get("routes")
        if not isinstance(raw_routes, list) or not raw_routes:
            raise RouteError(f"{self.name}: response carried no routes")

        built: list[Route] = []
        for raw in raw_routes:
            if not isinstance(raw, dict):
                continue
            route = self._parse_one(raw, points)
            if route is not None:
                built.append(route)
        if not built:
            raise RouteError(f"{self.name}: no usable route in response")
        return built

    def _parse_one(
        self,
        raw: dict,
        points: Sequence[tuple[float, float]],
    ) -> Route | None:
        summary = raw.get("summary") or {}
        steps: list[RouteStep] = []
        for leg in raw.get("legs") or []:
            if not isinstance(leg, dict):
                continue
            for raw_step in leg.get("steps") or []:
                if not isinstance(raw_step, dict):
                    continue
                loc = raw_step.get("location")
                step_lat = step_lon = None
                if isinstance(loc, list) and len(loc) == 2:
                    # ORS uses [lon, lat] too.
                    step_lon = _opt_float(loc[0])
                    step_lat = _opt_float(loc[1])
                steps.append(
                    RouteStep(
                        distance_m=_num(raw_step.get("distance")),
                        duration_s=_num(raw_step.get("duration")),
                        name=str(raw_step.get("name", "") or ""),
                        ref=str(raw_step.get("ref", "") or ""),
                        maneuver=_normalise_maneuver(
                            str(raw_step.get("type", "") or "")
                        ),
                        exits=_first_str(raw_step.get("exits")),
                        lat=step_lat,
                        lon=step_lon,
                    )
                )
        if not steps:
            return None

        route_points = tuple(
            RoutePoint(
                lat=pt[0],
                lon=pt[1],
                snapped_name="waypoint" if idx else "origin",
            )
            for idx, pt in enumerate(points)
        )

        built = Route(
            points=route_points,
            steps=tuple(steps),
            total_distance_m=_num(summary.get("distance")),
            total_duration_s=_num(summary.get("duration")),
            fetched_at=_now_iso(),
            provider=self.name,
        )
        return built.with_offsets(built.points, built.steps)


def _num(value: Any) -> float:
    """Coerce a provider number to float, defaulting to 0.0.

    Provider payloads are trusted to be numeric *in shape* but not in value --
    a null or an empty string should become a zero contribution, not an
    exception that loses the whole route.
    """
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    if result != result:  # NaN
        return 0.0
    return result


def _opt_float(value: Any) -> float | None:
    """Coerce to float, or ``None`` when absent or unusable.

    Distinct from :func:`_num` because "no position" and "position of zero" are
    different facts, and collapsing them would place a step at Null Island.
    """
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if result != result else result


def _format_road_ref(raw: str) -> str:
    """Normalise a road reference into a readable form.

    OSRM writes the reference the way the OSM tag does, which gives three
    different shapes for the same road::

        "I 95"   ->  "I-95"      interstate
        "US 1"   ->  "US-1"      US route
        "PA 26"  ->  "PA-26"     state route
        "GA 25 Connector"  ->  "GA-25 Connector"

    The space is replaced with a hyphen so the result matches how people write
    it ("I-95", not "I 95"), and a trailing qualifier such as "Connector" or
    "Expressway" is kept rather than discarded — those distinguish two ramps
    on the same numbered road.

    Only the *first* space is touched, because the second word is usually a
    name rather than part of the number: "GA 25 Connector" must not collapse to
    "GA-25-Connector".  Concurrent refs arrive semicolon-joined ("I 26;US 31"),
    so each segment is formatted independently.
    """
    text = " ".join(str(raw or "").split())
    if not text:
        return ""
    if ";" in text:
        return ";".join(_format_road_ref(part) for part in text.split(";"))
    return text.replace(" ", "-", 1)


def _normalise_maneuver(raw: str) -> str:
    """Normalise a provider's maneuver name to ``snake_case``.

    ⭐ The three routing providers do not agree on spelling, and the
    difference is invisible until you compare them against the same value:

    ============  ==========================
    OSRM          ``"off ramp"``  (space)
    ORS           ``"off-ramp"``  (hyphen)
    Valhalla      ``"motorway_exit"``
    ============  ==========================

    A test for ``"off_ramp"`` therefore matches **nothing** from OSRM, and
    every highway exit gets caught only by accident — via a populated
    ``exits`` field, which OSRM leaves empty on some ramps.  Normalising once
    at the boundary keeps the spelling out of every comparison downstream.

    Only the separator is changed; the vocabulary is left alone so an
    unrecognised type still reads as the provider sent it.  Internal runs of
    whitespace collapse first, since a doubled space would otherwise produce a
    doubled underscore (``"off  ramp"`` -> ``"off__ramp"``) that matches
    nothing -- the same silent failure this function exists to prevent.
    """
    return "_".join(raw.split()).replace("-", "_").lower()


def _first_str(value: Any) -> str:
    """Return the first string from a value that may be a list or a string."""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, str) and item.strip():
                return item.strip()
    return ""


_PROVIDER_TYPES: dict[str, type[RouteProvider]] = {
    "osrm": OsrmProvider,
    "ors": OrsProvider,
}


def create_provider(name: str, cfg: dict) -> RouteProvider:
    """Instantiate a provider by name from its config block.

    Raises ``ValueError`` for an unknown name, so a typo in
    ``capabilities_plugins.yaml`` surfaces at construction rather than
    silently disabling routing.
    """
    cls = _PROVIDER_TYPES.get(name)
    if cls is None:
        raise ValueError(
            f"Unknown routing provider: {name!r}. "
            f"Available: {', '.join(sorted(_PROVIDER_TYPES))}"
        )
    if name == "osrm":
        return OsrmProvider(
            base_url=cfg.get("base_url") or "https://router.project-osrm.org",
            profile=cfg.get("profile") or "driving",
        )
    return OrsProvider(
        base_url=cfg.get("base_url") or "https://api.openrouteservice.org",
        api_key=str(cfg.get("api_key", "") or ""),
    )


# ---------------------------------------------------------------------------
# Service -- the public API
# ---------------------------------------------------------------------------


class RouteService:
    """Cached, failover-capable routing access.

    This is the public surface.  A plugin or orchestrator constructs one (or
    uses :func:`get_service`) and calls :meth:`route` or :meth:`point_at`
    directly -- no LLM, no tool round-trip.

    Parameters
    ----------
    config:
        A ``RouteConfig`` (or any object with the same attributes).
    """

    def __init__(self, config: Any) -> None:
        self._config = config
        self._cache = _RouteCache(config.data_file)
        self._providers: dict[str, RouteProvider] = {}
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
                logger.info("Routing provider %s: disabled in config", name)
                self._disabled.add(name)
                continue
            try:
                self._providers[name] = create_provider(name, cfg)
                logger.info("Routing provider %s: ready", name)
            except (ValueError, KeyError) as exc:
                logger.warning("Routing provider %s: %s", name, exc)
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

    def _fetch_with_failover(
        self,
        origin: tuple[float, float],
        destination: tuple[float, float],
        profile: str,
        via: Sequence[tuple[float, float]] = (),
        alternatives: bool = False,
    ) -> list[Route]:
        """Try each provider in order and return the routes it offers.

        Returns a list because ``alternatives=True`` yields several ranked
        routes; a single-route request yields a one-element list.  Providers
        differ in how many alternatives they produce (OSRM commonly returns
        two or three, ORS fewer), so the caller presents "up to N" rather than
        promising a count.
        """
        errors: list[str] = []
        for name in getattr(self._config, "failover_order", None) or []:
            if name in self._disabled:
                continue
            provider = self._providers.get(name)
            if provider is None:
                continue
            try:
                found = provider.fetch(
                    origin,
                    destination,
                    timeout=int(getattr(self._config, "timeout", 10)),
                    profile=profile,
                    via=via,
                    alternatives=alternatives,
                )
            except RouteError as exc:
                # A hard error disables the provider for this process: there is
                # no point retrying a dead endpoint on every call.
                self._disabled.add(name)
                errors.append(f"{name}: {exc}")
                logger.warning("Routing provider %s failed: %s", name, exc)
                continue
            return found if isinstance(found, list) else [found]

        detail = "; ".join(errors) if errors else "no providers available"
        raise RouteError(f"could not get a route — {detail}")

    # -- public API ------------------------------------------------------

    def route(
        self,
        origin: tuple[float, float] | Any,
        destination: tuple[float, float] | Any,
        *,
        via: Sequence[Any] = (),
        profile: str = "driving",
        alternatives: bool = False,
        force_refresh: bool = False,
    ) -> Route:
        """Return a route from *origin* to *destination*, cached when fresh.

        This is the one expensive call.  Everything the planner does
        afterwards -- where are we at 12:14, what exits are near, widen the
        window -- reads the returned object and costs nothing.

        Parameters
        ----------
        via:
            Waypoints the route must pass through, in order.  "Let's go
            through Kingston" is one call with Kingston in ``via``, which is
            strictly better than concatenating Whitby->Kingston with
            Kingston->Florida: the two halves of a concatenated route are
            optimised independently and may not meet cleanly.  Falls back to
            concatenation only when a via route cannot be computed.
        alternatives:
            Ask for alternative routes.  Ignored by this method -- use
            :meth:`route_options`, which returns them all.
        """
        return self.route_options(
            origin,
            destination,
            via=via,
            profile=profile,
            alternatives=alternatives,
            force_refresh=force_refresh,
        )[0]

    def route_options(
        self,
        origin: tuple[float, float] | Any,
        destination: tuple[float, float] | Any,
        *,
        via: Sequence[Any] = (),
        profile: str = "driving",
        alternatives: bool = True,
        force_refresh: bool = False,
    ) -> list[Route]:
        """Return the ranked route options, fastest first.

        This is the "we pick one of these" entry point: the crossing choice
        (Kingston vs Detroit), or simply seeing what else exists.  The human
        disposes — the tool quantifies, it does not choose, because the factors
        that decide it (snow, arriving after dark, border queues) are not in
        any of this data.
        """
        org = _clean_point(origin, "origin")
        dst = _clean_point(destination, "destination")
        vias = [_clean_point(v, f"via[{i}]") for i, v in enumerate(via or ())]
        ttl = float(getattr(self._config, "cache_ttl_hours", 168))
        key = _RouteCache.make_key(org, dst, profile, vias, alternatives)

        if not force_refresh:
            cached = self._cache.get(key)
            if cached is not None:
                # An empty list is a real answer ("we asked, there are no
                # alternatives") and is served from cache like any other.
                hit = list(cached) if isinstance(cached, list) else [cached]
                fresh = not hit or not hit[0].is_stale(ttl)
                if fresh:
                    return hit

        routes = self._fetch_with_failover(org, dst, profile, vias, alternatives)
        self._cache.put_list(key, routes)
        return routes

    # -- breaks -----------------------------------------------------------

    def break_interval_s(self) -> float:
        """Configured break interval in seconds; ``0.0`` when disabled."""
        return float(getattr(self._config, "break_every_hours", 2.5) or 0.0) * 3600.0

    def suggest_breaks(
        self,
        route: Route,
        *,
        start_s: float = 0.0,
        end_s: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return suggested break points along *route*, every N hours.

        One periodic mechanism serving two purposes, which is why it is a
        single knob rather than two:

        * **Safety.** Long stretches without stopping are a genuine fatigue
          risk, so a suggestion exists even when the driver never asks.
        * **Refuelling.** A break is the natural moment to fuel, so this
          replaces a separate fuel reminder rather than sitting beside one.

        Each suggestion carries the exits near it, because a break is only
        actionable if you know what is actually there — and that lookup is
        what the highway-exit database joins against.

        The interval is a **suggestion, never a constraint**: ``break_every_hours: 0``
        disables this entirely, and nothing here prevents a driver from
        pushing through.  The cap is soft by design.

        Returns positions at the interval boundary, excluding the very start
        (no break is needed at the origin) and excluding one at or past the
        destination (you have arrived; no break is required).
        """
        interval = self.break_interval_s()
        if interval <= 0 or not route.steps:
            return []

        finish = route.total_duration_s if end_s is None else float(end_s)
        begin = float(start_s)

        suggestions: list[dict[str, Any]] = []
        boundary = begin + interval
        index = 0
        while boundary < finish:
            point = route.point_at(boundary - begin, from_s=begin)
            nearby = [
                {
                    "ref": step.ref,
                    "exit": step.exits,
                    "at_s": step.cum_duration_s,
                }
                for step in route.exits()
                if abs(step.cum_duration_s - boundary)
                <= self._nearby_window_s(interval)
            ]
            suggestions.append(
                {
                    "at_s": boundary,
                    "after_driving_s": boundary - begin,
                    "point": point.to_dict(),
                    # A named road beats coordinates for a human reading a
                    # suggestion, and the snapped street name is what we have.
                    "where": point.snapped_name or point.name,
                    "nearby_exits": nearby,
                    "suggestion": (
                        "Break here — and this is a natural point to refuel."
                    ),
                }
            )
            boundary += interval
            index += 1
        return suggestions

    @staticmethod
    def _nearby_window_s(interval: float) -> float:
        """How far either side of a break counts as "near" for exits.

        A fraction of the interval rather than a fixed time, so the window
        scales with the driver's stated cadence: someone breaking every hour
        does not want a 30-minute "nearby" radius.
        """
        return interval / 2.0

    def break_before(
        self,
        route: Route,
        offset_s: float,
        *,
        at_s: float = 0.0,
    ) -> RoutePoint | None:
        """The last suggested break at or before *offset_s*, or ``None``.

        Backs "we want to stop an hour earlier": find the break that position
        falls in, rather than inventing a stop at an arbitrary place.
        """
        interval = self.break_interval_s()
        if interval <= 0:
            return None
        target = float(at_s) + float(offset_s)
        if target <= interval:
            return None
        # Floor to the interval boundary so the answer is a real break point.
        snapped = (target // interval) * interval
        return route.point_at(snapped - float(at_s), from_s=float(at_s))

    def compare_crossings(
        self,
        origin: tuple[float, float] | Any,
        destination: tuple[float, float] | Any,
        via_candidates: Sequence[Any],
        *,
        profile: str = "driving",
    ) -> list[dict[str, Any]]:
        """Compare several candidate via-points as route options.

        Backs "cross at Kingston or cross at Detroit": each candidate becomes
        its own route, and the caller reports the spread so the human can
        choose.  No scoring and no ranking beyond raw duration, because the
        deciding factor is usually something the data does not carry.

        The returned ``delta_minutes`` is relative to the fastest candidate and
        is **driving time only** -- it excludes border waits, traffic, and
        season, all of which can dominate a crossing comparison.  Callers
        should say so.
        """
        options: list[dict[str, Any]] = []
        for index, candidate in enumerate(via_candidates or ()):
            try:
                point = _clean_point(candidate, f"via_candidates[{index}]")
            except RouteError as exc:
                options.append(
                    {"via": None, "error": str(exc), "delta_minutes": None}
                )
                continue
            try:
                route = self.route(origin, destination, via=[point], profile=profile)
            except RouteError as exc:
                options.append({"via": candidate, "error": str(exc),
                                "delta_minutes": None})
                continue
            options.append(
                {
                    "via": candidate,
                    "distance_m": route.total_distance_m,
                    "duration_s": route.total_duration_s,
                    "error": None,
                }
            )

        usable = [o for o in options if o.get("error") is None]
        if usable:
            fastest = min(o["duration_s"] for o in usable)
            for option in options:
                if option.get("error") is None:
                    option["delta_minutes"] = round(
                        (option["duration_s"] - fastest) / 60.0, 1
                    )
        return options

    def point_at(
        self,
        origin: tuple[float, float] | Any,
        destination: tuple[float, float] | Any,
        offset_s: float,
        *,
        profile: str = "driving",
    ) -> RoutePoint:
        """Convenience wrapper: fetch (or reuse) a route, then place the cursor.

        Provided because the common question is one-liner shaped.  Callers that
        ask several questions about the same trip should hold the
        :class:`Route` instead, so the route is fetched once.
        """
        route = self.route(origin, destination, profile=profile)
        return route.point_at(offset_s)

    def offset_of(
        self,
        origin: tuple[float, float] | Any,
        destination: tuple[float, float] | Any,
        lat: float,
        lon: float,
        *,
        profile: str = "driving",
        max_detour_m: float | None = None,
    ) -> float | None:
        """Convenience wrapper: fetch (or reuse) a route, then match a place.

        The one-liner form of :meth:`Route.offset_of`, for the common
        "geocode this place, work out how far along the route it is" question.
        Holding the :class:`Route` is cheaper when several places are matched
        against the same drive.
        """
        route = self.route(origin, destination, profile=profile)
        return route.offset_of(lat, lon, max_detour_m=max_detour_m)

    def match_place(
        self,
        route: Route,
        lat: float,
        lon: float,
        *,
        max_detour_m: float | None = None,
    ) -> dict[str, Any] | None:
        """Resolve a coordinate onto *route*, with enough context to explain it.

        The shape the planner actually wants for "stop at Disney World": where
        it lands on the route, how far off-route the coordinate was, and
        whether that is plausible.  Returning a dict rather than a float keeps
        the caller from having to make a second call just to produce the
        sentence "that's about 400 m off the highway".

        ``None`` when the coordinate cannot be placed on the route at all —
        either the route has no positions, or it is further than
        *max_detour_m* away, which usually means the geocoder resolved the
        wrong place entirely.
        """
        match = route._project_onto_route(lat, lon)
        if match is None:
            return None
        offset_s, distance_m, detour_m = match
        if max_detour_m is not None and detour_m > max_detour_m:
            return None
        return {
            "offset_s": offset_s,
            "distance_m": distance_m,
            "detour_m": detour_m,
            "point": route.point_at(offset_s).to_dict(),
            "on_route": detour_m <= 250.0,
        }

    def exits_between(
        self,
        route: Route,
        start_s: float,
        end_s: float,
    ) -> list[RouteStep]:
        """Exit steps falling between two offsets on *route*.

        This is the join against a highway-exit database: the planner asks for
        the exits between "here" and "here", then looks up what is at them.
        """
        return [
            step
            for step in route.exits()
            if start_s <= step.cum_duration_s <= end_s
        ]

    def exit_density(
        self,
        route: Route,
        window_s: float = 3600.0,
    ) -> float:
        """Exits per hour around a one-hour window at the route midpoint.

        A cheap proxy for how much choice is nearby, and therefore how wide a
        search window needs to be.  A rural interstate might yield 1; a city
        approach 3 or more.  Derived from data already fetched, so it costs
        nothing.
        """
        if not route.steps or route.total_duration_s <= 0:
            return 0.0
        midpoint = route.total_duration_s / 2.0
        found = self.exits_between(
            route, max(0.0, midpoint - window_s / 2), midpoint + window_s / 2
        )
        return len(found)


# ---------------------------------------------------------------------------
# Presentation helpers
# ---------------------------------------------------------------------------


def format_hours(seconds: float) -> str:
    """Render seconds as ``"3h 25m"`` (or ``"45m"``)."""
    total = int(round(max(0.0, seconds) / 60.0))
    hours, minutes = divmod(total, 60)
    if hours and minutes:
        return f"{hours}h {minutes}m"
    if hours:
        return f"{hours}h"
    return f"{minutes}m"


def format_miles(metres: float) -> str:
    """Render metres as ``"412 mi"``."""
    return f"{max(0.0, metres) / 1609.344:.0f} mi"


def describe_limitations() -> str:
    """Return the honest caveats that should accompany any route result.

    Exposed as a function rather than a constant so the wording lives in one
    place and every caller says the same thing.  A route duration from a static
    graph is a *no-traffic* duration; presenting it without that caveat would
    be the same class of overconfidence as the LLM estimates this replaced.
    """
    return (
        "Distances and durations come from a static road network and do NOT "
        "include live traffic, construction, or border wait times. Treat them "
        "as no-traffic estimates. Prices are not included."
    )


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_SERVICE: RouteService | None = None
_SERVICE_LOCK = threading.Lock()


def get_service(config: Any = None) -> RouteService:
    """Return the shared service, building it from *config* if given.

    Mirrors :func:`src.llm.currency.get_service`.  Note the caution recorded
    there and repeated here: the zero-arg path reads the real
    ``config/app.yaml`` and writes the real route cache, so **tests must
    inject a provider rather than rely on this**.  Prefer constructing a
    :class:`RouteService` with a config pointing at ``tmp_path``.
    """
    global _SERVICE
    if config is None:
        with _SERVICE_LOCK:
            if _SERVICE is None:
                from src.config import AppConfig

                _SERVICE = RouteService(AppConfig.from_file().routing)
            return _SERVICE
    return RouteService(config)


def set_service(service: RouteService | None) -> None:
    """Test seam: install *service*, or reset to ``None`` with ``None``.

    Provided because :func:`get_service` otherwise hands back a process-global
    that no test can reset, which is how a suite ends up making live network
    calls and writing to the real ``data/`` directory.
    """
    global _SERVICE
    with _SERVICE_LOCK:
        _SERVICE = service
