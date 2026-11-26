"""Code-owned intake and distance-budget helpers for open-ended road trips."""

from __future__ import annotations

import re
import math
from dataclasses import dataclass
from typing import Any

from src.llm.time_duration import parse_duration


DISCOVERY_KEY = "road_trip_discovery"


@dataclass(frozen=True)
class DistanceBudget:
    duration_days: int
    driving_share: float
    daily_drive_hours: float
    average_speed_mph: float
    driving_days: float
    attraction_days: float
    driving_hours_each_way: float
    max_one_way_miles: float
    shape: str = "out-and-back"


@dataclass(frozen=True)
class CandidateRoute:
    label: str
    origin: str
    destination: str
    destination_lat: float
    destination_lon: float
    one_way_miles: float
    round_trip_miles: float
    one_way_hours: float
    round_trip_hours: float
    attraction_hours: float
    feasible: bool
    provider: str
    radius_km: float = 0.0
    point_only: bool = False


@dataclass(frozen=True)
class NamedRegion:
    name: str
    lat: float
    lon: float
    display_name: str
    radius_km: float = 0.0
    point_only: bool = False


@dataclass(frozen=True)
class AttractionFit:
    available_hours: float
    dwell_hours_per_attraction: float
    selected: list[dict[str, Any]]
    deferred: list[dict[str, Any]]
    total_dwell_hours: float
    feasible: bool


@dataclass(frozen=True)
class SegmentSpec:
    origin: str
    destination: str
    travel_date: str
    start_at: str
    dwell_after_hours: float
    label: str


@dataclass(frozen=True)
class TripFit:
    duration_days: int
    driving_hours: float
    driving_budget_hours: float
    attraction_hours: float
    attraction_budget_hours: float
    dwell_hours: float
    feasible: bool
    details: list[str]


@dataclass(frozen=True)
class RouteShapeComparison:
    outbound_miles: float
    outbound_hours: float
    return_miles: float
    return_hours: float
    out_and_back_miles: float
    out_and_back_hours: float
    loop_miles: float
    loop_hours: float
    loop_available: bool
    border_crossing: bool
    default_shape: str
    loop_return_via_points: list[str] = None


def calculate_distance_budget(
    duration_days: int,
    daily_drive_hours: float,
    *,
    driving_share: float = 0.75,
    average_speed_mph: float = 55.0,
) -> DistanceBudget:
    """Calculate a distance ceiling, not a route recommendation."""
    if duration_days < 1:
        raise ValueError("duration_days must be at least 1")
    if daily_drive_hours <= 0:
        raise ValueError("daily_drive_hours must be positive")
    if not 0 < driving_share <= 1:
        raise ValueError("driving_share must be greater than 0 and at most 1")
    if average_speed_mph <= 0:
        raise ValueError("average_speed_mph must be positive")

    driving_days = duration_days * driving_share
    attraction_days = duration_days - driving_days
    driving_hours_each_way = (driving_days / 2) * daily_drive_hours
    max_one_way_miles = driving_hours_each_way * average_speed_mph

    return DistanceBudget(
        duration_days=duration_days,
        driving_share=driving_share,
        daily_drive_hours=daily_drive_hours,
        average_speed_mph=average_speed_mph,
        driving_days=driving_days,
        attraction_days=attraction_days,
        driving_hours_each_way=driving_hours_each_way,
        max_one_way_miles=max_one_way_miles,
    )


def parse_duration_days(message: str) -> int | None:
    match = re.search(r"\b(\d+)\s*(?:-|\s)?(?:day|days)\b", message, re.I)
    if not match:
        return None
    value = int(match.group(1))
    return value if value > 0 else None


def parse_direction_or_region(message: str) -> str | None:
    lowered = (message or "").strip().casefold()
    for direction in (
        "out west",
        "west",
        "east",
        "north",
        "south",
        "northwest",
        "northeast",
        "southwest",
        "southeast",
    ):
        if re.search(rf"\b{re.escape(direction)}\b", lowered):
            return direction
    return None


def merge_discovery_intake(
    model_extra: dict[str, Any],
    *,
    message: str,
    extraction: dict[str, Any],
    answering: str | None = None,
    discovery_enabled: bool = False,
) -> dict[str, Any]:
    """Merge only validated discovery fields into model_extra."""
    existing = model_extra.get(DISCOVERY_KEY)
    if not isinstance(existing, dict):
        existing = None
    if existing is None and not discovery_enabled:
        return {}
    state = existing or {}
    if not isinstance(state, dict):
        state = {}
        model_extra[DISCOVERY_KEY] = state

    duration = extraction.get("duration_days")
    if duration is None:
        duration = parse_duration_days(message)
    parsed_duration = parse_duration(message)
    if parsed_duration is not None:
        duration = parsed_duration.duration_days
        state["duration_text"] = parsed_duration.text
        state["duration_basis"] = parsed_duration.basis
        state["duration_workdays"] = parsed_duration.workdays
        if parsed_duration.ambiguity == "week_count":
            state.setdefault("weekend_inclusion_answered", False)
    try:
        duration = int(duration) if duration is not None else None
    except (TypeError, ValueError):
        duration = None
    if duration and duration > 0:
        state["duration_days"] = duration
        model_extra["duration_days"] = duration

    additional = extraction.get("additional_info")
    if not isinstance(additional, dict):
        additional = {}

    origin = additional.get("origin") or additional.get("start_location")
    if isinstance(origin, str) and origin.strip():
        state["origin"] = origin.strip()
    elif answering and "starting point" in answering.casefold():
        candidate = re.sub(r"^(?:from\s+|starting\s+(?:at|from)\s+)", "", message.strip(), flags=re.I)
        if candidate and len(candidate) <= 120:
            state["origin"] = candidate.strip(" .")

    direction = additional.get("direction_or_region")
    if not isinstance(direction, str) or not direction.strip():
        direction = parse_direction_or_region(message)
    if isinstance(direction, str) and direction.strip():
        state["direction_or_region"] = direction.strip()
    elif answering and "direction or region" in answering.casefold():
        candidate = message.strip().strip(" .")
        if candidate and len(candidate) <= 120:
            state["direction_or_region"] = candidate

    must_visit = additional.get("must_visit")
    if isinstance(must_visit, list):
        cleaned = [str(item).strip() for item in must_visit if str(item).strip()]
        state["must_visit"] = cleaned
        state["must_visit_answered"] = True
    elif isinstance(must_visit, str) and must_visit.strip():
        lowered = must_visit.strip().casefold()
        if lowered in {"none", "nothing", "no", "no preference", "nothing particular"}:
            state["must_visit"] = []
        else:
            state["must_visit"] = [item.strip() for item in must_visit.split(",") if item.strip()]
        state["must_visit_answered"] = True
    elif (
        not state.get("must_visit_answered")
        and re.search(r"^\s*(?:no|none|nothing|nothing particular|no preference)\b", message, re.I)
    ):
        state["must_visit"] = []
        state["must_visit_answered"] = True
    elif (
        not state.get("must_visit_answered")
        and answering
        and "particular" in answering.casefold()
    ):
        candidate = message.strip().strip(" .")
        if candidate and len(candidate) <= 120:
            state["must_visit"] = [
                item.strip() for item in candidate.split(",") if item.strip()
            ]
            state["must_visit_answered"] = True

    if (
        answering
        and re.search(r"\b(?:include|including)\s+weekends?\b", answering.casefold())
    ):
        lowered = message.casefold()
        if re.search(
            r"\b(?:no|not|work(?:ing)?\s*days?\s*only|weekdays?\s*only|calendar\s*days?)\b",
            lowered,
        ) and not re.search(r"\b(?:yes|including|calendar)\b", lowered):
            state["duration_basis"] = "workdays"
            state["workdays_included"] = False
        else:
            state["duration_basis"] = "calendar"
            state["workdays_included"] = True
        state["weekend_inclusion_answered"] = True

    for key in ("pace", "party", "budget"):
        value = additional.get(key)
        if isinstance(value, str) and value.strip():
            state[key] = value.strip()

    driving_share = additional.get("driving_share")
    try:
        driving_share = float(driving_share) if driving_share is not None else 0.75
    except (TypeError, ValueError):
        driving_share = 0.75
    state["driving_share"] = driving_share if 0 < driving_share <= 1 else 0.75

    model_extra[DISCOVERY_KEY] = state
    return state


def next_discovery_question(state: dict[str, Any]) -> str | None:
    """Return exactly one missing discovery question."""
    if not state.get("duration_days"):
        return "How many days should this road trip be?"
    if (
        state.get("duration_basis") == "calendar"
        and state.get("weekend_inclusion_answered") is False
    ):
        weeks = max(1, int(state.get("duration_days", 0)) // 7)
        week_label = f"{weeks} week" if weeks == 1 else f"{weeks} weeks"
        return (
            f"Should those {week_label} include weekends as calendar days, "
            f"or do you mean workdays plus the surrounding weekends?"
        )
    if not state.get("origin"):
        return "What city or location should I use as the starting point?"
    if not state.get("direction_or_region"):
        return "What direction or region would you like to head toward?"
    if not state.get("must_visit_answered"):
        return "Is there anything particular you want to see or stop for?"
    return None


def clock_plus_hours(clock: str, hours: float) -> str:
    """Advance an HH:MM clock by hours, wrapping past midnight."""
    match = re.fullmatch(r"(?:[0-1]?\d|2[0-3]):[0-5]\d", str(clock or "").strip())
    if not match:
        return ""
    hour, minute = (int(part) for part in match.group(0).split(":"))
    total_minutes = hour * 60 + minute + round(max(0.0, hours) * 60)
    total_minutes %= 24 * 60
    return f"{total_minutes // 60:02d}:{total_minutes % 60:02d}"


def build_segment_chain(
    *,
    origin: str,
    destination: str,
    stops: list[str],
    travel_date: str,
    start_at: str = "08:00",
    dwell_hours: float = 1.5,
) -> list[SegmentSpec]:
    """Build ordered outbound or return leg specifications."""
    origin = str(origin or "").strip()
    destination = str(destination or "").strip()
    if not origin or not destination:
        raise ValueError("origin and destination are required")

    ordered: list[str] = []
    forbidden = {
        origin.casefold(),
        destination.casefold(),
    }
    for stop in stops:
        name = str(stop or "").strip()
        key = name.casefold()
        if name and key not in forbidden and key not in {
            item.casefold() for item in ordered
        }:
            ordered.append(name)

    specs: list[SegmentSpec] = []
    leg_origin = origin
    leg_start = str(start_at or "08:00").strip() or "08:00"
    for index, stop in enumerate([*ordered, destination]):
        is_destination = index == len(ordered)
        specs.append(SegmentSpec(
            origin=leg_origin,
            destination=stop,
            travel_date=str(travel_date or "TBD"),
            start_at=leg_start,
            dwell_after_hours=0.0 if is_destination else dwell_hours,
            label=stop,
        ))
        leg_origin = stop
        if not is_destination:
            leg_start = clock_plus_hours(leg_start, dwell_hours)
    return specs


def next_segment_start(
    plan: dict[str, Any],
    *,
    dwell_hours: float,
    fallback_date: str,
    fallback_start_at: str = "08:00",
) -> tuple[str, str]:
    """Derive the next leg's date and start time from the completed leg."""
    days = plan.get("days") if isinstance(plan, dict) else None
    if not isinstance(days, list) or not days:
        return str(fallback_date or "TBD"), str(fallback_start_at or "08:00")

    last = days[-1]
    if not isinstance(last, dict):
        return str(fallback_date or "TBD"), str(fallback_start_at or "08:00")

    travel_date = str(last.get("date") or fallback_date or "TBD")
    arrival = str(last.get("arrive_at") or "").strip()
    match = re.fullmatch(r"(?:[0-1]?\d|2[0-3]):[0-5]\d", arrival)
    if not match:
        return travel_date, str(fallback_start_at or "08:00")

    hour, minute = (int(part) for part in arrival.split(":"))
    elapsed = hour * 60 + minute + round(max(0.0, dwell_hours) * 60)
    rollover = elapsed // (24 * 60)
    elapsed %= 24 * 60
    next_start = f"{elapsed // 60:02d}:{elapsed % 60:02d}"
    if rollover and re.fullmatch(r"\d{4}-\d{2}-\d{2}", travel_date):
        try:
            from datetime import date, timedelta
            travel_date = (
                date.fromisoformat(travel_date) + timedelta(days=rollover)
            ).isoformat()
        except ValueError:
            pass
    return travel_date, next_start


EARTH_RADIUS_M = 6371008.8
METERS_PER_MILE = 1609.344


CARDINAL_DIRECTIONS = frozenset({
    "north", "south", "east", "west",
    "northwest", "northeast", "southwest", "southeast",
    "out west",
})


def resolve_named_region(
    region: str,
    geocoding_service: Any,
) -> NamedRegion | None:
    """Resolve a named region and reject ambiguous cardinal phrases."""
    query = str(region or "").strip()
    if not query or query.casefold() in CARDINAL_DIRECTIONS:
        return None
    try:
        found = geocoding_service.search(query, limit=5)
    except Exception:
        try:
            found = [geocoding_service.resolve(query)]
        except Exception:
            return None

    region_key = query.casefold()
    matching: list[Any] = []
    region_matches: list[Any] = []
    strict_region_types = {
        "region", "state", "province", "territory", "county",
        "municipality", "district", "area", "administrative",
    }
    for place in found or []:
        display = str(getattr(place, "display_name", "") or "").casefold()
        kind = str(getattr(place, "kind", "") or "").casefold()
        place_class = str(getattr(place, "place_class", "") or "").casefold()
        category = str(getattr(place, "category", "") or "").casefold()
        address = getattr(place, "address", None)
        address = address if isinstance(address, dict) else {}
        address_text = " ".join(
            str(address.get(key) or "")
            for key in ("state", "region", "county", "country")
        ).casefold()
        matched = region_key in display or region_key in address_text
        if not matched:
            continue
        matching.append(place)
        type_text = " ".join((kind, place_class, category))
        if any(token in type_text for token in strict_region_types):
            region_matches.append(place)

    if region_matches:
        place = region_matches[0]
        point_only = False
        radius_km = 0.0
    elif matching:
        place = matching[0]
        point_only = True
        radius_km = 50.0
    else:
        return None

    lat = float(getattr(place, "lat", 0.0) or 0.0)
    lon = float(getattr(place, "lon", 0.0) or 0.0)
    if lat == 0.0 and lon == 0.0:
        return None
    return NamedRegion(
        name=query,
        lat=lat,
        lon=lon,
        display_name=str(getattr(place, "display_name", "") or query),
        radius_km=radius_km,
        point_only=point_only,
    )


def resolve_region_candidates(
    region: str,
    geocoding_service: Any,
) -> list[NamedRegion]:
    """Resolve named-region alternatives without inventing a destination."""
    base = str(region or "").strip()
    if not base or base.casefold() in CARDINAL_DIRECTIONS:
        return []

    base_region = resolve_named_region(base, geocoding_service)
    if base_region is not None and base_region.point_only:
        ring_km = base_region.radius_km
        ring_m = ring_km * 1000.0
        ring: list[NamedRegion] = []
        for label, bearing in (
            ("Region center", 0),
            ("West of center", 270),
            ("East of center", 90),
        ):
            if label == "Region center":
                lat, lon = base_region.lat, base_region.lon
            else:
                lat, lon = destination_point(
                    base_region.lat,
                    base_region.lon,
                    bearing,
                    ring_m,
                )
            ring.append(NamedRegion(
                name=f"{label}: {base_region.name}",
                lat=lat,
                lon=lon,
                display_name=(
                    f"{base_region.display_name} 50 km {label.lower()}"
                    if label != "Region center"
                    else f"{base_region.display_name} (50 km region)"
                ),
                radius_km=ring_km,
                point_only=True,
            ))
        return ring

    queries = [
        ("Primary", base),
        ("West side", f"{base} west"),
        ("East side", f"{base} east"),
    ]
    found: list[NamedRegion] = []
    for label, query in queries:
        region_place = resolve_named_region(query, geocoding_service)
        if region_place is None:
            continue
        key = (
            round(region_place.lat, 3),
            round(region_place.lon, 3),
        )
        if any(
            (round(item.lat, 3), round(item.lon, 3)) == key
            for item in found
        ):
            continue
        found.append(NamedRegion(
            name=f"{label}: {region_place.name}",
            lat=region_place.lat,
            lon=region_place.lon,
            display_name=region_place.display_name,
            radius_km=region_place.radius_km,
            point_only=region_place.point_only,
        ))
    return found


def destination_point(
    lat: float,
    lon: float,
    bearing_deg: float,
    distance_m: float,
) -> tuple[float, float]:
    """Return a destination coordinate along an initial great-circle bearing."""
    angular_distance = distance_m / EARTH_RADIUS_M
    bearing = math.radians(bearing_deg)
    lat1 = math.radians(lat)
    lon1 = math.radians(lon)

    lat2 = math.asin(
        math.sin(lat1) * math.cos(angular_distance)
        + math.cos(lat1) * math.sin(angular_distance) * math.cos(bearing)
    )
    lon2 = lon1 + math.atan2(
        math.sin(bearing) * math.sin(angular_distance) * math.cos(lat1),
        math.cos(angular_distance) - math.sin(lat1) * math.sin(lat2),
    )
    lon2 = (lon2 + math.pi) % (2 * math.pi) - math.pi
    return math.degrees(lat2), math.degrees(lon2)


def fit_attractions(
    options: list[Any],
    *,
    duration_days: int,
    driving_share: float,
    dwell_hours_per_attraction: float = 1.5,
) -> AttractionFit:
    """Fit ranked attractions into the non-driving share of a trip."""
    if duration_days < 1:
        raise ValueError("duration_days must be at least 1")
    if not 0 < driving_share <= 1:
        raise ValueError("driving_share must be greater than 0 and at most 1")
    if dwell_hours_per_attraction <= 0:
        raise ValueError("dwell_hours_per_attraction must be positive")

    available_hours = round(duration_days * 24 * (1 - driving_share), 2)
    selected: list[dict[str, Any]] = []
    deferred: list[dict[str, Any]] = []
    total_dwell = 0.0
    for option in options:
        if isinstance(option, dict):
            item = dict(option)
        else:
            item = {"name": str(option)}
        if total_dwell + dwell_hours_per_attraction <= available_hours:
            selected.append(item)
            total_dwell = round(total_dwell + dwell_hours_per_attraction, 2)
        else:
            deferred.append(item)

    return AttractionFit(
        available_hours=available_hours,
        dwell_hours_per_attraction=dwell_hours_per_attraction,
        selected=selected,
        deferred=deferred,
        total_dwell_hours=total_dwell,
        feasible=not deferred,
    )


def apply_attraction_preferences(
    options: list[dict[str, Any]],
    *,
    ranked_names: list[str],
    rejected_names: list[str],
) -> list[dict[str, Any]]:
    """Apply user preference order and rejections deterministically."""
    rejected = {
        str(name).strip().casefold()
        for name in rejected_names
        if str(name).strip()
    }
    rank = {
        str(name).strip().casefold(): index
        for index, name in enumerate(ranked_names)
    }
    kept: list[dict[str, Any]] = []
    for option in options:
        name = str(option.get("name") or "").strip()
        if name and name.casefold() not in rejected:
            kept.append(dict(option))
    kept.sort(
        key=lambda option: (
            rank.get(str(option.get("name") or "").strip().casefold(), 10_000),
            str(option.get("name") or "").casefold(),
        )
    )
    return kept


def calculate_trip_fit(
    *,
    duration_days: int,
    daily_drive_hours: float,
    driving_share: float,
    segments: list[dict[str, Any]],
    selected_attractions: list[dict[str, Any]],
    dwell_hours_per_attraction: float,
) -> TripFit:
    """Check final chain totals against duration and configured budgets."""
    if duration_days < 1:
        raise ValueError("duration_days must be at least 1")
    if daily_drive_hours <= 0:
        raise ValueError("daily_drive_hours must be positive")
    if not 0 < driving_share <= 1:
        raise ValueError("driving_share must be greater than 0 and at most 1")

    driving_hours = 0.0
    for segment in segments:
        plan = segment.get("plan")
        if not isinstance(plan, dict):
            continue
        driving_hours += float(plan.get("total_driving_hours") or 0.0)

    dwell_hours = round(
        max(0, len(selected_attractions)) * dwell_hours_per_attraction,
        2,
    )
    driving_budget = duration_days * daily_drive_hours * driving_share
    attraction_budget = duration_days * 24 * (1 - driving_share)
    details: list[str] = []
    feasible = True
    if driving_hours > driving_budget + 0.001:
        details.append(
            f"Driving totals {driving_hours:.1f}h exceed "
            f"{driving_budget:.1f}h across the trip."
        )
        feasible = False
    if dwell_hours > attraction_budget + 0.001:
        details.append(
            f"Attraction dwell totals {dwell_hours:.1f}h exceed "
            f"{attraction_budget:.1f}h."
        )
        feasible = False
    if not details:
        details.append("The chain fits the configured time budgets.")

    return TripFit(
        duration_days=duration_days,
        driving_hours=round(driving_hours, 2),
        driving_budget_hours=round(driving_budget, 2),
        attraction_hours=round(dwell_hours, 2),
        attraction_budget_hours=round(attraction_budget, 2),
        dwell_hours=dwell_hours,
        feasible=feasible,
        details=details,
    )


def _route_via_coordinates(route: Any) -> list[str]:
    """Return bounded 25/50/75 corridor waypoints for a distinct route."""
    points: list[tuple[float, float]] = []
    for point in getattr(route, "points", ()) or ():
        lat = getattr(point, "lat", None)
        lon = getattr(point, "lon", None)
        if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
            points.append((float(lat), float(lon)))
    if not points:
        for step in getattr(route, "steps", ()) or ():
            lat = getattr(step, "lat", None)
            lon = getattr(step, "lon", None)
            if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
                points.append((float(lat), float(lon)))
    if len(points) < 3:
        return []
    indexes = sorted(set(
        max(0, min(len(points) - 1, round((len(points) - 1) * fraction)))
        for fraction in (0.25, 0.50, 0.75)
    ))
    return [
        f"{points[index][0]:.5f},{points[index][1]:.5f}"
        for index in indexes
    ]


def _route_signature(route: Any) -> tuple[tuple[float, float], ...]:
    points: list[tuple[float, float]] = []
    for point in getattr(route, "points", ()) or ():
        lat = getattr(point, "lat", None)
        lon = getattr(point, "lon", None)
        if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
            points.append((round(float(lat), 2), round(float(lon), 2)))
    if points:
        return tuple(points[:: max(1, len(points) // 20)])
    steps = getattr(route, "steps", ()) or ()
    for step in steps:
        lat = getattr(step, "lat", None)
        lon = getattr(step, "lon", None)
        if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
            points.append((round(float(lat), 2), round(float(lon), 2)))
    return tuple(points)


def build_route_shape_comparison(
    *,
    origin: str,
    destination: str,
    destination_lat: float,
    destination_lon: float,
    geocoding_service: Any,
    routing_service: Any,
    via_points: list[str] | None = None,
) -> RouteShapeComparison:
    """Compare measured out-and-back and a distinct alternate return route."""
    origin_place = geocoding_service.resolve(origin)
    via: list[Any] = []
    for name in via_points or []:
        try:
            via.append(geocoding_service.resolve(str(name)))
        except Exception:
            continue

    outbound = routing_service.route(
        (origin_place.lat, origin_place.lon),
        (float(destination_lat), float(destination_lon)),
        via=[(place.lat, place.lon) for place in via],
    )
    outbound_miles = float(outbound.total_distance_m) / METERS_PER_MILE
    outbound_hours = float(outbound.total_duration_s) / 3600.0

    loop_available = False
    loop_miles = 0.0
    loop_hours = 0.0
    loop_return_via_points: list[str] = []
    distinct = []
    try:
        route_options = getattr(routing_service, "route_options", None)
        if callable(route_options):
            return_options = route_options(
                (float(destination_lat), float(destination_lon)),
                (origin_place.lat, origin_place.lon),
                via=[(place.lat, place.lon) for place in reversed(via)],
                alternatives=True,
            )
        else:
            return_options = []
        return_route = return_options[0] if return_options else outbound
        if len(return_options) > 1:
            distinct = [
                option for option in return_options[1:]
                if _route_signature(option) != _route_signature(return_route)
            ]
            if distinct:
                return_route = distinct[0]
        if len(return_options) > 1 and distinct:
            loop_available = True
            loop_return_via_points = _route_via_coordinates(return_route)
            loop_miles = (
                outbound_miles
                + float(return_route.total_distance_m) / METERS_PER_MILE
            )
            loop_hours = (
                outbound_hours
                + float(return_route.total_duration_s) / 3600.0
            )
    except Exception:
        loop_available = False

    border_crossing = False
    try:
        origin_country = ""
        destination_country = ""
        origin_address = getattr(origin_place, "address", None)
        if isinstance(origin_address, dict):
            origin_country = str(origin_address.get("country") or "").casefold()
        reverse = getattr(geocoding_service, "reverse", None)
        if callable(reverse):
            destination_place = reverse(
                float(destination_lat),
                float(destination_lon),
            )
            destination_address = getattr(destination_place, "address", None)
            if isinstance(destination_address, dict):
                destination_country = str(
                    destination_address.get("country") or ""
                ).casefold()
        border_crossing = bool(
            origin_country
            and destination_country
            and origin_country != destination_country
        )
    except Exception:
        border_crossing = False

    return RouteShapeComparison(
        outbound_miles=round(outbound_miles, 1),
        outbound_hours=round(outbound_hours, 1),
        return_miles=round(
            outbound_miles if not loop_available else
            loop_miles - outbound_miles,
            1,
        ),
        return_hours=round(
            outbound_hours if not loop_available else
            loop_hours - outbound_hours,
            1,
        ),
        out_and_back_miles=round(outbound_miles * 2, 1),
        out_and_back_hours=round(outbound_hours * 2, 1),
        loop_miles=round(loop_miles, 1),
        loop_hours=round(loop_hours, 1),
        loop_available=loop_available,
        border_crossing=border_crossing,
        default_shape="out-and-back",
        loop_return_via_points=loop_return_via_points,
    )


def build_candidate_routes(
    *,
    origin: str,
    direction: str,
    must_visit: list[str],
    budget: DistanceBudget,
    geocoding_service: Any,
    routing_service: Any,
) -> list[CandidateRoute]:
    """Build 2-3 measured out-and-back candidate concepts."""
    origin_place = geocoding_service.resolve(origin)
    via_places: list[Any] = []
    for name in must_visit:
        if str(name or "").strip():
            via_places.append(geocoding_service.resolve(str(name).strip()))

    direction_key = str(direction or "").casefold()
    bearings: list[tuple[str, float]]
    if "northwest" in direction_key:
        bearings = [("Northwest", 315), ("West-northwest", 292.5), ("North-northwest", 337.5)]
    elif "northeast" in direction_key:
        bearings = [("Northeast", 45), ("East-northeast", 67.5), ("North-northeast", 22.5)]
    elif "southwest" in direction_key:
        bearings = [("Southwest", 225), ("West-southwest", 247.5), ("South-southwest", 202.5)]
    elif "southeast" in direction_key:
        bearings = [("Southeast", 135), ("East-southeast", 112.5), ("South-southeast", 157.5)]
    elif "east" in direction_key:
        bearings = [("East", 90), ("East-northeast", 67.5), ("East-southeast", 112.5)]
    elif "north" in direction_key:
        bearings = [("North", 0), ("Northwest", 315), ("Northeast", 45)]
    elif "south" in direction_key:
        bearings = [("South", 180), ("Southwest", 225), ("Southeast", 135)]
    else:
        bearings = [("West", 270), ("West-northwest", 292.5), ("West-southwest", 247.5)]

    max_round_trip_hours = budget.driving_days * budget.daily_drive_hours
    candidates: list[CandidateRoute] = []
    named_regions = resolve_region_candidates(direction, geocoding_service)
    named_region_mode = bool(named_regions)
    if named_region_mode:
        bearings = [
            (region.name, 0)
            for region in named_regions
        ]
        named_region_points = {
            region.name: region
            for region in named_regions
        }
    else:
        named_region_points = {}
    for label, bearing in bearings:
        if named_region_mode:
            region = named_region_points[label]
            lat = region.lat
            lon = region.lon
            region_label = region.display_name
            candidate_label = label
        else:
            lat, lon = destination_point(
                origin_place.lat,
                origin_place.lon,
                bearing,
                budget.max_one_way_miles * METERS_PER_MILE,
            )
            region_label = ""
            candidate_label = label

        destination_label = label
        if named_region_mode:
            destination_label = region_label
        else:
            reverse = getattr(geocoding_service, "reverse", None)
            if callable(reverse):
                try:
                    reversed_place = reverse(lat, lon)
                    if getattr(reversed_place, "display_name", ""):
                        destination_label = str(reversed_place.display_name)
                except Exception:
                    pass

        route = routing_service.route(
            (origin_place.lat, origin_place.lon),
            (lat, lon),
            via=[(place.lat, place.lon) for place in via_places],
        )
        one_way_miles = float(route.total_distance_m) / METERS_PER_MILE
        one_way_hours = float(route.total_duration_s) / 3600.0
        round_trip_miles = one_way_miles * 2
        round_trip_hours = one_way_hours * 2
        attraction_hours = round(max(0.0, budget.duration_days * 24 * (1 - budget.driving_share)), 1)

        candidates.append(CandidateRoute(
            label=label,
            origin=origin,
            destination=destination_label,
            destination_lat=lat,
            destination_lon=lon,
            one_way_miles=round(one_way_miles, 1),
            round_trip_miles=round(round_trip_miles, 1),
            one_way_hours=round(one_way_hours, 1),
            round_trip_hours=round(round_trip_hours, 1),
            attraction_hours=attraction_hours,
            feasible=round_trip_hours <= max_round_trip_hours,
            provider=str(getattr(route, "provider", "") or "unknown"),
            radius_km=(
                region.radius_km
                if named_region_mode
                else 0.0
            ),
            point_only=(
                region.point_only
                if named_region_mode
                else False
            ),
        ))

    return candidates
