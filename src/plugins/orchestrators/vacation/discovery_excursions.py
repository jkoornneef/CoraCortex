"""Code-owned excursion discovery, filtering, feasibility, and clustering."""

from __future__ import annotations

import math
import re
import uuid
from typing import Any, Iterable

from src.plugins.orchestrators.vacation.models import (
    DiscoveryPlace,
    ExcursionStatus,
)


def parse_discovery_request(
    message: str,
    *,
    destination: str = "",
    ports: Iterable[str] = (),
) -> dict[str, Any]:
    text = " ".join(str(message or "").strip().split())
    lowered = text.casefold()
    category = ""
    for candidate, pattern in (
        ("beach", r"\b(beaches?|coast|shore)\b"),
        ("fort", r"\b(forts?|fortress|citadel)\b"),
        ("historic", r"\b(historic(?:al)?\s+(?:landmarks?|buildings?|sites?)|landmarks?|ruins?|heritage)\b"),
        ("museum", r"\bmuseums?\b"),
        ("nature", r"\b(nature|waterfalls?|gardens?|parks?|hiking)\b"),
        ("viewpoint", r"\b(viewpoints?|lookouts?|scenic\s+views?)\b"),
    ):
        if re.search(pattern, lowered):
            category = candidate
            break

    limit_match = re.search(r"\btop\s+(\d+)\b|\blist\s+(\d+)\b", lowered)
    limit = 10
    if limit_match:
        limit = int(limit_match.group(1) or limit_match.group(2))
    limit = max(1, min(limit, 25))

    location = ""
    in_match = re.search(
        r"\b(?:in|at|around|near)\s+([a-z][a-z0-9 .,'-]{2,80}?)(?:\?|$)",
        text,
        re.IGNORECASE,
    )
    if in_match:
        location = in_match.group(1).strip().rstrip(" .")
    if not location:
        for port in ports:
            if port and port.casefold() in lowered:
                location = str(port)
                break
    if not location and destination:
        location = destination
    return {
        "location": location,
        "category": category,
        "limit": limit,
    }


def normalize_discovery_place(
    *,
    trip_id: str,
    location_key: str,
    name: str,
    category: str,
    rank: int,
    description: str = "",
    source_url: str = "",
    source_name: str = "",
) -> DiscoveryPlace | None:
    clean_name = " ".join(str(name or "").strip().split())
    if not clean_name or len(clean_name) > 180:
        return None
    if clean_name.casefold().startswith(("top ", "best ", "search ")):
        return None
    source_urls = [source_url] if source_url else []
    source_names = [source_name] if source_name else []
    return DiscoveryPlace(
        place_id=str(uuid.uuid4()),
        trip_id=trip_id,
        location_key=location_key,
        name=clean_name,
        category=category,
        rank=rank,
        status=ExcursionStatus.NOT_DECIDED,
        description=description,
        source_urls=source_urls,
        source_names=source_names,
        observed_at=__import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(),
        model_extra={"provider_status": "live"},
    )


def places_from_search_results(
    *,
    trip_id: str,
    location_key: str,
    category: str,
    results: Iterable[Any],
    limit: int,
) -> list[DiscoveryPlace]:
    places: list[DiscoveryPlace] = []
    for index, result in enumerate(results, start=1):
        if len(places) >= limit:
            break
        title = str(getattr(result, "title", "") or "").strip()
        snippet = str(getattr(result, "snippet", "") or "").strip()
        url = str(getattr(result, "url", "") or "").strip()
        engine = str(getattr(result, "engine", "") or "").strip()
        place = normalize_discovery_place(
            trip_id=trip_id,
            location_key=location_key,
            name=title,
            category=category,
            rank=index,
            description=snippet,
            source_url=url,
            source_name=engine,
        )
        if place is not None:
            places.append(place)
    rank_places(places)
    return places


def rank_places(places: Iterable[DiscoveryPlace]) -> list[DiscoveryPlace]:
    ranked = list(places)
    for rank, place in enumerate(ranked, start=1):
        place.rank = rank
    return ranked


def rank_discovery_places(
    places: Iterable[DiscoveryPlace],
    *,
    priorities: Iterable[str] = (),
) -> list[DiscoveryPlace]:
    """Rank source-backed places using only evidence and explicit priorities."""
    priority_terms = [
        str(priority).strip().casefold()
        for priority in priorities
        if str(priority).strip()
    ]
    ranked = list(places)
    for place in ranked:
        score = 0.0
        combined = " ".join((
            place.category,
            place.name,
            place.description,
            place.location_text,
        )).casefold()
        for term in priority_terms:
            if term and term in combined:
                score += 12.0
        place.model_extra["priority_score"] = score
    ranked.sort(
        key=lambda place: (
            -float(place.model_extra.get("priority_score") or 0),
            place.rank or 10_000,
            place.name.casefold(),
        )
    )
    return rank_places(ranked)


def filter_discovery_places(
    places: Iterable[DiscoveryPlace],
    *,
    excluded_categories: Iterable[str] = (),
    excluded_names: Iterable[str] = (),
) -> list[DiscoveryPlace]:
    categories = {
        str(category).strip().casefold()
        for category in excluded_categories
        if str(category).strip()
    }
    names = {
        str(name).strip().casefold()
        for name in excluded_names
        if str(name).strip()
    }
    return [
        place
        for place in places
        if place.status != ExcursionStatus.DISCARDED
        and place.category.casefold() not in categories
        and place.name.casefold() not in names
    ]


def apply_discovery_status(
    place: DiscoveryPlace,
    status: ExcursionStatus,
    *,
    reason: str = "",
    at: str = "",
) -> DiscoveryPlace:
    place.status = status
    place.user_reason = reason
    history = place.model_extra.setdefault("status_history", [])
    if not isinstance(history, list):
        history = []
        place.model_extra["status_history"] = history
    from datetime import datetime, timezone

    history.append({
        "status": status.value,
        "reason": reason,
        "at": at or datetime.now(timezone.utc).isoformat(),
    })
    return place


def _resolved_place_is_plausible(place: DiscoveryPlace, resolved: Any) -> bool:
    """Reject coordinates that do not plausibly match the discovered place name."""
    lat = getattr(resolved, "lat", None)
    lon = getattr(resolved, "lon", None)
    if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
        return False
    if float(lat) == 0.0 and float(lon) == 0.0:
        return False
    if not (-90.0 <= float(lat) <= 90.0 and -180.0 <= float(lon) <= 180.0):
        return False

    display_name = str(getattr(resolved, "display_name", "") or "").casefold()
    if not display_name:
        return False
    name_tokens = [
        token
        for token in re.findall(r"[a-z0-9]+", place.name.casefold())
        if len(token) >= 4
    ]
    if not name_tokens:
        return True
    longest_token = max(name_tokens, key=len)
    return longest_token in display_name


def resolve_place(place: DiscoveryPlace, geocoding_service: Any) -> DiscoveryPlace:
    if geocoding_service is None:
        place.model_extra["coordinate_status"] = "unavailable"
        return place
    try:
        resolved = geocoding_service.resolve(place.name)
        lat = getattr(resolved, "lat", None)
        lon = getattr(resolved, "lon", None)
        if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
            place.model_extra["coordinate_status"] = "unavailable"
            return place
        if not _resolved_place_is_plausible(place, resolved):
            place.model_extra["coordinate_status"] = "rejected"
            place.lat = None
            place.lon = None
            place.location_text = ""
            return place
        place.lat = float(lat)
        place.lon = float(lon)
        place.location_text = str(getattr(resolved, "display_name", "") or "")
        place.model_extra["coordinate_status"] = "resolved"
    except Exception:
        place.model_extra["coordinate_status"] = "unavailable"
    return place


def resolve_discovery_place(
    place: DiscoveryPlace,
    geocoding_service: Any,
) -> DiscoveryPlace:
    return resolve_place(place, geocoding_service)


def haversine_miles(
    origin_lat: float,
    origin_lon: float,
    destination_lat: float,
    destination_lon: float,
) -> float:
    radius_km = 6371.0
    lat1 = math.radians(origin_lat)
    lat2 = math.radians(destination_lat)
    delta_lat = math.radians(destination_lat - origin_lat)
    delta_lon = math.radians(destination_lon - origin_lon)
    a = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    )
    km = radius_km * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return km * 0.621371


def travel_feasibility(
    place: DiscoveryPlace,
    *,
    origin_lat: float | None,
    origin_lon: float | None,
    latest_return_at: str = "",
    arrival_at: str = "",
    departure_at: str = "",
    dwell_minutes: int = 0,
    routing_service: Any = None,
) -> dict[str, Any]:
    if place.lat is None or place.lon is None:
        return {"feasible": None, "status": "unavailable", "reason": "No verified place coordinates"}
    if origin_lat is None or origin_lon is None:
        return {"feasible": None, "status": "unavailable", "reason": "No verified starting-point coordinates"}
    if routing_service is None:
        miles = haversine_miles(origin_lat, origin_lon, place.lat, place.lon)
        return {
            "feasible": None,
            "status": "unavailable",
            "reason": "No live routing provider",
            "approximate_miles": round(miles, 1),
        }
    try:
        route = routing_service.route(
            (origin_lat, origin_lon),
            (place.lat, place.lon),
        )
        travel_minutes = round(float(route.total_duration_s) / 60.0, 1)
        result: dict[str, Any] = {
            "feasible": None,
            "status": "computed",
            "reason": "",
            "travel_minutes": travel_minutes,
            "distance_miles": round(float(route.total_distance_m) / 1609.344, 1),
            "provider": str(getattr(route, "provider", "") or "unknown"),
        }
        deadline = latest_return_at or departure_at
        if arrival_at and deadline:
            from datetime import datetime, timedelta, timezone

            try:
                arrival = datetime.fromisoformat(arrival_at)
                latest = datetime.fromisoformat(deadline)
                if arrival.tzinfo is None:
                    arrival = arrival.replace(tzinfo=timezone.utc)
                if latest.tzinfo is None:
                    latest = latest.replace(tzinfo=timezone.utc)
                return_at = arrival + timedelta(
                    minutes=travel_minutes + max(0, dwell_minutes) + travel_minutes
                )
                result["feasible"] = return_at <= latest
                result["latest_possible_return_at"] = latest.isoformat()
                result["estimated_return_at"] = return_at.isoformat()
                if not result["feasible"]:
                    result["reason"] = "Estimated return is after the latest return time"
            except (TypeError, ValueError):
                result["feasible"] = None
                result["reason"] = "Port time window could not be parsed"
        return result
    except Exception as exc:
        return {
            "feasible": None,
            "status": "unavailable",
            "reason": f"Routing unavailable: {type(exc).__name__}",
        }


def get_port_window(
    trip: Any,
    location_key: str,
) -> dict[str, str]:
    """Return an explicitly extracted port window, never a guessed one."""
    windows = getattr(trip, "model_extra", {}).get("port_windows")
    if not isinstance(windows, dict):
        return {}
    wanted = str(location_key or "").strip().casefold()
    for port, window in windows.items():
        port_key = str(port or "").strip().casefold()
        if wanted and (wanted == port_key or wanted in port_key or port_key in wanted):
            if isinstance(window, dict):
                return {
                    str(key): str(value)
                    for key, value in window.items()
                    if value not in (None, "", "null")
                }
    return {}


def apply_port_window_feasibility(
    place: DiscoveryPlace,
    *,
    window: dict[str, str],
    origin_lat: float | None,
    origin_lon: float | None,
    routing_service: Any = None,
) -> dict[str, Any]:
    """Attach route and port-window evidence to a discovery place."""
    result = travel_feasibility(
        place,
        origin_lat=origin_lat,
        origin_lon=origin_lon,
        arrival_at=str(window.get("arrival_at") or ""),
        departure_at=str(window.get("departure_at") or ""),
        latest_return_at=str(window.get("latest_return_at") or ""),
        dwell_minutes=int(place.estimated_duration_min or 0),
        routing_service=routing_service,
    )
    place.model_extra["port_feasibility"] = dict(result)
    return result


def cluster_discovery_places(
    places: Iterable[DiscoveryPlace],
    *,
    origin_lat: float | None,
    origin_lon: float | None,
    radius_miles: float = 8.0,
) -> list[list[DiscoveryPlace]]:
    remaining = [
        place
        for place in places
        if place.lat is not None and place.lon is not None
    ]
    clusters: list[list[DiscoveryPlace]] = []
    while remaining:
        seed = remaining.pop(0)
        cluster = [seed]
        if origin_lat is not None and origin_lon is not None:
            seed_distance = haversine_miles(
                origin_lat, origin_lon, float(seed.lat), float(seed.lon)
            )
            seed.model_extra["distance_from_start_miles"] = round(seed_distance, 1)
        for place in list(remaining):
            miles = haversine_miles(
                float(seed.lat),
                float(seed.lon),
                float(place.lat),
                float(place.lon),
            )
            if miles <= radius_miles:
                cluster.append(place)
                remaining.remove(place)
                if origin_lat is not None and origin_lon is not None:
                    place.model_extra["distance_from_start_miles"] = round(
                        haversine_miles(
                            origin_lat,
                            origin_lon,
                            float(place.lat),
                            float(place.lon),
                        ),
                        1,
                    )
        clusters.append(cluster)
    for cluster in clusters:
        cluster.sort(key=lambda place: place.rank or 10_000)
    return clusters
