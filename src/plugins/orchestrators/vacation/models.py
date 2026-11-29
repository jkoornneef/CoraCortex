"""
Data models for the Vacation Planner orchestrator.

These are deliberately *plain dataclasses* (matching the project convention
in ``src/core/contracts.py``) so the system stays dependency-free.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TripType(str, Enum):
    """High-level trip category.  Drives which planning sub-workflows apply."""

    CRUISE = "cruise"
    FLIGHT_RESORT = "flight_resort"
    ROAD_TRIP = "road_trip"
    BUSINESS = "business"
    BACKPACKING = "backpacking"
    OTHER = "other"


class TravelParty(str, Enum):
    """Who is travelling.  Affects packing, excursions, and food planning."""

    SOLO = "solo"
    COUPLE = "couple"
    FAMILY = "family"
    FRIENDS = "friends"
    BUSINESS_GROUP = "business_group"


class ReservationType(str, Enum):
    """A concrete travel commitment or planned purchase."""

    HOTEL = "hotel"
    FLIGHT = "flight"
    RENTAL_CAR = "rental_car"
    CRUISE = "cruise"
    PARK_TICKET = "park_ticket"
    RESTAURANT = "restaurant"
    EXCURSION = "excursion"
    TRANSFER = "transfer"
    PARKING = "parking"
    INSURANCE = "insurance"
    OTHER = "other"


class ReservationStatus(str, Enum):
    """Lifecycle state for a captured reservation."""

    TENTATIVE = "tentative"
    BOOKED = "booked"
    PAID = "paid"
    CANCELLED = "cancelled"
    DECLINED = "declined"


class TripStatus(str, Enum):
    """Lifecycle state for a persisted trip."""

    ACTIVE = "active"
    PAUSED = "paused"
    CANCELLED = "cancelled"
    POST_TRIP = "post_trip"
    COMPLETED = "completed"


class ExcursionStatus(str, Enum):
    """Human-controlled state for one discovered place."""

    INTERESTED = "interested"
    KEPT = "kept"
    DISCARDED = "discarded"
    DEFERRED = "deferred"
    NOT_DECIDED = "not_decided"


@dataclass
class DiscoveryPlace:
    """One sourced place on a trip's excursion shortlist."""

    place_id: str
    trip_id: str
    location_key: str
    name: str
    category: str = ""
    rank: int = 0
    status: ExcursionStatus = ExcursionStatus.NOT_DECIDED
    user_reason: str = ""
    description: str = ""
    lat: float | None = None
    lon: float | None = None
    location_text: str = ""
    source_urls: list[str] = field(default_factory=list)
    source_names: list[str] = field(default_factory=list)
    observed_at: str = ""
    estimated_duration_min: int | None = None
    admission_text: str = ""
    opening_hours_text: str = ""
    model_extra: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "place_id": self.place_id,
            "trip_id": self.trip_id,
            "location_key": self.location_key,
            "name": self.name,
            "category": self.category,
            "rank": self.rank,
            "status": self.status.value,
            "user_reason": self.user_reason,
            "description": self.description,
            "lat": self.lat,
            "lon": self.lon,
            "location_text": self.location_text,
            "source_urls": list(self.source_urls),
            "source_names": list(self.source_names),
            "observed_at": self.observed_at,
            "estimated_duration_min": self.estimated_duration_min,
            "admission_text": self.admission_text,
            "opening_hours_text": self.opening_hours_text,
            "model_extra": dict(self.model_extra),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiscoveryPlace":
        try:
            status = ExcursionStatus(str(data.get("status") or "not_decided"))
        except ValueError:
            status = ExcursionStatus.NOT_DECIDED
        duration = data.get("estimated_duration_min")
        if duration is not None:
            try:
                duration = int(duration)
            except (TypeError, ValueError):
                duration = None
        lat = data.get("lat")
        lon = data.get("lon")
        for name in ("lat", "lon"):
            value = lat if name == "lat" else lon
            if value is not None:
                try:
                    if name == "lat":
                        lat = float(value)
                    else:
                        lon = float(value)
                except (TypeError, ValueError):
                    if name == "lat":
                        lat = None
                    else:
                        lon = None
        rank = data.get("rank")
        try:
            rank = int(rank or 0)
        except (TypeError, ValueError):
            rank = 0
        return cls(
            place_id=str(data["place_id"]),
            trip_id=str(data["trip_id"]),
            location_key=str(data.get("location_key") or ""),
            name=str(data.get("name") or ""),
            category=str(data.get("category") or ""),
            rank=rank,
            status=status,
            user_reason=str(data.get("user_reason") or ""),
            description=str(data.get("description") or ""),
            lat=lat,
            lon=lon,
            location_text=str(data.get("location_text") or ""),
            source_urls=[
                str(url) for url in data.get("source_urls", []) if isinstance(url, str)
            ],
            source_names=[
                str(name) for name in data.get("source_names", []) if isinstance(name, str)
            ],
            observed_at=str(data.get("observed_at") or ""),
            estimated_duration_min=duration,
            admission_text=str(data.get("admission_text") or ""),
            opening_hours_text=str(data.get("opening_hours_text") or ""),
            model_extra=dict(data.get("model_extra") or {})
            if isinstance(data.get("model_extra"), dict)
            else {},
            created_at=str(data.get("created_at") or ""),
            updated_at=str(data.get("updated_at") or ""),
        )


@dataclass
class Reservation:
    """One travel reservation or booking candidate."""

    reservation_id: str
    trip_id: str
    reservation_type: ReservationType
    name: str = ""
    provider: str = ""
    confirmation_number: str = ""
    start_at: str = ""
    end_at: str = ""
    location: str = ""
    cost: float | None = None
    currency: str = ""
    cancellation_deadline: str = ""
    source: str = "manual"
    source_name: str = ""
    source_path: str = ""
    status: ReservationStatus = ReservationStatus.TENTATIVE
    confirmed: bool = False
    raw_text: str = ""
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "reservation_id": self.reservation_id,
            "trip_id": self.trip_id,
            "reservation_type": self.reservation_type.value,
            "name": self.name,
            "provider": self.provider,
            "confirmation_number": self.confirmation_number,
            "start_at": self.start_at,
            "end_at": self.end_at,
            "location": self.location,
            "cost": self.cost,
            "currency": self.currency,
            "cancellation_deadline": self.cancellation_deadline,
            "source": self.source,
            "source_name": self.source_name,
            "source_path": self.source_path,
            "status": self.status.value,
            "confirmed": self.confirmed,
            "raw_text": self.raw_text,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Reservation":
        reservation_type = ReservationType.OTHER
        try:
            reservation_type = ReservationType(str(data.get("reservation_type") or "other"))
        except ValueError:
            pass
        status = ReservationStatus.TENTATIVE
        try:
            status = ReservationStatus(str(data.get("status") or "tentative"))
        except ValueError:
            pass
        cost = data.get("cost")
        if cost is not None:
            try:
                cost = float(cost)
            except (TypeError, ValueError):
                cost = None
        return cls(
            reservation_id=str(data["reservation_id"]),
            trip_id=str(data["trip_id"]),
            reservation_type=reservation_type,
            name=str(data.get("name") or ""),
            provider=str(data.get("provider") or ""),
            confirmation_number=str(data.get("confirmation_number") or ""),
            start_at=str(data.get("start_at") or ""),
            end_at=str(data.get("end_at") or ""),
            location=str(data.get("location") or ""),
            cost=cost,
            currency=str(data.get("currency") or ""),
            cancellation_deadline=str(data.get("cancellation_deadline") or ""),
            source=str(data.get("source") or "manual"),
            source_name=str(data.get("source_name") or ""),
            source_path=str(data.get("source_path") or ""),
            status=status,
            confirmed=bool(data.get("confirmed", False)),
            raw_text=str(data.get("raw_text") or ""),
            created_at=str(data.get("created_at") or ""),
            updated_at=str(data.get("updated_at") or ""),
        )


class VacationPhase(str, Enum):
    """Workflow phases for the vacation planner.

    Phase transitions are driven by **data completeness**, not rigid rules.
    The orchestrator infers the current phase from what data it has.
    """

    INITIAL_PLANNING = "initial_planning"
    """Gathering basic info: dates, destination, transport, travel party."""

    ITINERARY_BUILDING = "itinerary_building"
    """Researching destinations, ports, excursions, checking for ingested itineraries."""

    BOOKING = "booking"
    """Booking flights, hotels, excursions."""

    PREPARATION = "preparation"
    """Packing, documents, vaccines, logistics."""

    ACTIVE = "active"
    """Trip is underway."""

    POST_TRIP = "post_trip"
    """Reviews, photo organization, lessons learned."""


@dataclass
class Trip:
    """Core trip entity.  Persisted in SQLite as a JSON blob.

    ``model_extra`` provides a forward-compatible extension point so new
    fields can be added without schema migrations.
    """

    trip_id: str
    name: str

    # -- basic info (INITIAL_PLANNING) ------------------------------------

    trip_type: TripType | None = None
    travel_party: TravelParty | None = None
    destination: str | None = None
    start_date: str | None = None  # ISO date
    end_date: str | None = None  # ISO date
    transport_mode: str | None = None  # "drive", "fly", "cruise"

    # -- itinerary (ITINERARY_BUILDING) -----------------------------------

    itinerary_source: str | None = None  # "email", "manual", "web"
    itinerary_raw: str | None = None
    ports_of_call: list[str] = field(default_factory=list)
    excursions: list[dict[str, Any]] = field(default_factory=list)
    discovery_places: list[DiscoveryPlace] = field(default_factory=list)

    # -- logistics (BOOKING / PREPARATION) --------------------------------

    bookings: list[dict[str, Any]] = field(default_factory=list)
    reservations: list[Reservation] = field(default_factory=list)
    packing_list_doc: str | None = None
    road_trip_id: str | None = None

    # -- metadata ----------------------------------------------------------

    phase: str = VacationPhase.INITIAL_PLANNING.value
    status: str = "active"
    created_at: str = ""
    updated_at: str = ""

    # -- extensible --------------------------------------------------------

    model_extra: dict[str, Any] = field(default_factory=dict)
    # Future fields without schema changes:
    #   cruise_line, cabin_number, booking_reference,
    #   vaccine_requirements, visa_requirements, etc.

    # -- helpers -----------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict for JSON storage."""
        return {
            "trip_id": self.trip_id,
            "name": self.name,
            "trip_type": self.trip_type.value if self.trip_type else None,
            "travel_party": self.travel_party.value if self.travel_party else None,
            "destination": self.destination,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "transport_mode": self.transport_mode,
            "itinerary_source": self.itinerary_source,
            "itinerary_raw": self.itinerary_raw,
            "ports_of_call": self.ports_of_call,
            "excursions": self.excursions,
            "discovery_places": [
                place.to_dict() for place in self.discovery_places
            ],
            "bookings": self.bookings,
            "reservations": [
                reservation.to_dict()
                for reservation in self.reservations
            ],
            "packing_list_doc": self.packing_list_doc,
            "road_trip_id": self.road_trip_id,
            "phase": self.phase,
            "status": (
                self.status.value
                if isinstance(self.status, TripStatus)
                else str(self.status or "active")
            ),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "model_extra": self.model_extra,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Trip:
        """Deserialize from a plain dict (JSON from SQLite)."""
        return cls(
            trip_id=data["trip_id"],
            name=data["name"],
            trip_type=TripType(data["trip_type"]) if data.get("trip_type") else None,
            travel_party=(
                TravelParty(data["travel_party"]) if data.get("travel_party") else None
            ),
            destination=data.get("destination"),
            start_date=data.get("start_date"),
            end_date=data.get("end_date"),
            transport_mode=data.get("transport_mode"),
            itinerary_source=data.get("itinerary_source"),
            itinerary_raw=data.get("itinerary_raw"),
            ports_of_call=data.get("ports_of_call", []),
            excursions=data.get("excursions", []),
            discovery_places=[
                DiscoveryPlace.from_dict(place)
                for place in data.get("discovery_places", [])
                if isinstance(place, dict) and place.get("place_id")
            ],
            bookings=data.get("bookings", []),
            reservations=[
                Reservation.from_dict(item)
                for item in data.get("reservations", [])
                if isinstance(item, dict) and item.get("reservation_id")
            ],
            packing_list_doc=data.get("packing_list_doc"),
            road_trip_id=data.get("road_trip_id"),
            phase=data.get("phase", VacationPhase.INITIAL_PLANNING.value),
            status=(
                str(TripStatus(str(data.get("status") or "active")).value)
                if str(data.get("status") or "active") in {
                    status.value for status in TripStatus
                }
                else "active"
            ),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            model_extra=data.get("model_extra", {}),
        )

    def to_context_block(self) -> str:
        """Human-readable summary for LLM context injection."""
        parts = [f"Trip: {self.name}"]
        if self.destination:
            parts.append(f"Destination: {self.destination}")
        if self.start_date:
            date_str = self.start_date
            if self.end_date:
                date_str += f" to {self.end_date}"
            parts.append(f"Dates: {date_str}")
        if self.trip_type:
            parts.append(f"Type: {self.trip_type.value}")
        if self.travel_party:
            parts.append(f"Party: {self.travel_party.value}")
        if self.transport_mode:
            parts.append(f"Transport: {self.transport_mode}")
        if self.ports_of_call:
            parts.append(f"Ports: {', '.join(self.ports_of_call)}")
        if self.model_extra:
            for k, v in self.model_extra.items():
                if v and k not in ("itinerary_confirmed", "bookings_complete"):
                    parts.append(f"{k}: {v}")
        parts.append(f"Phase: {self.phase}")
        return "\n".join(parts)


@dataclass
class TripCheckIn:
    """A scheduled check-in for a trip.

    Fired by the scheduler to remind the orchestrator to review progress.
    """

    checkin_id: str
    trip_id: str
    scheduled_at: str  # ISO datetime
    purpose: str  # "one_month_review", "two_week_prep", etc.
    completed: bool = False
    notes: str = ""
