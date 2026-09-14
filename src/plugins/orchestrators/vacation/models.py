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

    # -- logistics (BOOKING / PREPARATION) --------------------------------

    bookings: list[dict[str, Any]] = field(default_factory=list)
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
            "bookings": self.bookings,
            "packing_list_doc": self.packing_list_doc,
            "road_trip_id": self.road_trip_id,
            "phase": self.phase,
            "status": self.status,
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
            bookings=data.get("bookings", []),
            packing_list_doc=data.get("packing_list_doc"),
            road_trip_id=data.get("road_trip_id"),
            phase=data.get("phase", VacationPhase.INITIAL_PLANNING.value),
            status=data.get("status", "active"),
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
