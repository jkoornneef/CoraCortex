"""Mixed-trip segment composition for the Vacation Planner.

The Vacation orchestrator owns sequence and deadlines.  Each specialist owns
its own internal planning:

* road_trip_planner: drive legs and road timing
* flight_planner: flight search and airport-to-airport plans
* cruise handling: cruise state and excursion data

This module does not invent flight times, route geometry, or cruise details.
It chains already-grounded segment facts and inserts a transfer buffer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable


@dataclass(frozen=True)
class TripSegment:
    segment_id: str
    kind: str
    origin: str
    destination: str
    start_at: str = ""
    deadline_at: str = ""
    transfer_buffer_hours: float = 0.0
    specialist: str = ""
    plan: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "kind": self.kind,
            "origin": self.origin,
            "destination": self.destination,
            "start_at": self.start_at,
            "deadline_at": self.deadline_at,
            "transfer_buffer_hours": self.transfer_buffer_hours,
            "specialist": self.specialist,
            "plan": dict(self.plan),
        }


@dataclass(frozen=True)
class MixedTripFit:
    feasible: bool
    details: list[str]
    total_buffer_hours: float
    segment_count: int
    alternatives: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "details": list(self.details),
            "total_buffer_hours": self.total_buffer_hours,
            "segment_count": self.segment_count,
            "alternatives": list(self.alternatives),
        }


def parse_iso_datetime(value: str) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        try:
            parsed = datetime.combine(
                date.fromisoformat(text[:10]),
                datetime.min.time(),
            )
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def transfer_start_from_arrival(
    arrival_at: str,
    *,
    buffer_hours: float,
) -> str:
    """Return the earliest safe downstream start after arrival."""
    arrival = parse_iso_datetime(arrival_at)
    if arrival is None:
        return ""
    if buffer_hours < 0:
        raise ValueError("buffer_hours cannot be negative")
    transfer = arrival + timedelta(hours=buffer_hours)
    return transfer.replace(tzinfo=None).isoformat() + "+00:00"


def build_mixed_trip_segments(
    *,
    origin: str,
    airport_origin: str,
    airport_destination: str,
    port_destination: str,
    cruise_start_at: str,
    airport_return: str,
    home_destination: str,
    cruise_end_at: str,
    airport_home_arrival: str,
    transfer_buffer_hours: float = 0.75,
) -> list[TripSegment]:
    """Build a generic fly/cruise/road segment chain.

    The caller supplies grounded dates/times.  This function only sequences
    the trip and adds a transfer buffer after an arrival.
    """
    if transfer_buffer_hours < 0.5 or transfer_buffer_hours > 1.0:
        raise ValueError("transfer_buffer_hours must be between 0.5 and 1.0")

    home_to_airport = TripSegment(
        segment_id="home-to-airport",
        kind="road",
        origin=origin,
        destination=airport_origin,
        specialist="road_trip_planner",
        transfer_buffer_hours=0.0,
        deadline_at=cruise_start_at,
    )
    outbound_flight = TripSegment(
        segment_id="outbound-flight",
        kind="flight",
        origin=airport_origin,
        destination=airport_destination,
        deadline_at=cruise_start_at,
        specialist="flight_planner",
        transfer_buffer_hours=transfer_buffer_hours,
    )
    airport_to_port = TripSegment(
        segment_id="airport-to-port",
        kind="road",
        origin=airport_destination,
        destination=port_destination,
        transfer_buffer_hours=0.0,
        specialist="road_trip_planner",
        deadline_at=cruise_start_at,
    )
    cruise = TripSegment(
        segment_id="cruise",
        kind="cruise",
        origin=port_destination,
        destination=port_destination,
        start_at=cruise_start_at,
        deadline_at=cruise_end_at,
        specialist="vacation_planner",
        transfer_buffer_hours=transfer_buffer_hours,
    )
    port_to_airport = TripSegment(
        segment_id="port-to-airport",
        kind="road",
        origin=port_destination,
        destination=airport_return,
        deadline_at=airport_home_arrival,
        transfer_buffer_hours=0.0,
        specialist="road_trip_planner",
    )
    return_flight = TripSegment(
        segment_id="return-flight",
        kind="flight",
        origin=airport_return,
        destination=airport_origin,
        start_at=airport_home_arrival,
        transfer_buffer_hours=transfer_buffer_hours,
        specialist="flight_planner",
    )
    airport_to_home = TripSegment(
        segment_id="airport-to-home",
        kind="road",
        origin=airport_origin,
        destination=home_destination,
        transfer_buffer_hours=0.0,
        specialist="road_trip_planner",
    )
    return [
        home_to_airport,
        outbound_flight,
        airport_to_port,
        cruise,
        port_to_airport,
        return_flight,
        airport_to_home,
    ]


def validate_mixed_trip(
    segments: Iterable[TripSegment],
) -> MixedTripFit:
    """Validate chain ordering and surface only missing/unsafe boundaries."""
    segment_list = list(segments)
    details: list[str] = []
    alternatives: list[str] = []
    feasible = True
    total_buffer = 0.0
    previous_arrival: datetime | None = None

    for segment in segment_list:
        total_buffer += max(0.0, segment.transfer_buffer_hours)
        if segment.kind in {"flight", "road", "cruise"}:
            if segment.origin and segment.destination:
                if segment.origin.strip().casefold() == segment.destination.strip().casefold():
                    if segment.kind != "cruise":
                        details.append(
                            f"{segment.segment_id}: origin and destination are the same"
                        )
                        feasible = False

        if segment.deadline_at:
            deadline = parse_iso_datetime(segment.deadline_at)
            if deadline is None:
                details.append(
                    f"{segment.segment_id}: deadline is not an ISO date/time"
                )
                alternatives.append(
                    f"Replace the deadline for {segment.segment_id} with an ISO date/time"
                )
                feasible = False
            elif segment.start_at:
                start = parse_iso_datetime(segment.start_at)
                if start is not None and start > deadline:
                    details.append(
                        f"{segment.segment_id}: start is after its deadline"
                    )
                    alternatives.append(
                        f"Leave earlier or replace {segment.segment_id}"
                    )
                    feasible = False
            elif previous_arrival is not None and previous_arrival > deadline:
                details.append(
                    f"{segment.segment_id}: arrives after its deadline"
                )
                alternatives.append(
                    f"Leave earlier, remove a stop, or replace {segment.segment_id}"
                )
                feasible = False

        if segment.start_at:
            start = parse_iso_datetime(segment.start_at)
            if previous_arrival is not None and start is not None:
                if start < previous_arrival:
                    details.append(
                        f"{segment.segment_id}: starts before the previous arrival"
                    )
                    alternatives.append(
                        f"Move {segment.segment_id} later or shorten the transfer"
                    )
                    feasible = False

        if segment.plan:
            plan_arrival = None
            plan = segment.plan
            if isinstance(plan, dict):
                plan_arrival = parse_iso_datetime(
                    str(
                        plan.get("arrival_at")
                        or plan.get("end_at")
                        or ""
                    )
                )
            if plan_arrival is not None:
                previous_arrival = (
                    plan_arrival
                    + timedelta(hours=segment.transfer_buffer_hours)
                )

    if not details:
        details.append("Segment chain is structurally valid.")
        alternatives.append("No alternative is required.")
    elif not alternatives:
        alternatives.append("Add a day, shorten the segment, or replace the constrained leg.")
    return MixedTripFit(
        feasible=feasible,
        details=details,
        total_buffer_hours=round(total_buffer, 2),
        segment_count=len(segment_list),
        alternatives=alternatives,
    )
