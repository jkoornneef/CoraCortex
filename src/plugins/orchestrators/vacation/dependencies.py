"""Pure-code reservation and dependency rules for the Vacation Planner."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable

from src.plugins.orchestrators.vacation.models import (
    Reservation,
    ReservationStatus,
    ReservationType,
    Trip,
)


@dataclass(frozen=True)
class DependencyItem:
    rule_id: str
    title: str
    description: str
    status: str = "open"
    blocking: bool = True
    due_at: str = ""
    reservation_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "title": self.title,
            "description": self.description,
            "status": self.status,
            "blocking": self.blocking,
            "due_at": self.due_at,
            "reservation_ids": list(self.reservation_ids),
        }


@dataclass(frozen=True)
class ReservationConflict:
    reservation_ids: tuple[str, ...]
    conflict_type: str
    title: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "reservation_ids": list(self.reservation_ids),
            "conflict_type": self.conflict_type,
            "title": self.title,
            "description": self.description,
        }


@dataclass
class DependencyResult:
    items: list[DependencyItem] = field(default_factory=list)
    conflicts: list[ReservationConflict] = field(default_factory=list)

    @property
    def blocking_items(self) -> list[DependencyItem]:
        return [
            item for item in self.items
            if item.status == "open" and item.blocking
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": [item.to_dict() for item in self.items],
            "conflicts": [conflict.to_dict() for conflict in self.conflicts],
        }


def _parse_when(value: str) -> datetime | None:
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


def _interval(reservation: Reservation) -> tuple[datetime | None, datetime | None]:
    start = _parse_when(reservation.start_at)
    end = _parse_when(reservation.end_at)
    return start, end


def find_reservation_conflicts(
    reservations: Iterable[Reservation],
) -> list[ReservationConflict]:
    """Find overlapping reservations of the same concrete type."""
    active = [
        reservation for reservation in reservations
        if reservation.confirmed
        and reservation.status not in {
            ReservationStatus.CANCELLED,
            ReservationStatus.DECLINED,
        }
    ]
    conflicts: list[ReservationConflict] = []
    for index, left in enumerate(active):
        left_start, left_end = _interval(left)
        if left_start is None:
            continue
        left_end = left_end or left_start
        for right in active[index + 1:]:
            if left.reservation_type != right.reservation_type:
                continue
            right_start, right_end = _interval(right)
            if right_start is None:
                continue
            right_end = right_end or right_start
            if left_start <= right_end and right_start <= left_end:
                conflicts.append(ReservationConflict(
                    reservation_ids=(left.reservation_id, right.reservation_id),
                    conflict_type="overlap",
                    title=f"Overlapping {left.reservation_type.value} reservations",
                    description=(
                        f"{left.name or left.reservation_type.value} overlaps "
                        f"{right.name or right.reservation_type.value}."
                    ),
                ))
    return conflicts


def evaluate_dependencies(
    trip: Trip,
    reservations: Iterable[Reservation],
    *,
    now_iso: str,
    early_flight_hour: float = 8.0,
    airport_drive_threshold_hours: float = 2.0,
    long_trip_days: int = 7,
    cancellation_todo_days: int = 7,
    document_check_threshold_days: int = 60,
) -> DependencyResult:
    """Evaluate stored reservations and trip facts into open dependency items."""
    confirmed = [
        reservation for reservation in reservations
        if reservation.confirmed
        and reservation.status not in {
            ReservationStatus.CANCELLED,
            ReservationStatus.DECLINED,
        }
    ]
    result = DependencyResult(conflicts=find_reservation_conflicts(confirmed))
    not_needed = set(trip.model_extra.get("dependency_not_needed", []) or [])
    now = _parse_when(now_iso) or datetime.now(timezone.utc)

    flight_reservations = [
        reservation for reservation in confirmed
        if reservation.reservation_type == ReservationType.FLIGHT
    ]
    cruise_reservations = [
        reservation for reservation in confirmed
        if reservation.reservation_type == ReservationType.CRUISE
    ]
    hotel_reservations = [
        reservation for reservation in confirmed
        if reservation.reservation_type == ReservationType.HOTEL
    ]

    for flight in flight_reservations:
        flight_start = _parse_when(flight.start_at)
        if flight_start is None:
            continue
        if flight_start.hour < early_flight_hour:
            before = any(
                hotel.end_at
                and (_parse_when(hotel.end_at) or flight_start) >= flight_start
                for hotel in hotel_reservations
            )
            rule_id = "hotel_before_early_flight"
            if not before and rule_id not in not_needed:
                result.items.append(DependencyItem(
                    rule_id=rule_id,
                    title="Hotel needed before early flight",
                    description=f"A hotel reservation is needed before {flight.name or 'the flight'}.",
                    due_at=flight_start.isoformat(),
                    reservation_ids=(flight.reservation_id,),
                ))

    for cruise in cruise_reservations:
        cruise_start = _parse_when(cruise.start_at)
        if cruise_start is None:
            continue
        has_prior_hotel = any(
            hotel.end_at
            and (_parse_when(hotel.end_at) or cruise_start) >= cruise_start
            for hotel in hotel_reservations
        )
        rule_id = "hotel_before_cruise"
        if not has_prior_hotel and rule_id not in not_needed:
            result.items.append(DependencyItem(
                rule_id=rule_id,
                title="Hotel needed before cruise",
                description=f"Book or confirm a pre-cruise hotel for {cruise.name or 'the sailing'}.",
                due_at=cruise_start.isoformat(),
                reservation_ids=(cruise.reservation_id,),
            ))

    if flight_reservations:
        transfer_present = any(
            reservation.reservation_type in {
                ReservationType.TRANSFER,
                ReservationType.RENTAL_CAR,
            }
            for reservation in confirmed
        )
        own_car = bool(trip.model_extra.get("own_car"))
        rule_id = "airport_transfer"
        if not transfer_present and not own_car and rule_id not in not_needed:
            result.items.append(DependencyItem(
                rule_id=rule_id,
                title="Airport transfer or rental car",
                description="Capture a ride, shuttle, rental car, or confirmed own-car arrangement.",
            ))

    trip_start = _parse_when(trip.start_date or "")
    trip_end = _parse_when(trip.end_date or "")
    trip_days = (
        max(1, (trip_end - trip_start).days + 1)
        if trip_start and trip_end
        else 0
    )
    if trip.transport_mode == "drive" and trip_days > long_trip_days:
        parking_present = any(
            reservation.reservation_type == ReservationType.PARKING
            for reservation in confirmed
        )
        rule_id = "long_term_parking"
        if not parking_present and rule_id not in not_needed:
            result.items.append(DependencyItem(
                rule_id=rule_id,
                title="Long-term parking",
                description="Add a parking reservation or confirm an alternative.",
            ))

    if trip_start and trip_end and trip_days > 0:
        nights = max(0, (trip_end - trip_start).days)
        covered_nights: set[date] = set()
        for hotel in hotel_reservations:
            start = _parse_when(hotel.start_at)
            end = _parse_when(hotel.end_at)
            if start is None:
                continue
            end = end or start
            night = start.date()
            while night < end.date():
                covered_nights.add(night)
                night += timedelta(days=1)
        if hotel_reservations:
            missing = [
                (trip_start.date() + timedelta(days=offset)).isoformat()
                for offset in range(nights)
                if (trip_start.date() + timedelta(days=offset)) not in covered_nights
            ]
            rule_id = "lodging_gaps"
            if missing and rule_id not in not_needed:
                result.items.append(DependencyItem(
                    rule_id=rule_id,
                    title="Lodging gaps",
                    description="No hotel coverage on: " + ", ".join(missing),
                ))

    if bool(trip.model_extra.get("international")):
        if not any(
            reservation.reservation_type == ReservationType.INSURANCE
            for reservation in confirmed
        ):
            rule_id = "travel_insurance"
            if rule_id not in not_needed:
                result.items.append(DependencyItem(
                    rule_id=rule_id,
                    title="Travel insurance",
                    description="Capture an insurance policy or explicitly decline it.",
                ))
        rule_id = "document_validity"
        if rule_id not in not_needed:
            result.items.append(DependencyItem(
                rule_id=rule_id,
                title="Document validity",
                description="Verify passports, visas, and entry requirements.",
                due_at=(
                    (trip_start - timedelta(days=document_check_threshold_days)).isoformat()
                    if trip_start
                    else ""
                ),
            ))

    for reservation in confirmed:
        deadline = _parse_when(reservation.cancellation_deadline)
        if deadline is not None:
            rule_id = f"cancellation_deadline:{reservation.reservation_id}"
            if rule_id not in not_needed:
                result.items.append(DependencyItem(
                    rule_id=rule_id,
                    title=f"Cancellation deadline: {reservation.name or reservation.reservation_type.value}",
                    description="Review or cancel before the deadline.",
                    due_at=deadline.isoformat(),
                    reservation_ids=(reservation.reservation_id,),
                    blocking=deadline <= (now + timedelta(days=cancellation_todo_days)),
                ))

    for conflict in result.conflicts:
        rule_id = f"reservation_overlap:{':'.join(conflict.reservation_ids)}"
        if rule_id not in not_needed:
            result.items.append(DependencyItem(
                rule_id=rule_id,
                title=conflict.title,
                description=conflict.description,
                reservation_ids=conflict.reservation_ids,
            ))

    return result
