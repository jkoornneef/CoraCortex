"""
LLM-assisted trip data extractor.

Uses the LLM to parse natural language into structured :class:`Trip` fields,
and to generate follow-up questions for missing information.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any, Callable

from src.plugins.orchestrators.vacation.models import (
    Trip,
    Reservation,
    ReservationStatus,
    ReservationType,
    TripType,
    TravelParty,
    VacationPhase,
)
from src.plugins.orchestrators.vacation.prompts import (
    extract_trip_details,
    generate_followup,
    get_missing_fields,
)

logger = logging.getLogger(__name__)


class TripExtractor:
    """Extracts structured trip data from natural language via the LLM."""

    def extract(
        self,
        message: str,
        trip: Trip | None,
        llm_call: Callable[..., str],
    ) -> dict[str, Any]:
        """Extract trip details from a user message.

        Parameters
        ----------
        message:
            The user's current message.
        trip:
            Existing trip state (if resuming), or ``None`` for a new trip.
        llm_call:
            Callable ``(prompt, system=...) -> str``.

        Returns
        -------
        A dict with extracted fields (may be partial — only what the LLM
        could determine from the message).
        """
        current_state = trip.to_context_block() if trip else ""
        prompt = extract_trip_details(message, current_state)
        response = llm_call(prompt, system="Extract structured trip data. Respond with JSON only.")
        return self._parse_json(response)

    def generate_followup(
        self,
        trip: Trip,
        missing: list[str],
        llm_call: Callable[..., str],
    ) -> str:
        """Generate a natural follow-up question for missing info."""
        prompt = generate_followup(trip, missing)
        return llm_call(
            prompt,
            system="Generate a natural, friendly follow-up question.",
        )

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        """Best-effort JSON extraction from LLM output."""
        text = text.strip()
        # Handle markdown code fences
        if text.startswith("```"):
            lines = text.split("\n")
            # Remove first and last lines (```json and ```)
            lines = [l for l in lines[1:] if not l.strip().startswith("```")]
            text = "\n".join(lines)

        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            logger.warning("Failed to parse LLM JSON response: %s", text[:200])
            return {}

    @staticmethod
    def parse_manual_reservation(
        trip: Trip,
        text: str,
        *,
        source: str = "manual",
    ) -> Reservation | None:
        """Create one unconfirmed typed reservation from user-entered text."""
        raw = str(text or "").strip()
        if not raw:
            return None
        lowered = raw.casefold()
        reservation_type = ReservationType.OTHER
        for value, keywords in (
            (
                ReservationType.HOTEL,
                (
                    "hotel", "motel", "inn", "lodging", "marriott",
                    "hilton", "hyatt", "westin", "holiday inn",
                    "fairfield", "resort",
                ),
            ),
            (ReservationType.FLIGHT, ("flight", "airline", "airport")),
            (ReservationType.RENTAL_CAR, ("rental car", "car rental")),
            (ReservationType.CRUISE, ("cruise", "cruise ship")),
            (ReservationType.PARK_TICKET, ("park ticket", "theme park", "ticket")),
            (ReservationType.RESTAURANT, ("restaurant", "dinner", "breakfast")),
            (ReservationType.EXCURSION, ("excursion", "tour")),
            (ReservationType.TRANSFER, ("transfer", "shuttle", "ride")),
            (ReservationType.PARKING, ("parking", "parked")),
            (ReservationType.INSURANCE, ("insurance", "policy")),
        ):
            if any(keyword in lowered for keyword in keywords):
                reservation_type = value
                break

        confirmation = ""
        for pattern in (
            r"\b(?:confirmation|confirmation number|booking reference|reference)\s*[:#]?\s*([A-Z0-9]{4,})",
            r"\b([A-Z]{2}\d{4,})\b",
        ):
            match = re.search(pattern, raw, re.I)
            if match:
                confirmation = match.group(1).upper()
                break

        cost = None
        cost_match = re.search(
            r"(?:\$|USD\s*|CAD\s*)\s*(\d+(?:,\d{3})*(?:\.\d+)?)",
            raw,
            re.I,
        )
        if cost_match:
            try:
                cost = float(cost_match.group(1).replace(",", ""))
            except ValueError:
                cost = None

        name = raw[:120]
        provider = ""
        provider_match = re.search(
            r"\b(?:provider|airline|hotel|carrier)\s*[:=]\s*(.{2,60})",
            raw,
            re.I,
        )
        if provider_match:
            provider = provider_match.group(1).strip(" ,.")

        return Reservation(
            reservation_id=str(uuid.uuid4())[:12],
            trip_id=trip.trip_id,
            reservation_type=reservation_type,
            name=name,
            provider=provider,
            confirmation_number=confirmation,
            cost=cost,
            source=source,
            status=ReservationStatus.TENTATIVE,
            confirmed=False,
            raw_text=raw,
        )

    @staticmethod
    def parse_reservation_candidates(
        trip: Trip,
        response: dict[str, Any],
        *,
        source: str,
    ) -> list[Reservation]:
        """Parse LLM-extracted facts into unconfirmed Reservation candidates."""
        raw_candidates = response.get("reservation_candidates")
        if not isinstance(raw_candidates, list):
            return []
        reservations: list[Reservation] = []
        for item in raw_candidates:
            if not isinstance(item, dict):
                continue
            try:
                reservation_type = ReservationType(
                    str(item.get("reservation_type") or "other")
                )
            except ValueError:
                reservation_type = ReservationType.OTHER
            cost = item.get("cost")
            try:
                cost = float(cost) if cost is not None else None
            except (TypeError, ValueError):
                cost = None
            reservations.append(Reservation(
                reservation_id=str(uuid.uuid4())[:12],
                trip_id=trip.trip_id,
                reservation_type=reservation_type,
                name=str(item.get("name") or ""),
                provider=str(item.get("provider") or ""),
                confirmation_number=str(item.get("confirmation_number") or ""),
                start_at=str(item.get("start_at") or ""),
                end_at=str(item.get("end_at") or ""),
                location=str(item.get("location") or ""),
                cost=cost,
                currency=str(item.get("currency") or ""),
                cancellation_deadline=str(item.get("cancellation_deadline") or ""),
                source=source,
                status=ReservationStatus.TENTATIVE,
                confirmed=False,
                raw_text=str(item.get("raw_text") or ""),
            ))
        return reservations

    @staticmethod
    def merge_into_trip(trip: Trip, extraction: dict[str, Any]) -> Trip:
        """Merge extracted fields into a trip, preserving existing data.

        Only overwrites fields that are ``None`` on the trip and present
        (non-null) in the extraction.
        """
        # Map extraction keys to trip attributes
        field_map = {
            "destination": "destination",
            "start_date": "start_date",
            "end_date": "end_date",
            "transport_mode": "transport_mode",
            "name": "name",
        }

        for extract_key, trip_attr in field_map.items():
            val = extraction.get(extract_key)
            if val is not None and getattr(trip, trip_attr, None) is None:
                setattr(trip, trip_attr, val)

        # Enums need special handling
        if trip.trip_type is None and extraction.get("trip_type"):
            try:
                trip.trip_type = TripType(extraction["trip_type"])
            except ValueError:
                pass

        if trip.travel_party is None and extraction.get("travel_party"):
            try:
                trip.travel_party = TravelParty(extraction["travel_party"])
            except ValueError:
                pass

        # Merge additional_info into model_extra
        additional = extraction.get("additional_info", {})
        if isinstance(additional, dict):
            trip.model_extra.update(additional)
        if extraction.get("duration_days") is not None:
            trip.model_extra["duration_days"] = extraction["duration_days"]

        return trip

    @staticmethod
    def parse_itinerary_response(response: dict[str, Any]) -> dict[str, Any]:
        """Parse the LLM's email itinerary analysis into structured data.

        Returns a dict suitable for merging into Trip.model_extra.
        """
        if not response.get("itinerary_found"):
            return {}

        result: dict[str, Any] = {
            "itinerary_confirmed": True,
            "itinerary_source": "email",
        }

        if response.get("raw_text"):
            result["itinerary_raw"] = response["raw_text"]
        if response.get("summary"):
            result["itinerary_summary"] = response["summary"]
        if response.get("ports_of_call"):
            result["ports_of_call"] = response["ports_of_call"]
        if response.get("key_details"):
            result.update(response["key_details"])
        if response.get("excursions"):
            result["excursions"] = response["excursions"]

        return result

    @staticmethod
    def parse_preferences_response(response: dict[str, Any]) -> dict[str, Any]:
        """Parse the LLM's preference analysis into model_extra."""
        result: dict[str, Any] = {}
        if response.get("likes"):
            result["preferences_likes"] = response["likes"]
        if response.get("dislikes"):
            result["preferences_dislikes"] = response["dislikes"]
        if response.get("patterns"):
            result["preferences_patterns"] = response["patterns"]
        if response.get("destination_suggestions"):
            result["destination_suggestions"] = response["destination_suggestions"]
        return result

    @staticmethod
    def parse_excursion_suggestions(response: dict[str, Any]) -> list[dict[str, Any]]:
        """Parse excursion suggestions into a list for Trip.excursions."""
        suggestions = response.get("suggestions", [])
        if isinstance(suggestions, list):
            return suggestions
        return []

    @staticmethod
    def parse_discovery_request(response: dict[str, Any]) -> dict[str, Any]:
        """Parse discovery-intent JSON without inventing missing facts."""
        if not isinstance(response, dict):
            return {}
        result: dict[str, Any] = {}
        for key in ("location", "category", "starting_point", "status_action"):
            value = response.get(key)
            if isinstance(value, str) and value.strip() and value.strip().casefold() != "null":
                result[key] = value.strip()
        limit = response.get("limit")
        if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
            result["limit"] = min(limit, 25)
        elif isinstance(limit, str):
            try:
                parsed = int(limit)
                if parsed > 0:
                    result["limit"] = min(parsed, 25)
            except ValueError:
                pass
        place_names = response.get("place_names")
        if isinstance(place_names, list):
            result["place_names"] = [
                str(name).strip()
                for name in place_names
                if isinstance(name, str) and str(name).strip()
            ]
        return result

    @staticmethod
    def parse_ports_response(response: dict[str, Any]) -> dict[str, Any]:
        """Parse port extraction response into model_extra updates."""
        result: dict[str, Any] = {}
        if response.get("ports_of_call"):
            result["ports_of_call"] = response["ports_of_call"]
        if response.get("dates_at_port"):
            result["dates_at_port"] = response["dates_at_port"]
        port_windows = response.get("port_windows")
        if isinstance(port_windows, dict):
            cleaned: dict[str, dict[str, str]] = {}
            for port, window in port_windows.items():
                if not isinstance(port, str) or not isinstance(window, dict):
                    continue
                cleaned_window = {
                    key: str(value).strip()
                    for key, value in window.items()
                    if key in {"date", "arrival_at", "departure_at", "latest_return_at"}
                    and value not in (None, "", "null")
                }
                if cleaned_window:
                    cleaned[port] = cleaned_window
            if cleaned:
                result["port_windows"] = cleaned
        if response.get("is_confirmed"):
            result["itinerary_confirmed"] = True
        return result
