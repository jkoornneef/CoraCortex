"""Tests for Vacation Planner models, store, and extractor."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from src.plugins.orchestrators.vacation.models import (
    Trip,
    TripCheckIn,
    TripType,
    TravelParty,
    VacationPhase,
)
from src.plugins.orchestrators.vacation.store import TripStore
from src.plugins.orchestrators.vacation.extractor import TripExtractor
from src.plugins.orchestrators.vacation.prompts import get_missing_fields


# ---------------------------------------------------------------------------
# Trip model
# ---------------------------------------------------------------------------

class TestTrip:
    def test_defaults(self):
        trip = Trip(trip_id="t1", name="Test Trip")
        assert trip.trip_id == "t1"
        assert trip.name == "Test Trip"
        assert trip.trip_type is None
        assert trip.destination is None
        assert trip.start_date is None
        assert trip.phase == VacationPhase.INITIAL_PLANNING.value
        assert trip.status == "active"
        assert trip.model_extra == {}

    def test_roundtrip_serialization(self):
        trip = Trip(
            trip_id="t1",
            name="Caribbean Cruise",
            trip_type=TripType.CRUISE,
            travel_party=TravelParty.FAMILY,
            destination="Caribbean",
            start_date="2027-01-15",
            end_date="2027-01-29",
            transport_mode="fly",
            phase=VacationPhase.ITINERARY_BUILDING.value,
            model_extra={"cruise_line": "Royal Caribbean"},
        )
        d = trip.to_dict()
        restored = Trip.from_dict(d)
        assert restored.trip_id == "t1"
        assert restored.trip_type == TripType.CRUISE
        assert restored.travel_party == TravelParty.FAMILY
        assert restored.destination == "Caribbean"
        assert restored.model_extra["cruise_line"] == "Royal Caribbean"
        assert restored.phase == VacationPhase.ITINERARY_BUILDING.value

    def test_to_context_block(self):
        trip = Trip(
            trip_id="t1",
            name="Family Cruise",
            destination="Aruba",
            start_date="2027-01-15",
            end_date="2027-01-29",
            trip_type=TripType.CRUISE,
            travel_party=TravelParty.FAMILY,
        )
        ctx = trip.to_context_block()
        assert "Family Cruise" in ctx
        assert "Aruba" in ctx
        assert "2027-01-15 to 2027-01-29" in ctx
        assert "cruise" in ctx
        assert "family" in ctx

    def test_to_context_block_minimal(self):
        trip = Trip(trip_id="t1", name="Trip")
        ctx = trip.to_context_block()
        assert "Trip" in ctx
        assert "Phase: initial_planning" in ctx


# ---------------------------------------------------------------------------
# VacationPhase
# ---------------------------------------------------------------------------

class TestVacationPhase:
    def test_all_phases(self):
        phases = list(VacationPhase)
        assert len(phases) == 6
        assert VacationPhase.INITIAL_PLANNING.value == "initial_planning"
        assert VacationPhase.POST_TRIP.value == "post_trip"


# ---------------------------------------------------------------------------
# TripStore
# ---------------------------------------------------------------------------

class TestTripStore:
    @pytest.fixture
    def store(self, tmp_path: Path):
        return TripStore(tmp_path / "trips.db")

    def test_save_and_get(self, store: TripStore):
        trip = Trip(
            trip_id="t1",
            name="Test Trip",
            destination="Aruba",
            created_at="2026-09-13T12:00:00",
        )
        store.save_trip(trip)
        retrieved = store.get_trip("t1")
        assert retrieved is not None
        assert retrieved.trip_id == "t1"
        assert retrieved.destination == "Aruba"

    def test_get_nonexistent(self, store: TripStore):
        assert store.get_trip("nonexistent") is None

    def test_get_active_trip(self, store: TripStore):
        trip = Trip(
            trip_id="t1",
            name="Active Trip",
            status="active",
            created_at="2026-09-13T12:00:00",
        )
        store.save_trip(trip)
        active = store.get_active_trip()
        assert active is not None
        assert active.trip_id == "t1"

    def test_get_active_trip_none(self, store: TripStore):
        assert store.get_active_trip() is None

    def test_list_trips(self, store: TripStore):
        for i in range(3):
            store.save_trip(Trip(
                trip_id=f"t{i}",
                name=f"Trip {i}",
                status="active" if i < 2 else "completed",
                created_at="2026-09-13T12:00:00",
            ))
        all_trips = store.list_trips()
        assert len(all_trips) == 3
        active_only = store.list_trips(status="active")
        assert len(active_only) == 2
        completed_only = store.list_trips(status="completed")
        assert len(completed_only) == 1

    def test_delete_trip(self, store: TripStore):
        store.save_trip(Trip(trip_id="t1", name="Trip", created_at="2026-09-13T12:00:00"))
        assert store.delete_trip("t1") is True
        assert store.get_trip("t1") is None
        assert store.delete_trip("nonexistent") is False

    def test_update_trip(self, store: TripStore):
        trip = Trip(trip_id="t1", name="Trip", created_at="2026-09-13T12:00:00")
        store.save_trip(trip)
        trip.destination = "Aruba"
        trip.phase = VacationPhase.ITINERARY_BUILDING.value
        store.save_trip(trip)
        retrieved = store.get_trip("t1")
        assert retrieved.destination == "Aruba"
        assert retrieved.phase == VacationPhase.ITINERARY_BUILDING.value


# ---------------------------------------------------------------------------
# TripCheckIn store
# ---------------------------------------------------------------------------

class TestTripCheckInStore:
    @pytest.fixture
    def store(self, tmp_path: Path):
        return TripStore(tmp_path / "trips.db")

    def test_save_and_get_checkins(self, store: TripStore):
        store.save_trip(Trip(trip_id="t1", name="Trip", created_at="2026-09-13T12:00:00"))
        ci = TripCheckIn(
            checkin_id="ci1",
            trip_id="t1",
            scheduled_at="2026-12-13T12:00:00",
            purpose="one_month_review",
        )
        store.save_checkin(ci)
        checkins = store.get_checkins_for_trip("t1")
        assert len(checkins) == 1
        assert checkins[0].purpose == "one_month_review"

    def test_pending_checkins(self, store: TripStore):
        store.save_trip(Trip(trip_id="t1", name="Trip", created_at="2026-09-13T12:00:00"))
        store.save_checkin(TripCheckIn(
            checkin_id="ci1", trip_id="t1",
            scheduled_at="2026-10-01T12:00:00", purpose="review",
        ))
        store.save_checkin(TripCheckIn(
            checkin_id="ci2", trip_id="t1",
            scheduled_at="2026-11-01T12:00:00", purpose="prep",
        ))
        pending = store.get_pending_checkins(before_iso="2026-10-15T00:00:00")
        assert len(pending) == 1
        assert pending[0].checkin_id == "ci1"

    def test_mark_checkin_complete(self, store: TripStore):
        store.save_trip(Trip(trip_id="t1", name="Trip", created_at="2026-09-13T12:00:00"))
        store.save_checkin(TripCheckIn(
            checkin_id="ci1", trip_id="t1",
            scheduled_at="2026-10-01T12:00:00", purpose="review",
        ))
        assert store.mark_checkin_complete("ci1", notes="Done!") is True
        checkins = store.get_checkins_for_trip("t1")
        assert checkins[0].completed is True
        assert checkins[0].notes == "Done!"
        # Double-complete returns False
        assert store.mark_checkin_complete("ci1") is False


# ---------------------------------------------------------------------------
# TripExtractor
# ---------------------------------------------------------------------------

class TestTripExtractor:
    def test_merge_into_trip(self):
        trip = Trip(trip_id="t1", name="Trip")
        extraction = {
            "destination": "Caribbean",
            "trip_type": "cruise",
            "travel_party": "family",
            "start_date": "2027-01-15",
            "transport_mode": "fly",
            "additional_info": {"cruise_line": "Royal Caribbean"},
        }
        updated = TripExtractor.merge_into_trip(trip, extraction)
        assert updated.destination == "Caribbean"
        assert updated.trip_type == TripType.CRUISE
        assert updated.travel_party == TravelParty.FAMILY
        assert updated.start_date == "2027-01-15"
        assert updated.transport_mode == "fly"
        assert updated.model_extra["cruise_line"] == "Royal Caribbean"

    def test_merge_preserves_existing(self):
        trip = Trip(trip_id="t1", name="Trip", destination="Aruba")
        extraction = {
            "destination": "Caribbean",  # should NOT overwrite
            "trip_type": "cruise",
        }
        updated = TripExtractor.merge_into_trip(trip, extraction)
        assert updated.destination == "Aruba"  # preserved

    def test_merge_ignores_invalid_enum(self):
        trip = Trip(trip_id="t1", name="Trip")
        extraction = {"trip_type": "invalid_type"}
        updated = TripExtractor.merge_into_trip(trip, extraction)
        assert updated.trip_type is None

    def test_parse_json_clean(self):
        result = TripExtractor._parse_json('{"destination": "Aruba"}')
        assert result == {"destination": "Aruba"}

    def test_parse_json_with_fences(self):
        result = TripExtractor._parse_json('```json\n{"destination": "Aruba"}\n```')
        assert result == {"destination": "Aruba"}

    def test_parse_json_invalid(self):
        result = TripExtractor._parse_json("not json at all")
        assert result == {}


# ---------------------------------------------------------------------------
# Prompts / get_missing_fields
# ---------------------------------------------------------------------------

class TestGetMissingFields:
    def test_initial_planning_missing_destination(self):
        trip = Trip(trip_id="t1", name="Trip", start_date="2027-01-15")
        missing = get_missing_fields(trip)
        assert "destination" in missing
        assert "start_date" not in missing

    def test_initial_planning_missing_dates(self):
        trip = Trip(trip_id="t1", name="Trip", destination="Aruba")
        missing = get_missing_fields(trip)
        assert "start_date" in missing
        assert "destination" not in missing

    def test_initial_planning_complete(self):
        trip = Trip(
            trip_id="t1", name="Trip",
            destination="Aruba", start_date="2027-01-15",
        )
        missing = get_missing_fields(trip)
        assert missing == []
