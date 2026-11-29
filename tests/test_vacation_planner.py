"""Tests for Vacation Planner models, store, and extractor."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.plugins.orchestrators.vacation.models import (
    Trip,
    TripCheckIn,
    Reservation,
    ReservationStatus,
    ReservationType,
    TripType,
    TravelParty,
    VacationPhase,
)
from src.plugins.orchestrators.vacation.store import TripStore
from src.plugins.orchestrators.vacation.extractor import TripExtractor
from src.plugins.orchestrators.vacation.prompts import get_missing_fields
from src.plugins.orchestrators.vacation.discovery import (
    DISCOVERY_KEY,
    apply_attraction_preferences,
    build_candidate_routes,
    build_route_shape_comparison,
    build_segment_chain,
    calculate_distance_budget,
    calculate_trip_fit,
    destination_point,
    fit_attractions,
    merge_discovery_intake,
    next_discovery_question,
    next_segment_start,
    resolve_named_region,
    resolve_region_candidates,
)
from src.llm.time_duration import (
    calendar_days_for_workdays,
    parse_duration,
    resolve_date_span,
)
from src.plugins.orchestrators.vacation.dependencies import (
    evaluate_dependencies,
    find_reservation_conflicts,
)
from src.plugins.orchestrators.vacation.segments import (
    TripSegment,
    build_mixed_trip_segments,
    transfer_start_from_arrival,
    validate_mixed_trip,
)
from src.plugins.orchestrators.vacation.comparison import (
    ComparisonCandidate,
    build_research_links,
    rank_comparison_candidates,
)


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

    def test_expert_workspace_contract(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import (
            VacationPlannerOrchestrator,
        )

        store = TripStore(tmp_path / "trips.db")
        planner = VacationPlannerOrchestrator(trip_store=store)
        workspace = planner.get_workspace()

        assert workspace.title == "Vacation workspace"
        assert {surface.surface_id for surface in workspace.surfaces} >= {
            "overview",
            "itinerary",
            "map",
            "reservations",
            "checklist",
            "comparison",
        }
        refreshed = planner.refresh_workspace()
        assert "overview" in refreshed
        assert "reservations" in refreshed

    def test_map_payload_includes_destination_and_segments(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import (
            VacationPlannerOrchestrator,
        )

        trip = Trip(
            trip_id="map-trip",
            name="Map Trip",
            destination="Candidate West",
            model_extra={
                DISCOVERY_KEY: {"origin": "Toronto"},
                "road_trip_candidate_selected": {
                    "destination": "Candidate West",
                    "destination_lat": 44.0,
                    "destination_lon": -78.0,
                },
                "road_trip_segments": [
                    {
                        "side": "outbound",
                        "origin": "Toronto",
                        "destination": "Candidate West",
                        "travel_date": "2026-12-01",
                    },
                ],
            },
        )
        store = TripStore(tmp_path / "trips.db")
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = trip

        payload = planner.get_map_payload()

        assert payload["zoom"] == 5
        assert any(
            node["label"] == "Toronto"
            for node in payload["nodes"]
        )
        assert any(
            node["label"] == "Candidate West"
            for node in payload["nodes"]
        )
        assert payload["legs"][0]["side"] == "outbound"

    def test_map_html_is_leaflet_and_openstreetmap(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import (
            VacationPlannerOrchestrator,
        )

        trip = Trip(trip_id="map-trip", name="Map Trip")
        store = TripStore(tmp_path / "trips.db")
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = trip

        html = planner.get_map_html()
        assert "vacation-map" in html
        assert "data-nodes" in html
        assert "data-legs" in html
        assert "<script" not in html.casefold()

    def test_lifecycle_active_and_post_trip_by_frozen_date(self, tmp_path):
        from datetime import datetime, timezone
        from src.clock import freeze_time, use_real_time
        from src.plugins.orchestrators.vacation.planner import (
            VacationPlannerOrchestrator,
        )

        trip = Trip(
            trip_id="lifecycle",
            name="Lifecycle Trip",
            destination="Aruba",
            start_date="2026-12-01",
            end_date="2026-12-05",
            model_extra={"itinerary_confirmed": True, "bookings_complete": True},
        )
        store = TripStore(tmp_path / "trips.db")
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = trip

        freeze_time(datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc))
        try:
            assert planner._determine_phase() == VacationPhase.ACTIVE
            active = planner._handle_active_trip("How are plans?", {})
            assert "currently active" in active.message.lower()

            freeze_time(datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc))
            assert planner._determine_phase() == VacationPhase.POST_TRIP
            post = planner._handle_post_trip("Favorite: snorkeling")
            assert "saved" in post.message.lower()

            archived = planner._handle_post_trip("archive trip")
            assert "archived" in archived.message.lower()
            assert trip.status == "completed"
        finally:
            use_real_time()

    def test_active_trip_reservation_update_rechecks_dependencies(self, tmp_path):
        from datetime import datetime, timezone
        from src.clock import freeze_time, use_real_time
        from src.plugins.orchestrators.vacation.planner import (
            VacationPlannerOrchestrator,
        )

        trip = Trip(
            trip_id="active-update",
            name="Active Trip",
            destination="Miami",
            start_date="2026-12-01",
            end_date="2026-12-05",
            model_extra={"itinerary_confirmed": True, "bookings_complete": True},
        )
        store = TripStore(tmp_path / "trips.db")
        flight = Reservation(
            reservation_id="flight-1",
            trip_id=trip.trip_id,
            reservation_type=ReservationType.FLIGHT,
            name="AA 123",
            start_at="2026-12-01T12:00",
            confirmed=True,
        )
        store.save_reservation(flight)
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = trip

        freeze_time(datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc))
        try:
            response = planner._maybe_update_active_reservation(
                "The flight changed to 2026-12-02 at 06:30"
            )
            assert response is not None
            updated = store.get_reservation("flight-1")
            assert updated is not None
            assert updated.start_at == "2026-12-02 06:30"
        finally:
            use_real_time()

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


class TestVacationRouting:
    @pytest.mark.parametrize("query", [
        "When did we visit Aruba in 1999?",
        "What did we do in St Kitts?",
    ])
    def test_past_trip_questions_do_not_match_orchestrator(self, tmp_path, query):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        planner = VacationPlannerOrchestrator(TripStore(tmp_path / "trips.db"))
        planner._trip = Trip(
            trip_id="trip-1", name="St Kitts", destination="St Kitts",
        )

        assert not planner.can_handle(query, [])
        assert not planner.matches_query(query)

    def test_explicit_future_visit_matches_orchestrator(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        planner = VacationPlannerOrchestrator(TripStore(tmp_path / "trips.db"))

        assert planner.matches_query("I'd like to visit Aruba")

    def test_ambiguous_activity_question_uses_matching_active_trip(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        store = TripStore(tmp_path / "trips.db")
        store.save_trip(Trip(
            trip_id="trip-1", name="Caribbean cruise", destination="Caribbean",
            ports_of_call=["St Kitts"],
        ))
        planner = VacationPlannerOrchestrator(store)

        assert planner.can_handle("What can we do in St Kitts?", [])

    def test_ambiguous_activity_question_declines_nonmatching_trip(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        planner = VacationPlannerOrchestrator(TripStore(tmp_path / "trips.db"))
        planner._trip = Trip(
            trip_id="trip-1", name="Aruba", destination="Aruba",
        )

        assert not planner.can_handle("What can we do in St Kitts?", [])

    def test_ambiguous_activity_question_declines_without_active_trip(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        planner = VacationPlannerOrchestrator(TripStore(tmp_path / "trips.db"))

        assert not planner.can_handle("What can we do in St Kitts?", [])

    def test_dispatcher_sends_historical_question_past_active_planner(self, tmp_path):
        from src.main import PersonalAssistant
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        class ReachedClassifier(Exception):
            pass

        class Classifier:
            def classify(self, query, capabilities, **kwargs):
                raise ReachedClassifier

        class ActiveVacation:
            name = "vacation_planner"
            phase = "itinerary_building"

            def __init__(self, planner):
                self.planner = planner

            def can_handle(self, message, history):
                return self.planner.can_handle(message, history)

        class OrchestratorRegistry:
            def __init__(self, orchestrator):
                self.orchestrator = orchestrator

            def get_active(self):
                return self.orchestrator

        class SkillRegistry:
            @staticmethod
            def all_capabilities():
                return []

        class Assistant:
            _answer_impl = PersonalAssistant._answer_impl
            _publish_orchestrator_mode = PersonalAssistant._publish_orchestrator_mode

            def __init__(self, orchestrator):
                self.registry = type("Registry", (), {
                    "orchestrator_registry": OrchestratorRegistry(orchestrator),
                    "skill_registry": SkillRegistry(),
                })()
                self.action_classifier = Classifier()
                self._resolve_subject_question = lambda conversation, query: None
                self._plugin_mode_turn = lambda query, conversation: None
                self._orchestrator_llm_call = lambda *args, **kwargs: ""

        planner = VacationPlannerOrchestrator(TripStore(tmp_path / "trips.db"))
        planner._trip = Trip(
            trip_id="trip-1", name="Caribbean cruise", destination="Caribbean",
            ports_of_call=["St Kitts"],
        )
        assistant = Assistant(ActiveVacation(planner))

        with pytest.raises(ReachedClassifier):
            assistant._answer_impl("When did we visit Aruba in 1999?")


class TestComparisonCandidates:
    def test_many_to_many_ranking_uses_supplied_evidence(self):
        candidates = [
            ComparisonCandidate(
                candidate_id="h1",
                category="hotel",
                name="Family Hotel",
                price=180,
                currency="USD",
                rating=4.5,
                detour_miles=2,
                parking="Free included",
                breakfast="Included",
                dinner_nearby="Two restaurants",
                notes="Family-friendly pool and quiet rooms",
            ),
            ComparisonCandidate(
                candidate_id="h2",
                category="hotel",
                name="Nightlife Hotel",
                price=220,
                currency="USD",
                rating=4.2,
                detour_miles=8,
                parking="$30 nightly",
                breakfast="None",
                dinner_nearby="On site",
                notes="Nightclub and adult entertainment",
            ),
        ]
        ranked = rank_comparison_candidates(
            candidates,
            priorities=["family-friendly", "free parking", "breakfast"],
        )
        assert ranked[0]["candidate"]["candidate_id"] == "h1"
        assert "free" in " ".join(ranked[0]["evidence"]).casefold()

    def test_unknown_values_remain_unknown(self):
        candidate = ComparisonCandidate(
            candidate_id="h1",
            category="hotel",
            name="Unknown Hotel",
        )
        ranked = rank_comparison_candidates([candidate])
        assert ranked[0]["candidate"]["price"] is None
        assert ranked[0]["candidate"]["rating"] is None
        assert ranked[0]["evidence"] == []


class TestMixedTripSegments:
    def test_flight_to_port_transfer_uses_flight_buffer(self):
        start = transfer_start_from_arrival(
            "2026-12-10T14:05",
            buffer_hours=0.75,
        )
        assert start == "2026-12-10T14:50:00+00:00"

    def test_mixed_chain_has_specialists_and_seven_segments(self):
        segments = build_mixed_trip_segments(
            origin="Toronto",
            airport_origin="YYZ",
            airport_destination="MIA",
            port_destination="Miami cruise port",
            cruise_start_at="2026-12-11T16:00",
            airport_return="MIA",
            home_destination="Toronto",
            cruise_end_at="2026-12-18T09:00",
            airport_home_arrival="2026-12-18T13:00",
            transfer_buffer_hours=0.75,
        )
        fit = validate_mixed_trip(segments)
        assert len(segments) == 7
        assert fit.segment_count == 7
        assert fit.feasible is True
        assert fit.total_buffer_hours >= 2.0

    def test_mixed_chain_reports_late_start_as_infeasible(self):
        segments = build_mixed_trip_segments(
            origin="Toronto",
            airport_origin="YYZ",
            airport_destination="MIA",
            port_destination="Miami cruise port",
            cruise_start_at="2026-12-11T16:00",
            airport_return="MIA",
            home_destination="Toronto",
            cruise_end_at="2026-12-18T09:00",
            airport_home_arrival="2026-12-18T13:00",
            transfer_buffer_hours=0.75,
        )
        delayed = list(segments)
        airport_to_port = delayed[2]
        delayed[2] = TripSegment(
            segment_id=airport_to_port.segment_id,
            kind=airport_to_port.kind,
            origin=airport_to_port.origin,
            destination=airport_to_port.destination,
            start_at="2026-12-11T16:30",
            deadline_at="2026-12-11T16:00",
            transfer_buffer_hours=airport_to_port.transfer_buffer_hours,
            specialist=airport_to_port.specialist,
            plan=airport_to_port.plan,
        )
        fit = validate_mixed_trip(delayed)
        assert fit.feasible is False
        assert fit.alternatives

    def test_research_links_are_provider_neutral(self):
        links = build_research_links(
            category="hotel",
            destination="Miami",
        )
        assert "google.com/search" in links["google_search"]
        assert "google.com/maps/search" in links["google_maps"]

    def test_execute_mixed_trip_keeps_specialists_isolated(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import (
            VacationPlannerOrchestrator,
        )

        class SpecialistMock(MockSkill):
            def execute(self, **kwargs):
                self.calls.append((kwargs,))
                return {
                    "success": True,
                    "output": "Specialist result",
                    "data": {"arrival_at": kwargs.get("travel_date") or "2026-12-11"},
                }

        store = TripStore(tmp_path / "mixed.db")
        trip = Trip(trip_id="mixed", name="Mixed Trip")
        trip.model_extra["mixed_trip_segments"] = [
            segment.to_dict()
            for segment in build_mixed_trip_segments(
                origin="Toronto",
                airport_origin="YYZ",
                airport_destination="MIA",
                port_destination="Miami cruise port",
                cruise_start_at="2026-12-11T16:00",
                airport_return="MIA",
                home_destination="Toronto",
                cruise_end_at="2026-12-18T09:00",
                airport_home_arrival="2026-12-18T13:00",
                transfer_buffer_hours=0.75,
            )
        ]
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = trip
        road = SpecialistMock("road_trip_planner")
        flight = SpecialistMock("flight_planner")
        registry = MockSkillRegistry({
            "road_trip_planner": road,
            "flight_planner": flight,
        })

        result = planner.execute_mixed_trip_segments(
            skill_registry=registry,
        )

        assert result is not None
        assert len(result["segments"]) == 7
        assert len(road.calls) == 4
        assert len(flight.calls) == 2


class TestDependencyRules:
    def test_overlapping_hotels_are_a_conflict(self):
        reservations = [
            Reservation(
                reservation_id="h1",
                trip_id="t1",
                reservation_type=ReservationType.HOTEL,
                name="Hotel A",
                start_at="2026-12-01",
                end_at="2026-12-04",
                confirmed=True,
            ),
            Reservation(
                reservation_id="h2",
                trip_id="t1",
                reservation_type=ReservationType.HOTEL,
                name="Hotel B",
                start_at="2026-12-03",
                end_at="2026-12-06",
                confirmed=True,
            ),
        ]
        conflicts = find_reservation_conflicts(reservations)
        assert len(conflicts) == 1
        assert conflicts[0].conflict_type == "overlap"

    def test_early_flight_requires_hotel_or_not_needed(self):
        trip = Trip(
            trip_id="t1",
            name="Trip",
            start_date="2026-12-01",
            end_date="2026-12-05",
        )
        flight = Reservation(
            reservation_id="f1",
            trip_id="t1",
            reservation_type=ReservationType.FLIGHT,
            name="AA 123",
            start_at="2026-12-01T06:30",
            confirmed=True,
        )
        result = evaluate_dependencies(
            trip,
            [flight],
            now_iso="2026-11-26T12:00:00+00:00",
        )
        assert any(
            item.rule_id == "hotel_before_early_flight"
            for item in result.items
        )

    def test_cancellation_deadline_is_open_item(self):
        trip = Trip(trip_id="t1", name="Trip")
        hotel = Reservation(
            reservation_id="h1",
            trip_id="t1",
            reservation_type=ReservationType.HOTEL,
            name="Hotel",
            cancellation_deadline="2026-11-28T12:00:00+00:00",
            confirmed=True,
        )
        result = evaluate_dependencies(
            trip,
            [hotel],
            now_iso="2026-11-26T12:00:00+00:00",
        )
        assert any(
            item.rule_id.startswith("cancellation_deadline:")
            for item in result.items
        )

    def test_not_needed_suppresses_rule(self):
        trip = Trip(
            trip_id="t1",
            name="Trip",
            start_date="2026-12-01",
            end_date="2026-12-05",
            model_extra={"dependency_not_needed": ["airport_transfer"]},
        )
        flight = Reservation(
            reservation_id="f1",
            trip_id="t1",
            reservation_type=ReservationType.FLIGHT,
            name="AA 123",
            start_at="2026-12-01T12:00",
            confirmed=True,
        )
        result = evaluate_dependencies(
            trip,
            [flight],
            now_iso="2026-11-26T12:00:00+00:00",
        )
        assert not any(
            item.rule_id == "airport_transfer"
            for item in result.items
        )

    def test_mark_bookings_complete_is_blocked_by_open_dependency(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import (
            VacationPlannerOrchestrator,
        )
        store = TripStore(tmp_path / "trips.db")
        trip = Trip(
            trip_id="t1",
            name="Trip",
            destination="Miami",
            start_date="2026-12-01",
            end_date="2026-12-05",
            model_extra={"international": True},
        )
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = trip

        actions = planner.mark_bookings_complete()

        assert any("Bookings remain blocked" in action for action in actions)
        assert trip.model_extra.get("bookings_complete") is not True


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

    def test_reservation_roundtrip_and_confirmation(self, store: TripStore):
        trip = Trip(trip_id="reservation-trip", name="Miami trip")
        store.save_trip(trip)
        reservation = Reservation(
            reservation_id="hotel-1",
            trip_id="reservation-trip",
            reservation_type=ReservationType.HOTEL,
            name="Miami Hotel",
            confirmation_number="ABC123",
            start_at="2026-12-01",
            end_at="2026-12-03",
            location="Miami",
            source="manual",
        )
        store.save_reservation(reservation)

        candidates = store.list_reservations(
            "reservation-trip",
            confirmed=False,
        )
        assert len(candidates) == 1
        assert candidates[0].confirmed is False

        confirmed = store.confirm_reservation(
            "hotel-1",
            status=ReservationStatus.BOOKED,
        )
        assert confirmed is not None
        assert confirmed.confirmed is True
        assert confirmed.status == ReservationStatus.BOOKED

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

    def test_parse_manual_reservation_is_unconfirmed(self):
        trip = Trip(trip_id="trip-1", name="Miami")
        reservation = TripExtractor.parse_manual_reservation(
            trip,
            "I booked the Miami Marriott, confirmation ABC123 for $450",
        )
        assert reservation is not None
        assert reservation.reservation_type == ReservationType.HOTEL
        assert reservation.confirmation_number == "ABC123"
        assert reservation.confirmed is False

    def test_parse_email_reservation_candidates(self):
        trip = Trip(trip_id="trip-1", name="Cruise")
        reservations = TripExtractor.parse_reservation_candidates(
            trip,
            {
                "reservation_candidates": [
                    {
                        "reservation_type": "flight",
                        "name": "Flight AA123",
                        "provider": "American",
                        "confirmation_number": "XYZ789",
                        "start_at": "2026-12-01T10:00",
                        "location": "Miami",
                    },
                ],
            },
            source="email",
        )
        assert len(reservations) == 1
        assert reservations[0].reservation_type == ReservationType.FLIGHT
        assert reservations[0].source == "email"
        assert reservations[0].confirmed is False

    def test_manual_capture_requires_confirmation(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import (
            VacationPlannerOrchestrator,
        )

        store = TripStore(tmp_path / "trips.db")
        trip = Trip(trip_id="trip-1", name="Miami trip")
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = trip

        response = planner._capture_manual_reservation(
            "I booked the Miami Marriott, confirmation ABC123"
        )
        assert response is not None
        assert "confirmed" in response.message.lower()
        pending = trip.model_extra["pending_reservation_ids"]
        assert len(pending) == 1
        assert store.list_reservations("trip-1", confirmed=False)

        confirmed = planner._answer_pending_reservation("Yes, confirmed")
        assert confirmed is not None
        assert store.list_reservations("trip-1", confirmed=True)

    def test_open_road_trip_discovery_state(self):
        trip = Trip(trip_id="t1", name="Western Road Trip")
        extraction = {
            "duration_days": 3,
            "trip_type": "road_trip",
            "transport_mode": "drive",
            "additional_info": {
                "direction_or_region": "out west",
                "must_visit": [],
            },
        }
        TripExtractor.merge_into_trip(trip, extraction)
        state = merge_discovery_intake(
            trip.model_extra,
            message="Plan a 3 day road trip out west",
            extraction=extraction,
            discovery_enabled=True,
        )
        assert state["duration_days"] == 3
        assert state["direction_or_region"] == "out west"
        assert state["must_visit"] == []
        assert next_discovery_question(state) == (
            "What city or location should I use as the starting point?"
        )

    def test_two_week_request_asks_weekend_inclusion(self):
        trip = Trip(trip_id="t2", name="Vacation")
        extraction = {
            "duration_days": 14,
            "trip_type": "road_trip",
            "additional_info": {},
        }
        TripExtractor.merge_into_trip(trip, extraction)
        state = merge_discovery_intake(
            trip.model_extra,
            message="We want a 2 week vacation",
            extraction=extraction,
            discovery_enabled=True,
        )
        question = next_discovery_question(state)
        assert state["duration_days"] == 14
        assert "include weekends" in question

    def test_weekend_inclusion_answer_is_persisted(self):
        model_extra = {
            DISCOVERY_KEY: {
                "duration_days": 14,
                "duration_basis": "calendar",
                "weekend_inclusion_answered": False,
            },
        }
        state = merge_discovery_intake(
            model_extra,
            message="We mean 10 workdays, not the weekends",
            extraction={"duration_days": 14, "additional_info": {}},
            answering="Should those 2 weeks include weekends as calendar days?",
            discovery_enabled=True,
        )
        assert state["weekend_inclusion_answered"] is True
        assert state["duration_basis"] == "workdays"


class TestRoadTripDiscoveryBudget:
    def test_attraction_preferences_rank_and_reject(self):
        options = [
            {"name": "Museum"},
            {"name": "Park"},
            {"name": "Lookout"},
        ]
        reranked = apply_attraction_preferences(
            options,
            ranked_names=["Lookout", "Museum"],
            rejected_names=["Park"],
        )
        assert [item["name"] for item in reranked] == [
            "Lookout",
            "Museum",
        ]

    def test_attraction_preference_change_is_persisted(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import (
            VacationPlannerOrchestrator,
        )

        store = TripStore(tmp_path / "trips.db")
        trip = Trip(trip_id="preference-trip", name="Western Road Trip")
        trip.model_extra[DISCOVERY_KEY] = {
            "duration_days": 3,
            "driving_share": 0.75,
        }
        trip.model_extra["road_trip_segments"] = [
            {
                "side": "outbound",
                "attractions": [
                    {"name": "Museum"},
                    {"name": "Park"},
                ],
                "deferred_attractions": [],
            },
        ]
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = trip

        response = planner._maybe_answer_attraction_preferences(
            "rank Park, Museum; reject Museum"
        )

        assert response is not None
        saved = store.get_trip(trip.trip_id)
        preferences = saved.model_extra["road_trip_attraction_preferences"]
        assert "Park" in preferences["ranked_names"]
        assert preferences["rejected_names"] == ["Museum"]
        assert "Park" in response.message

    def test_route_shape_comparison_requires_distinct_return_option(self):
        class StubGeo:
            def resolve(self, query):
                if query == "Toronto":
                    return SimpleNamespace(
                        lat=43.65,
                        lon=-79.38,
                        address={"country": "Canada"},
                    )
                return SimpleNamespace(
                    lat=44.0,
                    lon=-78.0,
                    address={"country": "Canada"},
                )

            def reverse(self, lat, lon):
                return SimpleNamespace(address={"country": "Canada"})

        class StubRoute:
            def __init__(self, distance_m, duration_s, signature):
                self.total_distance_m = distance_m
                self.total_duration_s = duration_s
                self.points = tuple(
                    SimpleNamespace(lat=lat, lon=lon)
                    for lat, lon in signature
                )

        class StubRouting:
            def route(self, origin, destination, **kwargs):
                return StubRoute(
                    600 * 1609.344,
                    10 * 3600,
                    [(43.65, -79.38), (44.0, -78.0)],
                )

            def route_options(self, origin, destination, **kwargs):
                return [
                    StubRoute(
                        600 * 1609.344,
                        10 * 3600,
                        [(44.0, -78.0), (43.65, -79.38)],
                    ),
                    StubRoute(
                        650 * 1609.344,
                        11 * 3600,
                        [(44.0, -78.0), (43.2, -77.0), (43.65, -79.38)],
                    ),
                ]

        comparison = build_route_shape_comparison(
            origin="Toronto",
            destination="Candidate West",
            destination_lat=44.0,
            destination_lon=-78.0,
            geocoding_service=StubGeo(),
            routing_service=StubRouting(),
        )
        assert comparison.loop_available is True
        assert comparison.loop_miles > comparison.out_and_back_miles
        assert comparison.border_crossing is False
        assert comparison.loop_return_via_points

    def test_trip_fit_reports_infeasible_driving_and_dwell(self):
        fit = calculate_trip_fit(
            duration_days=3,
            daily_drive_hours=8,
            driving_share=0.75,
            segments=[
                {"plan": {"total_driving_hours": 12}},
                {"plan": {"total_driving_hours": 12}},
            ],
            selected_attractions=[{"name": "Museum"}] * 20,
            dwell_hours_per_attraction=1.5,
        )
        assert fit.feasible is False
        assert "Driving totals" in fit.details[0]
        assert "Attraction dwell totals" in fit.details[1]

    def test_named_region_resolution_rejects_cardinal_phrase(self):
        class StubGeo:
            def search(self, query, limit=1):
                raise AssertionError("cardinal phrases must not call region search")

        assert resolve_named_region("out west", StubGeo()) is None

    def test_named_region_candidates_are_grounded(self):
        class StubGeo:
            def search(self, query, limit=1):
                from types import SimpleNamespace
                coords = {
                    "Florida": (27.8, -81.5),
                    "Florida west": (27.2, -82.4),
                    "Florida east": (27.9, -80.1),
                }
                lat, lon = coords.get(query, (0.0, 0.0))
                if lat == 0:
                    return []
                return [SimpleNamespace(
                    lat=lat,
                    lon=lon,
                    display_name=f"{query}, United States",
                    kind="state",
                    address={"state": "Florida", "country": "USA"},
                )]

        candidates = resolve_region_candidates("Florida", StubGeo())
        assert len(candidates) >= 1
        assert candidates[0].display_name.startswith("Florida")

    def test_place_only_region_expands_to_50km_candidates(self):
        class StubGeo:
            def search(self, query, limit=1):
                from types import SimpleNamespace
                if "Poconos" not in query:
                    return []
                return [SimpleNamespace(
                    lat=41.0777,
                    lon=-75.0961,
                    display_name="Country Club of the Poconos",
                    kind="unknown",
                    place_class="recreation_ground",
                    category="landuse",
                    address={"state": "Pennsylvania", "country": "USA"},
                )]

        candidates = resolve_region_candidates("The Poconos", StubGeo())
        assert len(candidates) == 3
        assert all(candidate.point_only for candidate in candidates)
        assert all(candidate.radius_km == 50 for candidate in candidates)

    def test_parse_two_weeks_as_calendar_duration_with_ambiguity(self):
        parsed = parse_duration("We want a 2 week vacation")
        assert parsed is not None
        assert parsed.duration_days == 14
        assert parsed.basis == "calendar"
        assert parsed.ambiguity == "week_count"

    def test_parse_workdays_and_resolve_inclusive_span(self):
        parsed = parse_duration("Plan 10 working days")
        assert parsed is not None
        assert parsed.basis == "workdays"
        assert parsed.workdays == 10
        assert calendar_days_for_workdays(10) == 14
        assert resolve_date_span(
            start_date="2026-12-01",
            duration_days=14,
        ) == ("2026-12-01", "2026-12-14")

    def test_three_day_out_and_back_budget(self):
        budget = calculate_distance_budget(
            3,
            8,
            driving_share=0.75,
            average_speed_mph=55,
        )
        assert budget.driving_days == 2.25
        assert budget.attraction_days == 0.75
        assert budget.driving_hours_each_way == 9
        assert budget.max_one_way_miles == 495

    def test_invalid_distance_budget_inputs_raise(self):
        with pytest.raises(ValueError):
            calculate_distance_budget(0, 8)
        with pytest.raises(ValueError):
            calculate_distance_budget(3, 0)

    def test_open_request_starts_one_question_intake(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import (
            VacationPlannerOrchestrator,
        )

        store = TripStore(tmp_path / "trips.db")
        planner = VacationPlannerOrchestrator(trip_store=store)

        def mock_llm(prompt, system=""):
            return json.dumps({
                "name": "Western Road Trip",
                "trip_type": "road_trip",
                "transport_mode": "drive",
                "duration_days": 3,
                "additional_info": {
                    "direction_or_region": "out west",
                },
            })

        response = planner.handle_message(
            "Plan a 3 day road trip out west",
            [],
            llm_call=mock_llm,
            rag_search=lambda query: [],
            skill_registry=MockSkillRegistry(),
            now_iso="2026-11-23T12:00:00",
        )

        assert response.needs_input is True
        assert "starting point" in response.message.lower()
        saved = store.get_active_trip()
        assert saved is not None
        assert saved.model_extra[DISCOVERY_KEY]["duration_days"] == 3

    def test_destination_point_moves_west(self):
        lat, lon = destination_point(
            43.0,
            -79.0,
            270,
            495 * 1609.344,
        )
        assert abs(lat - 43.0) < 0.5
        assert lon < -85.0

    def test_candidate_routes_are_measured_and_feasible(self):
        class StubGeo:
            def resolve(self, query):
                if query == "Toronto":
                    return SimpleNamespace(
                        lat=43.6532,
                        lon=-79.3832,
                        display_name="Toronto, Ontario",
                    )
                return SimpleNamespace(
                    lat=41.0,
                    lon=-80.0,
                    display_name=query,
                )

            def reverse(self, lat, lon):
                return SimpleNamespace(
                    display_name=f"Candidate {lat:.2f}, {lon:.2f}",
                )

        class StubRoute:
            def route(self, origin, destination, *, via=()):
                return SimpleNamespace(
                    total_distance_m=600 * 1609.344,
                    total_duration_s=10 * 3600,
                    provider="stub",
                )

        budget = calculate_distance_budget(
            3,
            8,
            driving_share=0.75,
            average_speed_mph=55,
        )
        candidates = build_candidate_routes(
            origin="Toronto",
            direction="out west",
            must_visit=[],
            budget=budget,
            geocoding_service=StubGeo(),
            routing_service=StubRoute(),
        )

        assert len(candidates) == 3
        assert candidates[0].round_trip_miles == 1200
        assert candidates[0].round_trip_hours == 20
        assert candidates[0].feasible is False

    def test_candidate_selection_is_persisted(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import (
            VacationPlannerOrchestrator,
        )

        store = TripStore(tmp_path / "trips.db")
        trip = Trip(trip_id="candidate-trip", name="Western Road Trip")
        trip.model_extra["road_trip_candidates"] = [
            {
                "label": "West",
                "destination": "Candidate West",
                "round_trip_miles": 480,
                "round_trip_hours": 16,
                "feasible": True,
            },
            {
                "label": "Northwest",
                "destination": "Candidate Northwest",
                "round_trip_miles": 500,
                "round_trip_hours": 17,
                "feasible": True,
            },
        ]
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = trip

        response = planner._maybe_answer_candidate_route("2")

        assert response is not None
        assert "Northwest" in response.message
        saved = store.get_trip(trip.trip_id)
        assert saved is not None
        assert saved.model_extra["road_trip_candidate_selected"]["index"] == 2

    def test_selected_candidate_hands_off_outbound_and_return(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import (
            VacationPlannerOrchestrator,
        )

        store = TripStore(tmp_path / "trips.db")
        trip = Trip(
            trip_id="handoff-trip",
            name="Western Road Trip",
            start_date="2026-12-01",
        )
        trip.model_extra[DISCOVERY_KEY] = {
            "origin": "Toronto",
            "duration_days": 3,
        }
        trip.model_extra["road_trip_candidate_selected"] = {
            "index": 1,
            "label": "West",
            "destination": "Candidate West",
            "one_way_hours": 8,
            "feasible": True,
        }
        store.save_trip(trip)

        skill = MockSkill(
            "road_trip_planner",
            result={
                "success": True,
                "output": "Measured road-trip segment.",
                "data": {
                    "days": [{"date": "2026-12-01", "arrive_at": "23:30"}],
                },
            },
        )
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = trip

        response = planner._handoff_selected_candidate(
            skill_registry=MockSkillRegistry({
                "road_trip_planner": skill,
            }),
        )

        assert response is not None
        assert "outbound and return segment chains" in response.message.lower()
        saved = store.get_trip(trip.trip_id)
        segments = saved.model_extra["road_trip_segments"]
        assert [segment["side"] for segment in segments] == [
            "outbound",
            "return",
        ]
        assert segments[0]["origin"] == "Toronto"
        assert segments[0]["destination"] == "Candidate West"
        assert segments[1]["travel_date"] == "2026-12-02"
        assert len(skill.calls) == 6

    def test_attraction_options_fit_25_percent_time_budget(self):
        options = [
            {"name": "Museum"},
            {"name": "Park"},
            {"name": "Lookout"},
            {"name": "Historic Site"},
        ]
        fit = fit_attractions(
            options,
            duration_days=3,
            driving_share=0.75,
            dwell_hours_per_attraction=1.5,
        )

        assert fit.available_hours == 18
        assert fit.total_dwell_hours == 6
        assert len(fit.selected) == 4
        assert fit.deferred == []

    def test_build_segment_chain_deduplicates_and_ends_at_destination(self):
        specs = build_segment_chain(
            origin="Toronto",
            destination="Candidate West",
            stops=["Museum", "Toronto", "Museum", "Park"],
            travel_date="2026-12-01",
            start_at="08:00",
            dwell_hours=1.5,
        )

        assert [(spec.origin, spec.destination) for spec in specs] == [
            ("Toronto", "Museum"),
            ("Museum", "Park"),
            ("Park", "Candidate West"),
        ]
        assert specs[0].start_at == "08:00"
        assert specs[1].start_at == "09:30"
        assert specs[2].start_at == "11:00"
        assert specs[-1].dwell_after_hours == 0

    def test_next_segment_start_uses_arrival_and_dwell(self):
        date, start_at = next_segment_start(
            {"days": [{"date": "2026-12-01", "arrive_at": "23:30"}]},
            dwell_hours=1.5,
            fallback_date="2026-12-01",
        )

        assert date == "2026-12-02"
        assert start_at == "01:00"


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


# ===========================================================================
# Phase 2: Itinerary Building tests
# ===========================================================================


# ---------------------------------------------------------------------------
# Helper: mock skill for testing
# ---------------------------------------------------------------------------

class MockSkill:
    """Minimal skill mock that records execute() calls."""
    def __init__(self, name: str, result: dict | None = None):
        self.name = name
        self._result = result or {"success": True, "output": "ok", "data": None}
        self.calls: list[tuple] = []

    def execute(self, **kwargs) -> dict:
        self.calls.append((kwargs,))
        return self._result


class MockSkillRegistry:
    """Minimal skill registry for testing orchestrator skill delegation."""
    def __init__(self, skills: dict[str, MockSkill] | None = None):
        self._skills = skills or {}

    def get(self, name: str):
        return self._skills.get(name)


# ---------------------------------------------------------------------------
# TripExtractor — Phase 2 parse methods
# ---------------------------------------------------------------------------

class TestExtractorItinerary:
    def test_parse_itinerary_found(self):
        response = {
            "itinerary_found": True,
            "summary": "7-day Caribbean cruise on Royal Caribbean",
            "ports_of_call": ["Aruba", "Cozumel", "Grand Cayman"],
            "key_details": {
                "cruise_line": "Royal Caribbean",
                "booking_reference": "RC-12345",
            },
            "excursions": [
                {"name": "Snorkeling", "date": "2027-01-17", "port": "Aruba"},
            ],
            "raw_text": "Day 1: Depart Miami...\nDay 2: At sea...",
        }
        result = TripExtractor.parse_itinerary_response(response)
        assert result["itinerary_confirmed"] is True
        assert result["itinerary_source"] == "email"
        assert result["ports_of_call"] == ["Aruba", "Cozumel", "Grand Cayman"]
        assert result["cruise_line"] == "Royal Caribbean"
        assert result["booking_reference"] == "RC-12345"
        assert len(result["excursions"]) == 1
        assert "Day 1" in result["itinerary_raw"]

    def test_parse_itinerary_not_found(self):
        result = TripExtractor.parse_itinerary_response({"itinerary_found": False})
        assert result == {}

    def test_parse_preferences(self):
        response = {
            "likes": ["historic sites", "local food", "museums"],
            "dislikes": ["crowded beaches", "long bus tours"],
            "patterns": ["always visits local markets", "prefers walking tours"],
            "destination_suggestions": ["Arikok National Park", "Oranjestad walking tour"],
        }
        result = TripExtractor.parse_preferences_response(response)
        assert result["preferences_likes"] == ["historic sites", "local food", "museums"]
        assert result["preferences_dislikes"] == ["crowded beaches", "long bus tours"]
        assert len(result["preferences_patterns"]) == 2
        assert len(result["destination_suggestions"]) == 2

    def test_parse_excursion_suggestions(self):
        response = {
            "suggestions": [
                {
                    "name": "Arikok National Park Hike",
                    "port": "Aruba",
                    "type": "nature",
                    "why": "User enjoys hiking and nature",
                    "duration": "full-day",
                    "priority": "must-do",
                },
            ],
            "general_tips": ["Book excursions early"],
        }
        excursions = TripExtractor.parse_excursion_suggestions(response)
        assert len(excursions) == 1
        assert excursions[0]["name"] == "Arikok National Park Hike"
        assert excursions[0]["priority"] == "must-do"

    def test_parse_excursion_suggestions_empty(self):
        assert TripExtractor.parse_excursion_suggestions({}) == []
        assert TripExtractor.parse_excursion_suggestions({"suggestions": "not a list"}) == []

    def test_parse_ports_response(self):
        response = {
            "ports_of_call": ["Aruba", "Cozumel"],
            "dates_at_port": {"Aruba": "2027-01-18", "Cozumel": "2027-01-20"},
            "is_confirmed": True,
        }
        result = TripExtractor.parse_ports_response(response)
        assert result["ports_of_call"] == ["Aruba", "Cozumel"]
        assert result["dates_at_port"]["Aruba"] == "2027-01-18"
        assert result["itinerary_confirmed"] is True

    def test_parse_ports_response_empty(self):
        result = TripExtractor.parse_ports_response({})
        assert result == {}


# ---------------------------------------------------------------------------
# VacationPlannerOrchestrator — Phase 2 integration
# ---------------------------------------------------------------------------

class TestVacationPlannerPhase2:
    """Tests for the itinerary-building phase of the VacationPlanner."""

    @pytest.fixture
    def store(self, tmp_path: Path):
        return TripStore(tmp_path / "trips.db")

    @pytest.fixture
    def planner_with_trip(self, store: TripStore):
        """Planner with a trip already in initial_planning phase."""
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        trip = Trip(
            trip_id="t1",
            name="Caribbean Cruise",
            trip_type=TripType.CRUISE,
            travel_party=TravelParty.FAMILY,
            destination="Caribbean",
            start_date="2027-01-15",
            end_date="2027-01-29",
            transport_mode="fly",
            created_at="2026-09-13T12:00:00",
        )
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(trip_store=store)
        return planner

    def test_phase_is_itinerary_building(self, planner_with_trip):
        """Trip with destination + dates but no itinerary should be in itinerary_building."""
        planner_with_trip._trip = planner_with_trip._store.get_active_trip()
        phase = planner_with_trip._determine_phase()
        assert phase == VacationPhase.ITINERARY_BUILDING

    def test_provide_itinerary_extracts_ports(self, planner_with_trip):
        """User providing itinerary text should extract ports of call."""
        planner_with_trip._trip = planner_with_trip._store.get_active_trip()

        call_count = [0]
        def mock_llm(prompt, system=""):
            call_count[0] += 1
            # First call: intent detection → provide_itinerary
            # (skipped by keyword detection, but just in case)
            # Second call: extract ports
            if "ports" in prompt.lower():
                return json.dumps({
                    "ports_of_call": ["Aruba", "Cozumel", "Grand Cayman"],
                    "dates_at_port": {"Aruba": "2027-01-18"},
                    "is_confirmed": True,
                })
            # Third call: analyze preferences (no RAG → returns empty)
            if "preferences" in prompt.lower():
                return json.dumps({"likes": [], "dislikes": []})
            # Fourth call: suggest excursions
            if "excursion" in prompt.lower():
                return json.dumps({"suggestions": []})
            return '{"intent": "other"}'

        def mock_rag(query):
            return []

        mock_todo = MockSkill("todo_ops")
        registry = MockSkillRegistry({"todo_ops": mock_todo})

        response = planner_with_trip.handle_message(
            "Here's our itinerary: Day 1 Aruba, Day 2 Cozumel, Day 3 Grand Cayman",
            [],
            llm_call=mock_llm,
            rag_search=mock_rag,
            skill_registry=registry,
            now_iso="2026-09-13T12:00:00",
        )

        # Ports should appear in the response
        assert "Aruba" in response.message
        assert "Cozumel" in response.message
        # Trip should have ports updated
        assert planner_with_trip._trip.ports_of_call == ["Aruba", "Cozumel", "Grand Cayman"]
        assert planner_with_trip._trip.model_extra.get("itinerary_confirmed") is True

    def test_email_search_uses_email_ops(self, planner_with_trip):
        """User asking to check email should invoke email_ops skill."""
        planner_with_trip._trip = planner_with_trip._store.get_active_trip()

        email_result = {
            "success": True,
            "output": "Found 2 messages about Caribbean cruise booking",
            "data": [{"uid": 1, "subject": "Booking Confirmation"}, {"uid": 2, "subject": "Cruise Itinerary"}],
        }
        mock_email = MockSkill("email_ops", result=email_result)
        registry = MockSkillRegistry({"email_ops": mock_email})

        def mock_llm(prompt, system=""):
            # The email analysis prompt contains "travel itinerary" or "email"
            if "itinerary" in prompt.lower() and "email" in prompt.lower():
                return json.dumps({
                    "itinerary_found": True,
                    "summary": "7-day cruise, Jan 15-22",
                    "ports_of_call": ["Aruba", "Cozumel"],
                    "key_details": {"cruise_line": "Royal Caribbean"},
                    "excursions": [],
                    "raw_text": "Cruise itinerary: Miami → Aruba → Cozumel → Miami",
                })
            return '{"intent": "search_email"}'

        response = planner_with_trip.handle_message(
            "Can you check my email for the cruise booking?",
            [],
            llm_call=mock_llm,
            rag_search=lambda q: [],
            skill_registry=registry,
            now_iso="2026-09-13T12:00:00",
        )

        assert "Found itinerary" in response.message or "Aruba" in response.message
        assert len(mock_email.calls) == 1  # email_ops was called
        # Verify itinerary was extracted into trip
        assert planner_with_trip._trip.model_extra.get("itinerary_confirmed") is True
        assert planner_with_trip._trip.ports_of_call == ["Aruba", "Cozumel"]

    def test_email_search_no_skill(self, planner_with_trip):
        """Email search without email_ops skill should return helpful message."""
        planner_with_trip._trip = planner_with_trip._store.get_active_trip()

        def mock_llm(prompt, system=""):
            return '{"intent": "search_email"}'

        response = planner_with_trip.handle_message(
            "Check my email for the itinerary",
            [],
            llm_call=mock_llm,
            rag_search=lambda q: [],
            skill_registry=MockSkillRegistry(),
            now_iso="2026-09-13T12:00:00",
        )

        assert "don't have access to email" in response.message

    def test_confirm_itinerary_creates_todos(self, planner_with_trip):
        """Confirming itinerary should create excursion-related todos."""
        planner_with_trip._trip = planner_with_trip._store.get_active_trip()
        planner_with_trip._trip.ports_of_call = ["Aruba", "Cozumel"]
        planner_with_trip._store.save_trip(planner_with_trip._trip)

        mock_todo = MockSkill("todo_ops")
        registry = MockSkillRegistry({"todo_ops": mock_todo})

        def mock_llm(prompt, system=""):
            if "Analyze travel preferences" in prompt:
                return json.dumps({"likes": ["historic sites"]})
            if "Suggest excursions" in prompt:
                return json.dumps({"suggestions": []})
            return '{"intent": "confirm"}'

        response = planner_with_trip.handle_message(
            "Looks good! Confirmed.",
            [],
            llm_call=mock_llm,
            rag_search=lambda q: [],
            skill_registry=registry,
            now_iso="2026-09-13T12:00:00",
        )

        # Should have created todos for visa checks
        assert len(mock_todo.calls) > 0

    def test_intent_detection_keywords(self, planner_with_trip):
        """Keyword-based intent detection should work for common phrases."""
        planner_with_trip._trip = planner_with_trip._store.get_active_trip()

        # Email intent
        assert planner_with_trip._detect_itinerary_intent(
            "check my email for the booking", lambda p, **kw: "{}"
        ) == "search_email"

        # Confirm intent
        assert planner_with_trip._detect_itinerary_intent(
            "looks good, confirmed!", lambda p, **kw: "{}"
        ) == "confirm"

        # Provide itinerary intent
        assert planner_with_trip._detect_itinerary_intent(
            "here's the itinerary: Day 1 Aruba", lambda p, **kw: "{}"
        ) == "provide_itinerary"


# ---------------------------------------------------------------------------
# Prompt templates — Phase 2
# ---------------------------------------------------------------------------

class TestPhase2Prompts:
    def test_analyze_email_itinerary(self):
        from src.plugins.orchestrators.vacation.prompts import analyze_email_itinerary
        trip = Trip(trip_id="t1", name="Cruise", destination="Caribbean")
        prompt = analyze_email_itinerary(trip, "Found 2 emails about cruise")
        assert "Caribbean" in prompt
        assert "email" in prompt.lower()
        assert "itinerary" in prompt.lower()

    def test_analyze_preferences(self):
        from src.plugins.orchestrators.vacation.prompts import analyze_preferences
        trip = Trip(trip_id="t1", name="Trip", destination="Aruba")
        prompt = analyze_preferences(trip, "Visited Aruba in 2023", "Likes hiking")
        assert "Aruba" in prompt
        assert "Visited Aruba" in prompt
        assert "Likes hiking" in prompt

    def test_suggest_excursions(self):
        from src.plugins.orchestrators.vacation.prompts import suggest_excursions
        trip = Trip(trip_id="t1", name="Trip", trip_type=TripType.CRUISE)
        prompt = suggest_excursions(trip, ["Aruba", "Cozumel"], "Likes historic sites", "")
        assert "Aruba" in prompt
        assert "Cozumel" in prompt
        assert "historic sites" in prompt

    def test_extract_ports(self):
        from src.plugins.orchestrators.vacation.prompts import extract_ports_from_itinerary
        trip = Trip(trip_id="t1", name="Cruise")
        prompt = extract_ports_from_itinerary(trip, "Day 1: Aruba, Day 2: Cozumel")
        assert "Aruba" in prompt
        assert "Cozumel" in prompt

    def test_confirm_itinerary(self):
        from src.plugins.orchestrators.vacation.prompts import confirm_itinerary
        trip = Trip(trip_id="t1", name="Cruise", destination="Caribbean")
        prompt = confirm_itinerary(trip, "7-day cruise, Aruba and Cozumel")
        assert "Caribbean" in prompt
        assert "Aruba" in prompt


# ===========================================================================
# Phase 3: Scheduled Check-Ins & Document Checks
# ===========================================================================


# ---------------------------------------------------------------------------
# _days_until helper
# ---------------------------------------------------------------------------

class TestDaysUntil:
    def test_future_date(self):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator
        # 2027-01-15 is in the future relative to frozen clock (2026-09-13)
        result = VacationPlannerOrchestrator._days_until("2027-01-15")
        assert result is not None
        assert result > 100  # roughly 124 days

    def test_past_date(self):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator
        result = VacationPlannerOrchestrator._days_until("2026-01-01")
        assert result is not None
        assert result < 0

    def test_none_date(self):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator
        assert VacationPlannerOrchestrator._days_until(None) is None

    def test_invalid_date(self):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator
        assert VacationPlannerOrchestrator._days_until("not-a-date") is None


# ---------------------------------------------------------------------------
# Check-in scheduling
# ---------------------------------------------------------------------------

class TestCheckInScheduling:
    @pytest.fixture
    def store(self, tmp_path: Path):
        return TripStore(tmp_path / "trips.db")

    def test_schedule_checkins_creates_records(self, store: TripStore):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        trip = Trip(
            trip_id="t1",
            name="Caribbean Cruise",
            destination="Caribbean",
            start_date="2027-03-15",  # ~180 days from frozen clock
            created_at="2026-09-13T12:00:00",
        )
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = trip

        scheduled = planner.schedule_checkins("2026-09-13T12:00:00")

        assert len(scheduled) > 0
        # Purpose labels are derived from the configured offsets.
        assert "checkin_60d_before" in scheduled
        assert "checkin_30d_before" in scheduled
        assert "checkin_14d_before" in scheduled
        assert "checkin_7d_before" in scheduled

        # Verify check-ins were persisted
        checkins = store.get_checkins_for_trip("t1")
        assert len(checkins) == len(scheduled)

    def test_schedule_checkins_respects_configured_offsets(
        self, store: TripStore
    ):
        """A custom offset list drives WHEN check-ins happen."""
        from src.plugins.orchestrators.config import VacationConfig
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        trip = Trip(
            trip_id="t1",
            name="Caribbean Cruise",
            destination="Caribbean",
            start_date="2027-03-15",
            created_at="2026-09-13T12:00:00",
        )
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(
            trip_store=store,
            config=VacationConfig(checkin_offsets_days=(21, 3)),
        )
        planner._trip = trip

        scheduled = planner.schedule_checkins("2026-09-13T12:00:00")

        assert scheduled == ["checkin_21d_before", "checkin_3d_before"]

    def test_schedule_checkins_empty_offsets_disables(
        self, store: TripStore
    ):
        from src.plugins.orchestrators.config import VacationConfig
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        trip = Trip(
            trip_id="t1",
            name="Trip",
            destination="X",
            start_date="2027-03-15",
            created_at="2026-09-13T12:00:00",
        )
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(
            trip_store=store,
            config=VacationConfig(checkin_offsets_days=()),
        )
        planner._trip = trip

        assert planner.schedule_checkins("2026-09-13T12:00:00") == []

    def test_schedule_checkins_no_duplicate(self, store: TripStore):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        trip = Trip(
            trip_id="t1",
            name="Trip",
            start_date="2027-03-15",
            created_at="2026-09-13T12:00:00",
        )
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = trip

        # Schedule twice
        planner.schedule_checkins("2026-09-13T12:00:00")
        second = planner.schedule_checkins("2026-09-13T12:00:00")

        # Second call should schedule nothing (all already exist)
        assert len(second) == 0

    def test_schedule_checkins_no_dates(self, store: TripStore):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        trip = Trip(trip_id="t1", name="Trip", created_at="2026-09-13T12:00:00")
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = trip

        scheduled = planner.schedule_checkins("2026-09-13T12:00:00")
        assert scheduled == []


# ---------------------------------------------------------------------------
# Enhanced check_in
# ---------------------------------------------------------------------------

class TestEnhancedCheckIn:
    @pytest.fixture
    def store(self, tmp_path: Path):
        return TripStore(tmp_path / "trips.db")

    @pytest.fixture
    def planner_with_trip(self, store: TripStore):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        trip = Trip(
            trip_id="t1",
            name="Caribbean Cruise",
            trip_type=TripType.CRUISE,
            destination="Caribbean",
            start_date="2027-01-15",
            end_date="2027-01-29",
            created_at="2026-09-13T12:00:00",
        )
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = trip
        return planner

    def test_check_in_returns_report(self, planner_with_trip):
        """Check-in should return a progress report."""
        def mock_llm(prompt, system=""):
            if "check-in" in prompt.lower() or "Check-in" in prompt:
                return "Your cruise is 4 months away. Passport check is pending."
            if "document" in prompt.lower():
                return '{"passport": {"required": true, "status": "unknown", "action": "Check expiry"}}'
            if "todos" in prompt.lower():
                return '[]'
            return "No issues found."

        response = planner_with_trip.check_in(
            llm_call=mock_llm,
            rag_search=lambda q: [],
            skill_registry=MockSkillRegistry(),
            now_iso="2026-09-13T12:00:00",
        )

        assert response is not None
        assert response.message  # Has a report
        assert response.needs_input is False

    def test_check_in_no_trip(self, store: TripStore):
        """Check-in with no active trip should return None."""
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        planner = VacationPlannerOrchestrator(trip_store=store)
        response = planner.check_in(
            llm_call=lambda p, **kw: "",
            rag_search=lambda q: [],
            skill_registry=MockSkillRegistry(),
            now_iso="2026-09-13T12:00:00",
        )
        assert response is None

    def test_check_in_near_trip_checks_documents(self, planner_with_trip):
        """Check-in within 60 days should check documents."""
        # Set trip to be 30 days away (within 60-day threshold)
        planner_with_trip._trip.start_date = "2026-10-13"
        planner_with_trip._store.save_trip(planner_with_trip._trip)

        doc_checked = [False]
        def mock_llm(prompt, system=""):
            if "document" in prompt.lower() or "passport" in prompt.lower():
                doc_checked[0] = True
                return '{"passport": {"required": true, "status": "needs_action", "action": "Renew passport"}, "summary": "Passport needs renewal"}'
            if "todos" in prompt.lower():
                return '[{"title": "Renew passport", "priority": "high"}]'
            return "Your trip is 30 days away. Final preparations needed."

        response = planner_with_trip.check_in(
            llm_call=mock_llm,
            rag_search=lambda q: [],
            skill_registry=MockSkillRegistry(),
            now_iso="2026-09-13T12:00:00",
        )

        assert response is not None
        # Document analysis should have been triggered
        assert doc_checked[0] or "document" in response.message.lower()

    def test_check_in_far_from_trip_skips_documents(self, planner_with_trip):
        """Check-in more than 60 days out should skip document checks."""
        # Trip is ~124 days away (frozen clock is 2026-09-13, trip is 2027-01-15)
        doc_checked = [False]
        def mock_llm(prompt, system=""):
            if "document" in prompt.lower() and "analysis" in prompt.lower():
                doc_checked[0] = True
            return "Your trip is 4 months away. Plenty of time."

        response = planner_with_trip.check_in(
            llm_call=mock_llm,
            rag_search=lambda q: [],
            skill_registry=MockSkillRegistry(),
            now_iso="2026-09-13T12:00:00",
        )

        assert response is not None
        # Document analysis should NOT have been triggered (too far out)
        assert not doc_checked[0]

    def test_check_in_marks_complete(self, planner_with_trip):
        """Check-in should mark pending check-ins as complete."""
        # Create a pending check-in
        ci = TripCheckIn(
            checkin_id="ci_test",
            trip_id="t1",
            scheduled_at="2026-09-13T12:00:00",
            purpose="one_month_review",
        )
        planner_with_trip._store.save_checkin(ci)

        def mock_llm(prompt, system=""):
            return "Check-in report."

        planner_with_trip.check_in(
            llm_call=mock_llm,
            rag_search=lambda q: [],
            skill_registry=MockSkillRegistry(),
            now_iso="2026-09-13T12:00:00",
        )

        # Check-in should be marked complete
        checkins = planner_with_trip._store.get_checkins_for_trip("t1")
        completed = [c for c in checkins if c.completed]
        assert len(completed) >= 1


# ---------------------------------------------------------------------------
# Phase 3 Prompts
# ---------------------------------------------------------------------------

class TestPhase3Prompts:
    def test_check_in_analysis(self):
        from src.plugins.orchestrators.vacation.prompts import check_in_analysis
        trip = Trip(trip_id="t1", name="Cruise", destination="Caribbean", start_date="2027-01-15")
        prompt = check_in_analysis(trip, ["Check passport"], "No notes", 124, "one_month_review")
        assert "Caribbean" in prompt
        assert "124" in prompt
        assert "one_month_review" in prompt
        assert "Check passport" in prompt

    def test_document_check_analysis(self):
        from src.plugins.orchestrators.vacation.prompts import document_check_analysis
        trip = Trip(trip_id="t1", name="Cruise", destination="Caribbean")
        prompt = document_check_analysis(trip, "Passport expires 2027-06")
        assert "Caribbean" in prompt
        assert "Passport expires" in prompt

    def test_generate_document_todos(self):
        from src.plugins.orchestrators.vacation.prompts import generate_document_todos
        trip = Trip(trip_id="t1", name="Cruise", destination="Caribbean")
        prompt = generate_document_todos(trip, "Passport needs renewal")
        assert "Caribbean" in prompt
        assert "Passport needs renewal" in prompt

    def test_check_in_reminder_message(self):
        from src.plugins.orchestrators.vacation.prompts import check_in_reminder_message
        trip = Trip(trip_id="t1", name="Cruise", destination="Caribbean", start_date="2027-01-15")
        prompt = check_in_reminder_message(trip, 30, ["Book excursion at Aruba"])
        assert "30" in prompt
        assert "Aruba" in prompt


# ===========================================================================
# Phase 4: Preparation & Sub-Workflows
# ===========================================================================


# ---------------------------------------------------------------------------
# RoadTripPlanner composite skill
# ---------------------------------------------------------------------------

class TestRoadTripPlanner:
    @pytest.fixture(autouse=True)
    def _offline(self, monkeypatch):
        """Force every routing/geocoding service in this class to fail.

        The skill can now reach OSRM and Nominatim, so without this a test that
        merely *constructs* it would quietly make a live network call.  Several
        tests here do exactly that, and the results were invisible: they passed
        or failed on whatever the live provider happened to return that day.

        Failing the services outright is the honest default -- it exercises the
        documented degradation path and keeps the suite deterministic.  Tests
        that want real numbers inject a stub explicitly.
        """
        from src.plugins.skills import road_trip_planner as rtp

        def _no_routing(*_args, **_kwargs):
            raise RuntimeError("network disabled in tests")

        monkeypatch.setattr(rtp, "_routing", lambda self: _no_routing, raising=False)
        monkeypatch.setattr(
            rtp, "_geocoding", lambda self: _no_routing, raising=False
        )

    def test_plan_trip_basic(self):
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
        skill = RoadTripPlannerSkill()
        result = skill.execute(
            action="plan",
            origin="New York",
            destination="Miami",
            travel_date="2027-01-10",
        )
        assert result["success"] is True
        assert "New York" in result["output"]
        assert "Miami" in result["output"]
        assert result["data"] is not None

    def test_plan_trip_missing_args(self):
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
        skill = RoadTripPlannerSkill()
        result = skill.execute(action="plan")
        assert result["success"] is False
        assert "required" in result["output"].lower() or "origin" in result["output"].lower()

    def test_plan_trip_with_llm(self):
        """The LLM's *judgement* is kept; its *arithmetic* is discarded.

        The mock below confidently reports 1,200 miles and 18 hours.  The
        skill now measures the route instead, so those numbers must lose --
        which is the entire point of the wiring.  The assertion is therefore
        that the computed figures won, not that they match the mock.

        Services are injected so this test cannot reach the network.
        """
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
        from tests.test_planner_config import _StubGeo, _StubRouting

        def mock_llm(prompt, system=""):
            return json.dumps({
                "total_distance_miles": 1200,
                "total_driving_hours": 18,
                "days": [
                    {
                        "day": 1, "date": "2027-01-10",
                        "start": "New York", "end": "Charlotte",
                        "driving_hours": 9,
                        "stops": [
                            {"type": "rest", "name": "Rest stop", "location": "NJ", "duration": "15 min", "notes": ""},
                            {"type": "food", "name": "Lunch spot", "location": "Virginia", "duration": "45 min", "notes": ""},
                        ],
                    },
                    {
                        "day": 2, "date": "2027-01-11",
                        "start": "Charlotte", "end": "Miami",
                        "driving_hours": 9,
                        "stops": [
                            {"type": "gas", "name": "Gas station", "location": "SC", "duration": "10 min", "notes": ""},
                            {"type": "hotel", "name": "Miami Hotel", "location": "Miami", "duration": "overnight", "notes": ""},
                        ],
                    },
                ],
                "hotel_suggestions": [
                    {"name": "Miami Hotel", "location": "Miami", "type": "mid-range", "night": 2}
                ],
            })

        skill = RoadTripPlannerSkill(
            llm_call=mock_llm,
            routing_service=_StubRouting(),
            geocoding_service=_StubGeo(),
        )
        result = skill.execute(
            action="plan",
            origin="New York",
            destination="Miami",
            travel_date="2027-01-10",
        )
        assert result["success"] is True
        data = result["data"]

        # Measured, not invented: the mock's 1200/18 must NOT survive.
        assert data["source"] == "routing_service"
        assert data["total_distance_miles"] != 1200
        assert data["total_driving_hours"] != 18
        assert data["total_distance_miles"] > 0
        assert data["total_driving_hours"] > 0

        # The LLM contributes nothing — neither stops nor places. A stop
        # grafted onto a clock that never counted it is how a 1h drive came
        # back claiming a 3-hour museum stop, and an unverified place name is
        # how that drive came to recommend Yosemite Valley (see
        # tests/test_trip_contamination.py). Only the exit corpus may suggest.
        stop_names = [s.get("name") for s in data["days"][0]["stops"]]
        assert not any("Lunch" in (n or "") for n in stop_names), stop_names
        for stop in data["days"][0]["stops"]:
            assert stop.get("source") in ("derived", "user"), stop
        advice = [
            a.get("name")
            for day in data["days"]
            for a in (day.get("suggested_places") or [])
        ]
        assert not any("Lunch" in (n or "") for n in advice), advice

    def test_add_stop(self):
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
        skill = RoadTripPlannerSkill()
        # First create a plan
        skill.execute(action="plan", origin="A", destination="B")
        # Then add a stop
        result = skill.execute(
            action="add_stop",
            stop_type="attraction",
            name="Fun Park",
            location="Somewhere",
            day=1,
        )
        assert result["success"] is True
        assert "Fun Park" in result["output"]

    def test_add_stop_no_plan(self):
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
        skill = RoadTripPlannerSkill()
        result = skill.execute(action="add_stop", name="Test")
        assert result["success"] is False

    def test_get_plan(self):
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
        skill = RoadTripPlannerSkill()
        # No plan yet
        result = skill.execute(action="get_plan")
        assert result["success"] is False
        # Create plan
        skill.execute(action="plan", origin="A", destination="B")
        result = skill.execute(action="get_plan")
        assert result["success"] is True

    def test_create_todos(self):
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
        skill = RoadTripPlannerSkill()
        skill.execute(
            action="plan",
            origin="A", destination="B",
        )
        result = skill.execute(action="create_todos")
        assert result["success"] is True
        assert isinstance(result["data"], list)

    def test_unknown_action(self):
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
        skill = RoadTripPlannerSkill()
        result = skill.execute(action="nonexistent")
        assert result["success"] is False

    def test_tool_schema(self):
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
        skill = RoadTripPlannerSkill()
        schema = skill.get_tool_schema()
        assert schema.name == "road_trip_planner"
        assert "plan" in str(schema.parameters)
        assert "add_stop" in str(schema.parameters)
        assert "get_table" in str(schema.parameters)


class TestRoadTripPlannerPlanWiring:
    """The planner is wired to :mod:`src.llm.plan_render` and :mod:`src.llm.trip_plan`.

    The point of these is *agreement*: the dict summary, the rendered table and
    the persisted plan must all describe the same trip. Before the wiring each
    computed its own day boundaries and its own mileage, and the ``distance_at``
    off-by-one meant the summary was quietly an hour short of the table.

    ⚠️ No network: routing and geocoding are injected stubs.
    """

    @staticmethod
    def _long_route(hours: float = 10.0):
        """A measured 600-mile route with configurable wheel time."""
        from src.llm.routing import Route, RoutePoint, RouteStep
        points = tuple(
            RoutePoint(lat=39.0 + i * 0.4, lon=-76.0 + i * 0.6) for i in range(41)
        )
        steps = tuple(
            RouteStep(
                distance_m=24140.0, duration_s=hours * 3600.0 / 40, ref="I 95", name=f"seg{i}",
                lat=39.0 + i * 0.1, lon=-76.0 + i * 0.15,
            )
            for i in range(40)
        )
        return Route(
            points=points, steps=steps,
            total_distance_m=24140.0 * 40, total_duration_s=hours * 3600.0,
            fetched_at="x", provider="osrm",
        ).with_offsets(points, steps)

    def _skill(self, route=None):
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
        from tests.test_planner_config import _StubGeo

        the_route = route if route is not None else self._long_route()

        class _Routing:
            def route(self, *args, **kwargs):
                return the_route

            def suggest_breaks(self, rt, *, start_s=0.0, end_s=None):
                finish = rt.total_duration_s if end_s is None else end_s
                midpoint = (start_s + finish) / 2.0
                if midpoint >= finish or midpoint <= start_s:
                    return []
                point = rt.point_at(midpoint - start_s, from_s=start_s)
                # ⚠️ These keys must match ``RouteService.suggest_breaks``
                # (``at_s`` / ``where`` / ``nearby_exits`` / ``point``).  An
                # earlier version of this stub published ``offset_s``/``lat``/
                # ``lon``/``exits`` — a shape that exists nowhere but in a test
                # — so the planner read 0.0 for every break offset and this
                # stub agreed with the bug instead of catching it.
                return [{"at_s": midpoint,
                         "after_driving_s": midpoint - start_s,
                         "point": point.to_dict(),
                         "where": point.snapped_name or point.name,
                         "nearby_exits": []}]

        return RoadTripPlannerSkill(
            routing_service=_Routing(), geocoding_service=_StubGeo(),
        )

    def _plan(self, **kwargs):
        params = dict(
            origin="Baltimore", destination="Savannah",
            travel_date="2027-01-10", max_drive_hours_per_day=6.0,
        )
        params.update(kwargs)
        return self._skill().execute(action="plan", **params)

    # -- conservation ----------------------------------------------------

    def test_per_day_hours_sum_to_the_total(self):
        data = self._plan()["data"]
        total = sum(d["driving_hours"] for d in data["days"])
        assert total == pytest.approx(data["total_driving_hours"], abs=0.06)

    def test_measured_route_rejects_infeasible_day_limit_before_llm(self):
        skill = self._skill(route=self._long_route(hours=55.95))
        result = skill.execute(
            action="plan",
            origin="Whitby",
            destination="Kissimmee",
            travel_date="2026-11-05",
            max_drive_hours_per_day=11,
            max_driving_days=3,
        )

        assert result["success"] is False
        assert "at least 6 driving days" in result["output"]
        assert "cannot fit within 3" in result["output"]
        assert result["data"] is None
        assert skill._current_trip_plan is None

    def test_per_day_miles_sum_to_the_total(self):
        # The regression this wiring exists to prevent: a summary that reads
        # plausibly while being an hour short of the table beside it.
        data = self._plan()["data"]
        total = sum(d["distance_miles"] for d in data["days"])
        assert total == pytest.approx(data["total_distance_miles"], abs=0.5)

    def test_days_are_split_at_the_configured_cap(self):
        data = self._plan(max_drive_hours_per_day=6.0)["data"]
        assert len(data["days"]) == 2
        assert data["days"][0]["driving_hours"] == pytest.approx(6.0)

    def test_the_last_day_takes_the_remainder(self):
        data = self._plan(max_drive_hours_per_day=6.0)["data"]
        assert data["days"][-1]["driving_hours"] == pytest.approx(4.0)

    def test_dates_are_consecutive(self):
        data = self._plan()["data"]
        assert [d["date"] for d in data["days"]] == ["2027-01-10", "2027-01-11"]

    def test_the_last_day_names_the_destination(self):
        data = self._plan()["data"]
        assert "Savannah" in data["days"][-1]["end"]

    def test_only_the_first_day_names_the_origin(self):
        data = self._plan()["data"]
        assert "Baltimore" in data["days"][0]["start"]
        assert data["days"][-1]["start"] == "(onward)"

    # -- the table agrees with the summary -------------------------------

    def test_get_table_renders_a_markdown_table(self):
        skill = self._skill()
        skill.execute(action="plan", origin="Baltimore", destination="Savannah",
                      travel_date="2027-01-10", max_drive_hours_per_day=6.0)
        table = skill.execute(action="get_table")
        assert table["success"] is True
        assert table["output"].startswith("| Date")
        assert "2027-01-10" in table["output"]

    def test_get_table_agrees_with_the_summary_mileage(self):
        skill = self._skill()
        result = skill.execute(
            action="plan", origin="Baltimore", destination="Savannah",
            travel_date="2027-01-10", max_drive_hours_per_day=6.0,
        )
        table = skill.execute(action="get_table")["output"]
        # The table's own per-day miles must add to the summary's total.
        cells = [
            cell.strip() for line in table.splitlines()[2:]
            for cell in line.split("|")[1:-1]
        ]
        miles = []
        for cell in cells:
            if "mi)" in cell:
                miles.append(float(cell.split("(")[1].split("mi")[0]))
        assert sum(miles) == pytest.approx(
            result["data"]["total_distance_miles"], abs=1.0
        )

    def test_get_table_without_a_plan_fails_cleanly(self):
        result = self._skill().execute(action="get_table")
        assert result["success"] is False
        assert "plan" in result["output"].lower()

    def test_get_table_carries_a_summary(self):
        skill = self._skill()
        skill.execute(action="plan", origin="Baltimore", destination="Savannah",
                      travel_date="2027-01-10")
        assert skill.execute(action="get_table")["data"]["summary"]

    # -- the plan document ------------------------------------------------

    def test_a_trip_plan_is_built_alongside_the_summary(self):
        skill = self._skill()
        skill.execute(action="plan", origin="Baltimore", destination="Savannah",
                      travel_date="2027-01-10", max_drive_hours_per_day=6.0)
        plan = skill._current_trip_plan
        assert plan is not None
        assert plan.route is not None
        assert len(plan.days) == 2

    def test_the_trip_plan_carries_the_named_endpoints(self):
        skill = self._skill()
        skill.execute(action="plan", origin="Baltimore", destination="Savannah",
                      travel_date="2027-01-10")
        plan = skill._current_trip_plan
        assert plan.route_origin
        assert plan.route_destination
        assert plan.name

    def test_the_trip_plan_has_a_clock(self):
        skill = self._skill()
        skill.execute(action="plan", origin="Baltimore", destination="Savannah",
                      travel_date="2027-01-10", max_drive_hours_per_day=6.0)
        plan = skill._current_trip_plan
        assert all(d.depart_at for d in plan.days)
        assert all(d.arrive_at for d in plan.days)

    def test_the_trip_plan_starts_with_the_whole_route_ahead(self):
        # The 585-of-600 bug: at offset 0 the plan claimed 585 miles remained.
        skill = self._skill()
        result = skill.execute(
            action="plan", origin="Baltimore", destination="Savannah",
            travel_date="2027-01-10",
        )
        plan = skill._current_trip_plan
        assert plan.remaining_miles() == pytest.approx(
            result["data"]["total_distance_miles"] * 1609.344, abs=200.0,
        )

    # -- degradation -----------------------------------------------------

    def test_an_llm_only_plan_still_renders_a_table(self):
        """No routing service: the table degrades to lines, not an error."""
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill

        class _NoRouting:
            def route(self, *a, **k):
                raise RuntimeError("routing unavailable")

        skill = RoadTripPlannerSkill(routing_service=_NoRouting())
        skill.execute(action="plan", origin="A", destination="B")
        table = skill.execute(action="get_table")
        assert table["success"] is True
        assert table["output"]

    def test_an_llm_plan_builds_no_trip_plan(self):
        # Only a measured route has offsets worth persisting; an invented one
        # must not become a plan document that looks measured.
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill

        class _NoRouting:
            def route(self, *a, **k):
                raise RuntimeError("routing unavailable")

        skill = RoadTripPlannerSkill(routing_service=_NoRouting())
        skill.execute(action="plan", origin="A", destination="B")
        assert skill._current_trip_plan is None

    def test_a_routing_outage_still_plans(self):
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill

        class _Broken:
            def route(self, *a, **k):
                raise RuntimeError("outage")

        skill = RoadTripPlannerSkill(routing_service=_Broken())
        result = skill.execute(action="plan", origin="A", destination="B")
        assert result["success"] is True


class TestEndpointResolution:
    """The retry ladder around Nominatim's wrong rank-1 answers.

    ⚠️ No network: the geocoder is a stub replaying **measured** Nominatim
    responses. The real ones are in the docstrings below; a stub is used so the
    behaviour is pinned without asking anyone's server for anything on every
    test run.
    """

    # Measured from Nominatim 2026-10-03. "Richmond VA" ranks an Australian
    # suburb first and returns only TWO candidates, neither in Virginia --
    # so scanning more candidates cannot fix it, only retrying without the
    # region token can.
    RICHMOND_VA_BAD = [
        ("Richmond Vale, Cessnock, New South Wales, Australia", "New South Wales", 0.16),
        ("Richmond Vale, Saint Thomas, Surrey County, Jamaica", None, 0.13),
    ]
    RICHMOND_BARE = [
        ("Richmond, Virginia, United States", "Virginia", 0.675),
        ("Richmond, Metro Vancouver, British Columbia, Canada", "British Columbia", 0.549),
    ]
    SAVANNAH_GA_BAD = [
        ("Savannah Gate, Oakville, Ontario, Canada", "Ontario", 0.053),
    ]
    SAVANNAH_BARE = [
        ("Savannah, Chatham County, Georgia, United States", "Georgia", 0.63),
    ]

    @staticmethod
    def _geo(table):
        """A geocoding stub serving *table*: {query: [(name, state, imp)]}."""
        from src.llm.geocoding import GeoError, Place

        def make(name, state, imp):
            address = {"state": state} if state else {}
            return Place(display_name=name, lat=37.5, lon=-77.4,
                         kind="city", importance=imp, address=address)

        class _Geo:
            def search(self, query, limit=1, **kw):
                return [make(*row) for row in table.get(query, [])][:limit]

            def resolve(self, query, **kw):
                found = self.search(query, limit=1)
                if not found:
                    raise GeoError(f"no match for {query!r}")
                return found[0]

        return _Geo()

    @staticmethod
    def _skill(geo):
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill
        from tests.test_planner_config import _StubRouting
        return RoadTripPlannerSkill(
            routing_service=_StubRouting(), geocoding_service=geo,
        )

    def test_a_wrong_rank_one_is_retried_without_the_region(self):
        # The bug: "Richmond VA" planned 0 miles because rank 1 was Australia.
        geo = self._geo({
            "Richmond VA": self.RICHMOND_VA_BAD,
            "Richmond": self.RICHMOND_BARE,
            "Baltimore MD": [("Baltimore, Maryland, United States", "Maryland", 0.71)],
        })
        skill = self._skill(geo)
        place = skill._resolve_endpoint("Richmond VA")
        assert "Virginia" in place.display_name

    def test_the_retry_still_refuses_the_wrong_state(self):
        # Widening must not reintroduce the Savannah bug: if the ONLY
        # candidate for the stripped query is in the wrong region, refuse.
        geo = self._geo({
            "Savannah GA": self.SAVANNAH_GA_BAD,
            "Savannah": [("Savannah, Ontario, Canada", "Ontario", 0.4)],
        })
        from src.llm.geocoding import GeoError
        with pytest.raises(GeoError):
            self._skill(geo)._resolve_endpoint("Savannah GA")

    def test_the_original_savannah_case_still_resolves_correctly(self):
        geo = self._geo({
            "Savannah GA": self.SAVANNAH_GA_BAD,
            "Savannah": self.SAVANNAH_BARE,
        })
        place = self._skill(geo)._resolve_endpoint("Savannah GA")
        assert "Georgia" in place.display_name

    def test_the_error_names_what_was_rejected(self):
        # A silent failure here is what produced the "0 miles" report: the user
        # could not tell a bad city from an unreachable service.
        geo = self._geo({"Richmond VA": self.RICHMOND_VA_BAD, "Richmond": []})
        from src.llm.geocoding import GeoError
        with pytest.raises(GeoError) as exc:
            self._skill(geo)._resolve_endpoint("Richmond VA")
        assert "Richmond Vale" in str(exc.value)

    def test_a_correct_rank_one_needs_no_retry(self):
        from src.llm.geocoding import Place

        calls = []

        class _Geo:
            def search(self, query, limit=1, **kw):
                calls.append(query)
                if query == "Raleigh NC":
                    return [Place(display_name="Raleigh, Wake County, North "
                                              "Carolina, United States",
                                  lat=35.7, lon=-78.6, kind="city",
                                  importance=0.647,
                                  address={"state": "North Carolina"})]
                return []

            def resolve(self, query, **kw):
                found = self.search(query, limit=1)
                if not found:
                    from src.llm.geocoding import GeoError
                    raise GeoError(query)
                return found[0]

        place = self._skill(_Geo())._resolve_endpoint("Raleigh NC")
        assert "North Carolina" in place.display_name
        assert calls == ["Raleigh NC"], "should not have retried"

    def test_ontario_address_matches_its_abbreviation(self):
        from src.llm.geocoding import Place

        query = "405 Dundas St W, Whitby, ON, Canada"
        candidate = Place(
            display_name="Dundas Street, Whitby, Ontario, Canada",
            lat=43.878293070619364,
            lon=-78.94603844495474,
            kind="address",
            importance=0.03,
            address={"state": "Ontario"},
        )

        class _Geo:
            def search(self, search_query, limit=1, **kwargs):
                return [candidate] if search_query == query else []

        place = self._skill(_Geo())._resolve_endpoint(query)
        assert place is candidate

    def test_coordinate_endpoint_does_not_call_geocoder(self):
        from src.plugins.skills.road_trip_planner import RoadTripPlannerSkill

        class _Geo:
            def search(self, *args, **kwargs):
                raise AssertionError("coordinates should bypass geocoding")

        skill = RoadTripPlannerSkill(geocoding_service=_Geo())
        place = skill._resolve_endpoint(
            "Whitby Public Library coordinates: "
            "43.878293070619364, -78.94603844495474"
        )

        assert place.display_name == "Whitby Public Library"
        assert place.lat == pytest.approx(43.878293070619364)
        assert place.lon == pytest.approx(-78.94603844495474)

    def test_street_suffix_is_not_a_region_hint(self):
        from src.plugins.skills.road_trip_planner import _wanted_regions

        assert _wanted_regions("405 Dundas St W, Whitby, ON") == {"on"}
        assert _wanted_regions("Whitby, Ontario") == {"on", "ontario"}

    def test_the_query_is_never_mangled_for_a_street_address(self):
        from src.plugins.skills.road_trip_planner import _strip_region
        # A house number is not a region and must survive intact.
        assert _strip_region("123 Main St") == "123 Main St"
        assert _strip_region("Savannah GA") == "Savannah"
        assert _strip_region("Richmond Virginia") == "Richmond"
        # A bare place name is untouched.
        assert _strip_region("Washington") == "Washington"


# ---------------------------------------------------------------------------
# VP Packing List & Road Trip & Checklist
# ---------------------------------------------------------------------------

class TestVacationPlannerPhase4:
    @pytest.fixture
    def store(self, tmp_path: Path):
        return TripStore(tmp_path / "trips.db")

    @pytest.fixture
    def prep_planner(self, store: TripStore):
        """Planner with a trip in preparation phase."""
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        trip = Trip(
            trip_id="t1",
            name="Caribbean Cruise",
            trip_type=TripType.CRUISE,
            travel_party=TravelParty.FAMILY,
            destination="Caribbean",
            start_date="2027-01-15",
            end_date="2027-01-29",
            transport_mode="drive",
            phase=VacationPhase.PREPARATION.value,
            created_at="2026-09-13T12:00:00",
        )
        trip.model_extra["itinerary_confirmed"] = True
        trip.model_extra["bookings_complete"] = True
        trip.ports_of_call = ["Aruba", "Cozumel"]
        trip.excursions = [{"name": "Snorkeling", "type": "nature", "port": "Aruba"}]
        store.save_trip(trip)
        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = trip
        return planner

    def test_packing_list_intent(self, prep_planner):
        """'Generate a packing list' should trigger packing list flow."""
        def mock_llm(prompt, system=""):
            if "packing" in prompt.lower():
                return json.dumps({
                    "categories": [
                        {
                            "name": "Documents",
                            "items": [
                                {"item": "Passport", "quantity": 1, "packed": False, "notes": "valid 6+ months"},
                                {"item": "Cruise tickets", "quantity": 1, "packed": False, "notes": ""},
                            ],
                        },
                        {
                            "name": "Clothing",
                            "items": [
                                {"item": "Swimsuit", "quantity": 2, "packed": False, "notes": ""},
                                {"item": "Formal outfit", "quantity": 1, "packed": False, "notes": "for formal night"},
                            ],
                        },
                    ],
                    "general_tips": ["Pack medications in carry-on", "Bring a lanyard for cruise card"],
                    "estimated_weight": "moderate",
                })
            return "What would you like to do?"

        response = prep_planner.handle_message(
            "Generate a packing list",
            [],
            llm_call=mock_llm,
            rag_search=lambda q: [],
            skill_registry=MockSkillRegistry(),
            now_iso="2026-09-13T12:00:00",
        )

        assert "Packing List" in response.message
        assert "Passport" in response.message
        assert "Swimsuit" in response.message
        assert any("packing list" in a.lower() for a in response.actions_taken)

    def test_road_trip_intent(self, prep_planner):
        """'Plan the drive' should trigger road trip flow."""
        prep_planner._trip.model_extra["origin"] = "Baltimore, Maryland"
        road_trip_skill = MockSkill("road_trip_planner", result={
            "success": True,
            "output": "Road trip planned: Home → Caribbean (500 miles, 8h)",
            "data": {
                "total_distance_miles": 500,
                "total_driving_hours": 8,
                "days": [{"day": 1, "start": "Home", "end": "Caribbean", "driving_hours": 8, "stops": []}],
            },
        })
        registry = MockSkillRegistry({"road_trip_planner": road_trip_skill})

        response = prep_planner.handle_message(
            "Plan the drive to the cruise port",
            [],
            llm_call=lambda p, **kw: "{}",
            rag_search=lambda q: [],
            skill_registry=registry,
            now_iso="2026-09-13T12:00:00",
        )

        assert "Road trip" in response.message or "drive" in response.message.lower()

    def test_direct_road_trip_request_resumes_after_date_clarification(
        self, store, monkeypatch,
    ):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        planner = VacationPlannerOrchestrator(trip_store=store)
        monkeypatch.setattr(
            planner,
            "_resolve_route_request",
            lambda *args, **kwargs: pytest.fail(
                "explicit direct-road-trip coordinates must bypass route resolution"
            ),
        )
        road_trip_skill = MockSkill("road_trip_planner", result={
            "success": False,
            "output": "The measured route needs at least 6 driving days, so it cannot fit within 3.",
            "data": None,
        })
        registry = MockSkillRegistry({"road_trip_planner": road_trip_skill})
        llm_systems = []

        def mock_llm(prompt, system=""):
            llm_systems.append(system)
            if system.startswith("Extract structured trip data"):
                if "November 5, 2026" in prompt:
                    return json.dumps({
                        "start_date": "2026-11-05",
                        "additional_info": {"start_time": "8:00 AM"},
                    })
                return json.dumps({
                    "name": "Whitby to Kissimmee Road Trip",
                    "trip_type": "road_trip",
                    "destination": "Kissimmee, Florida",
                    "transport_mode": "drive",
                    "additional_info": {
                        "start_location": "Whitby, Ontario",
                        "daily_driving_limit": "11 hours",
                        "total_driving_limit": "3 days",
                    },
                })
            return "When would you like to leave?"

        first = planner.handle_message(
            "Plan a road trip from Whitby Public Library coordinates: "
            "43.878293070619364, -78.94603844495474 to Kissimmee, Florida "
            "via Detroit, Michigan. "
            "Complete it in no more than 3 driving days, with at most 11 "
            "driving hours per day, and show the day-by-day schedule.",
            [],
            llm_call=mock_llm,
            rag_search=lambda query: [],
            skill_registry=registry,
            now_iso="2026-10-18T12:00:00",
        )
        assert first.needs_input is True
        assert "when" in first.message.lower()

        second = planner.handle_message(
            "I can leave at 08:00 on November 5, 2026.",
            [],
            llm_call=mock_llm,
            rag_search=lambda query: [],
            skill_registry=registry,
            now_iso="2026-10-18T12:00:00",
        )

        assert "at least 6 driving days" in second.message
        plan_call = road_trip_skill.calls[0][0]
        assert plan_call["origin"] == (
            "Whitby Public Library coordinates: "
            "43.878293070619364, -78.94603844495474"
        )
        assert plan_call["destination"] == "Kissimmee, Florida"
        assert plan_call["via_points"] == ["Detroit, Michigan"]
        assert plan_call["travel_date"] == "2026-11-05"
        assert plan_call["max_drive_hours_per_day"] == 11
        assert plan_call["max_driving_days"] == 3
        assert plan_call["start_at"] == "08:00"
        assert "Plan a road trip. JSON only." not in llm_systems

    def test_direct_road_trip_parser_only_sets_explicit_via_points(self):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        parsed = VacationPlannerOrchestrator._parse_direct_road_trip_request(
            "Plan a road trip from Whitby to Kissimmee."
        )

        assert "via_points" not in parsed

    def test_home_origin_uses_memory_user_location(self, store, tmp_path):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator
        from src.stores.memory_store import MemoryStore

        memory_store = MemoryStore(tmp_path / "memory.json", tmp_path / "memory.md")
        memory_store.set("user_location", {
            "text": "Whitby, Ontario",
            "city": "Whitby",
            "latitude": 43.87982,
            "longitude": -78.9421751,
        })
        planner = VacationPlannerOrchestrator(
            trip_store=store,
            memory_store=memory_store,
        )
        planner._trip = Trip(
            trip_id="home-trip",
            name="Home to Kissimmee",
            destination="Kissimmee, Florida",
            model_extra={"origin": "Home"},
        )

        assert planner._resolve_road_trip_origin() == "Whitby, Ontario"

    def test_home_origin_without_saved_location_asks_instead_of_geocoding(self, store):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        planner = VacationPlannerOrchestrator(trip_store=store)
        planner._trip = Trip(
            trip_id="home-trip",
            name="Home to Kissimmee",
            destination="Kissimmee, Florida",
            model_extra={"origin": "Home"},
        )

        response = planner._handle_road_trip(
            "Plan the drive",
            llm_call=lambda prompt, **kwargs: "{}",
            rag_search=lambda query: [],
            skill_registry=MockSkillRegistry(),
            now_iso="2026-10-18T12:00:00",
        )

        assert response.needs_input is True
        assert "don't have a saved home location" in response.message

    def test_final_checklist_intent(self, prep_planner):
        """'What's left to do' should trigger checklist flow."""
        def mock_llm(prompt, system=""):
            if "checklist" in prompt.lower() or "preparation" in prompt.lower():
                return "**Final Checklist:**\n1. Pack bags\n2. Check passport\n3. Confirm excursions"
            return "What would you like to do?"

        response = prep_planner.handle_message(
            "What's left to do before the trip?",
            [],
            llm_call=mock_llm,
            rag_search=lambda q: [],
            skill_registry=MockSkillRegistry(),
            now_iso="2026-09-13T12:00:00",
        )

        assert response.message  # Should have content
        assert response.needs_input is True

    def test_document_check_intent(self, prep_planner):
        """'Check passport' should trigger document check."""
        def mock_llm(prompt, system=""):
            if "document" in prompt.lower() or "passport" in prompt.lower():
                return '{"passport": {"required": true, "status": "needs_action", "action": "Renew passport"}, "summary": "Passport needs renewal"}'
            if "todos" in prompt.lower():
                return '[{"title": "Renew passport", "priority": "high"}]'
            return "Checking documents..."

        response = prep_planner.handle_message(
            "Check my passport status",
            [],
            llm_call=mock_llm,
            rag_search=lambda q: [],
            skill_registry=MockSkillRegistry(),
            now_iso="2026-09-13T12:00:00",
        )

        assert response.message
        assert response.needs_input is True

    def test_default_preparation_shows_options(self, prep_planner):
        """Unclear message should show preparation options."""
        response = prep_planner.handle_message(
            "Hey, how's the trip planning going?",
            [],
            llm_call=lambda p, **kw: "",
            rag_search=lambda q: [],
            skill_registry=MockSkillRegistry(),
            now_iso="2026-09-13T12:00:00",
        )

        assert "Packing list" in response.message
        assert "Road trip" in response.message
        assert "Checklist" in response.message
        assert "Documents" in response.message


# ---------------------------------------------------------------------------
# Personal place and ETA resolution
# ---------------------------------------------------------------------------

class TestPersonalRouteAndEta:
    def test_visit_statement_does_not_start_route_resolution(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        store = TripStore(tmp_path / "trips.db")
        route_skill = MockSkill("road_trip_planner")
        rag_queries = []
        planner = VacationPlannerOrchestrator(trip_store=store)

        def llm_call(prompt, **kwargs):
            assert "Resolve the user's travel request" not in prompt
            if "Analyze this message and extract vacation/trip details" in prompt:
                return '{"destination":"Karen\'s boat"}'
            return "When are you planning to go?"

        response = planner.handle_message(
            "I'm visiting Karen's boat today.",
            [],
            llm_call=llm_call,
            rag_search=lambda query: rag_queries.append(query) or [],
            skill_registry=MockSkillRegistry({"road_trip_planner": route_skill}),
            now_iso="2026-10-18T12:00:00",
        )

        assert response.needs_input is True
        assert route_skill.calls == []
        assert rag_queries == []

    def test_saved_route_duration_calculates_leave_time_without_creating_trip(
        self, tmp_path
    ):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator
        from src.stores.memory_store import MemoryStore

        store = TripStore(tmp_path / "trips.db")
        memory = MemoryStore(tmp_path / "memory.json", tmp_path / "memory.md")
        memory.set("user_location", {"text": "Whitby, Ontario"})
        message = (
            "I need to pick up Joe at the airport on November 5, 2026 at 3:15, "
            "what time should I leave from my house?"
        )
        route_fact = "Getting to the airport takes about 45 minutes from my house."
        eta_skill = MockSkill("road_trip_planner")
        planner = VacationPlannerOrchestrator(
            trip_store=store, memory_store=memory
        )

        def llm_call(prompt, **kwargs):
            assert "Resolve the user's travel request" in prompt
            return json.dumps({
                "intent": "eta",
                "origin": "Whitby, Ontario",
                "origin_evidence": {
                    "source_id": "memory:user_location",
                    "quote": "Whitby, Ontario",
                },
                "destination": "airport",
                "destination_evidence": {
                    "source_id": "current_message",
                    "quote": message,
                },
                "duration_evidence": {
                    "source_id": "rag:route-note",
                    "quote": route_fact,
                    "origin_reference": "my house",
                    "destination_reference": "airport",
                },
                "time_reference": {
                    "kind": "arrival_deadline",
                    "answer_kind": "leave_by",
                    "source_id": "current_message",
                    "quote": message,
                },
            })

        response = planner.handle_message(
            message,
            [],
            llm_call=llm_call,
            rag_search=lambda query: [{
                "content": route_fact,
                "evidence_id": "route-note",
            }],
            skill_registry=MockSkillRegistry({"road_trip_planner": eta_skill}),
            now_iso="2026-10-18T12:00:00",
        )

        assert "saved estimate of about 45 minutes" in response.message
        assert "leave by 2:30" in response.message
        assert "live traffic" in response.message
        assert eta_skill.calls == []
        assert store.list_trips() == []

    def test_measured_eta_adds_relative_departure_time(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        store = TripStore(tmp_path / "trips.db")
        message = "What time will she get to the party here if she leaves in one hour?"
        boat_fact = "Karen's boat is at Port Perry Marina."
        party_fact = "The party is at Parkview Hall."
        eta_skill = MockSkill(
            "road_trip_planner",
            {
                "success": True,
                "output": "measured",
                "data": {
                    "origin": "Port Perry Marina",
                    "destination": "Parkview Hall",
                    "duration_minutes": 45,
                },
            },
        )
        planner = VacationPlannerOrchestrator(trip_store=store)

        def llm_call(prompt, **kwargs):
            assert "Resolve the user's travel request" in prompt
            return json.dumps({
                "intent": "eta",
                "origin": "Port Perry Marina",
                "origin_evidence": {
                    "source_id": "rag:boat-note",
                    "quote": boat_fact,
                },
                "destination": "Parkview Hall",
                "destination_evidence": {
                    "source_id": "rag:party-note",
                    "quote": party_fact,
                },
                "duration_evidence": None,
                "time_reference": {
                    "kind": "departure_offset",
                    "answer_kind": "arrival_at",
                    "source_id": "current_message",
                    "quote": message,
                },
            })

        response = planner.handle_message(
            message,
            [
                {"role": "user", "content": "I'm visiting Karen's boat today."},
                {"role": "assistant", "content": "Hope you have a nice visit."},
            ],
            llm_call=llm_call,
            rag_search=lambda query: [
                {"content": boat_fact, "evidence_id": "boat-note"},
                {"content": party_fact, "evidence_id": "party-note"},
            ],
            skill_registry=MockSkillRegistry({"road_trip_planner": eta_skill}),
            now_iso="2026-10-18T12:00:00",
        )

        assert "arrive around 1:45 PM" in response.message
        assert eta_skill.calls[0][0] == {
            "action": "estimate_eta",
            "origin": "Port Perry Marina",
            "destination": "Parkview Hall",
        }
        assert store.list_trips() == []

    def test_unverified_place_prompts_instead_of_routing(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator

        store = TripStore(tmp_path / "trips.db")
        message = "How long from here to the airport?"
        eta_skill = MockSkill("road_trip_planner")
        planner = VacationPlannerOrchestrator(trip_store=store)

        def llm_call(prompt, **kwargs):
            return json.dumps({
                "intent": "eta",
                "origin": "Home, Washington",
                "origin_evidence": {
                    "source_id": "missing-source",
                    "quote": "Home, Washington",
                },
                "destination": "airport",
                "destination_evidence": {
                    "source_id": "current_message",
                    "quote": message,
                },
            })

        response = planner.handle_message(
            message,
            [],
            llm_call=llm_call,
            rag_search=lambda query: [],
            skill_registry=MockSkillRegistry({"road_trip_planner": eta_skill}),
            now_iso="2026-10-18T12:00:00",
        )

        assert "couldn't verify both places" in response.message
        assert eta_skill.calls == []
        assert store.list_trips() == []

    def test_rag_is_available_after_date_clarification(self, tmp_path):
        from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator
        from src.stores.memory_store import MemoryStore

        store = TripStore(tmp_path / "trips.db")
        memory = MemoryStore(tmp_path / "memory.json", tmp_path / "memory.md")
        memory.set("user_location", {"text": "Whitby, Ontario"})
        first_message = "Plan a drive from my house to Karen's cottage."
        rag_queries = []
        extraction_calls = 0
        road_skill = MockSkill(
            "road_trip_planner",
            {"success": True, "output": "Measured plan", "data": {"days": []}},
        )
        planner = VacationPlannerOrchestrator(
            trip_store=store, memory_store=memory
        )

        def rag_search(query):
            rag_queries.append(query)
            return [{
                "content": "Karen's cottage is in Port Perry.",
                "evidence_id": "cottage-note",
            }]

        def llm_call(prompt, **kwargs):
            nonlocal extraction_calls
            if "Resolve the user's travel request" in prompt:
                destination_source = (
                    "rag:cottage-note"
                    if "rag:cottage-note" in prompt
                    else "active_trip"
                )
                destination_quote = (
                    "Karen's cottage is in Port Perry."
                    if destination_source.startswith("rag:")
                    else "Origin: Whitby, Ontario; destination: Port Perry"
                )
                return json.dumps({
                    "intent": "plan",
                    "origin": "Whitby, Ontario",
                    "origin_evidence": {
                        "source_id": "memory:user_location",
                        "quote": "Whitby, Ontario",
                    },
                    "destination": "Port Perry",
                    "destination_evidence": {
                        "source_id": destination_source,
                        "quote": destination_quote,
                    },
                })
            if "Analyze this message and extract vacation/trip details" in prompt:
                extraction_calls += 1
                return (
                    '{"trip_type":"road_trip"}'
                    if extraction_calls == 1
                    else '{"start_date":"2026-11-05"}'
                )
            return "When are you traveling?"

        registry = MockSkillRegistry({"road_trip_planner": road_skill})
        first = planner.handle_message(
            first_message,
            [],
            llm_call=llm_call,
            rag_search=rag_search,
            skill_registry=registry,
            now_iso="2026-10-18T12:00:00",
        )
        assert first.needs_input is True

        second = planner.handle_message(
            "November 5, 2026",
            [
                {"role": "user", "content": first_message},
                {"role": "assistant", "content": first.message},
            ],
            llm_call=llm_call,
            rag_search=rag_search,
            skill_registry=registry,
            now_iso="2026-10-18T12:01:00",
        )

        assert len(rag_queries) == 1
        assert road_skill.calls[0][0]["action"] == "plan"
        assert road_skill.calls[0][0]["origin"] == "Whitby, Ontario"
        assert road_skill.calls[0][0]["destination"] == "Port Perry"
        assert "Measured plan" in second.message


# ---------------------------------------------------------------------------
# Phase 4 Prompts
# ---------------------------------------------------------------------------

class TestPhase4Prompts:
    def test_generate_packing_list(self):
        from src.plugins.orchestrators.vacation.prompts import generate_packing_list
        trip = Trip(trip_id="t1", name="Cruise", destination="Caribbean", trip_type=TripType.CRUISE)
        prompt = generate_packing_list(trip, "", "Sunny 85F", "Snorkeling at Aruba")
        assert "Caribbean" in prompt
        assert "Snorkeling" in prompt
        assert "85F" in prompt

    def test_road_trip_plan(self):
        from src.plugins.orchestrators.vacation.prompts import road_trip_plan
        prompt = road_trip_plan("New York", "Miami", "2027-01-10", "Cruise trip", "Family-friendly")
        assert "New York" in prompt
        assert "Miami" in prompt
        assert "Family-friendly" in prompt

    def test_final_preparation_checklist(self):
        from src.plugins.orchestrators.vacation.prompts import final_preparation_checklist
        trip = Trip(trip_id="t1", name="Cruise", destination="Caribbean")
        prompt = final_preparation_checklist(trip, 14, ["Passport checked"], ["Book hotel"])
        assert "14" in prompt
        assert "Passport checked" in prompt
        assert "Book hotel" in prompt

    def test_classify_bookings_complete(self):
        from src.plugins.orchestrators.vacation.prompts import classify_bookings_complete
        trip = Trip(trip_id="t1", name="Cruise", destination="Caribbean")
        prompt = classify_bookings_complete("I've done the bookings", trip)
        assert "I've done the bookings" in prompt
        assert "Caribbean" in prompt
        assert "bookings_complete" in prompt
        # The prompt must distinguish "bookings exist" from "all done".
        assert "conservative" in prompt.lower()
