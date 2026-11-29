from __future__ import annotations

from pathlib import Path

from src.plugins.orchestrators.vacation.models import (
    DiscoveryPlace,
    ExcursionStatus,
    Reservation,
    ReservationType,
    Trip,
)
from src.plugins.orchestrators.vacation.planner import VacationPlannerOrchestrator
from src.plugins.orchestrators.vacation.store import TripStore


def test_refresh_workspace_exposes_persisted_trip(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    trip = Trip(
        trip_id="trip-aruba",
        name="Planned Trip",
        destination="Aruba",
        status="active",
    )
    store.save_trip(trip)
    planner = VacationPlannerOrchestrator(trip_store=store)

    refreshed = planner.refresh_workspace()
    rows = refreshed["trips"]["rows"]

    assert rows
    assert rows[0][1] == "Planned Trip"
    assert rows[0][2] == "Aruba"
    assert rows[0][0] == "trip-aruba"


def test_pause_resume_cancel_archive_and_delete(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    trip = Trip(trip_id="trip-alaska", name="Alaska cruise")
    store.save_trip(trip)
    planner = VacationPlannerOrchestrator(trip_store=store)
    planner._trip = trip

    paused = planner.pause_trip("trip-alaska")
    assert paused is not None
    assert paused.status == "paused"

    resumed = planner.resume_trip("trip-alaska")
    assert resumed is not None
    assert resumed.status == "active"

    cancelled = planner.cancel_trip("trip-alaska")
    assert cancelled is not None
    assert cancelled.status == "cancelled"
    assert store.get_trip("trip-alaska").status == "cancelled"

    store.save_trip(trip)
    archived = planner.archive_trip("trip-alaska")
    assert archived is not None
    assert archived.status == "completed"
    assert archived.model_extra["archived"] is True

    assert planner.delete_trip("trip-alaska", confirmed=False) is False
    assert store.get_trip("trip-alaska") is not None
    assert planner.delete_trip("trip-alaska", confirmed=True) is True
    assert store.get_trip("trip-alaska") is None


def test_cancel_and_archive_preserve_reservations_and_discovery(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    trip = Trip(trip_id="trip-aruba", name="Aruba")
    trip.reservations = [
        Reservation(
            reservation_id="reservation-1",
            trip_id="trip-aruba",
            reservation_type=ReservationType.HOTEL,
            name="Aruba hotel",
        )
    ]
    trip.discovery_places = [
        DiscoveryPlace(
            place_id="place-1",
            trip_id="trip-aruba",
            location_key="aruba",
            name="Eagle Beach",
            status=ExcursionStatus.KEPT,
        )
    ]
    store.save_trip(trip)
    planner = VacationPlannerOrchestrator(trip_store=store)
    planner._trip = trip

    planner.cancel_trip("trip-aruba")
    retained = store.get_trip("trip-aruba")
    assert retained is not None
    assert retained.reservations
    assert retained.discovery_places

    planner.archive_trip("trip-aruba")
    retained = store.get_trip("trip-aruba")
    assert retained is not None
    assert retained.reservations
    assert retained.discovery_places


def test_multiple_active_trips_can_be_switched(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    feb = Trip(trip_id="trip-feb", name="February 2027", status="active")
    oct = Trip(trip_id="trip-oct", name="October 2027", status="active")
    store.save_trip(feb)
    store.save_trip(oct)

    planner = VacationPlannerOrchestrator(trip_store=store)
    assert store.set_selected_trip("trip-feb") is True
    assert planner.switch_trip("trip-oct") is not None
    assert planner._trip.trip_id == "trip-oct"
    assert store.get_selected_trip().trip_id == "trip-oct"

    choices, choice_map = planner.get_trip_options()
    assert "February 2027" in "\n".join(choices)
    assert "October 2027" in "\n".join(choices)
    assert set(choice_map.values()) == {"trip-feb", "trip-oct"}


def test_cancelled_and_completed_trips_are_not_selectable(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    cancelled = Trip(trip_id="trip-cancelled", name="Cancelled", status="cancelled")
    completed = Trip(trip_id="trip-completed", name="Completed", status="completed")
    store.save_trip(cancelled)
    store.save_trip(completed)
    planner = VacationPlannerOrchestrator(trip_store=store)

    assert planner.switch_trip("trip-cancelled") is None
    assert planner.switch_trip("trip-completed") is None
    assert store.get_selected_trip() is None


def test_delete_confirmation_chat_flow(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    trip = Trip(trip_id="trip-delete", name="Test trip", status="active")
    store.save_trip(trip)
    planner = VacationPlannerOrchestrator(trip_store=store)
    planner._trip = trip

    first = planner.handle_message(
        "delete trip",
        [],
        llm_call=lambda prompt, system="": "{}",
        rag_search=lambda query: [],
        skill_registry=None,
        now_iso="2026-11-28T00:00:00+00:00",
    )
    assert "permanently" in first.message.lower()
    assert store.get_trip("trip-delete") is not None

    no = planner.handle_message(
        "no",
        [],
        llm_call=lambda prompt, system="": "{}",
        rag_search=lambda query: [],
        skill_registry=None,
        now_iso="2026-11-28T00:00:00+00:00",
    )
    assert "kept" in no.message.lower()
    assert store.get_trip("trip-delete") is not None


def test_cancelled_and_paused_trips_have_no_pending_checkins(tmp_path: Path):
    from src.plugins.orchestrators.vacation.models import TripCheckIn

    store = TripStore(tmp_path / "trips.db")
    trip = Trip(trip_id="trip-checkins", name="Check-ins", status="active")
    store.save_trip(trip)
    store.save_checkin(TripCheckIn(
        checkin_id="checkin-1",
        trip_id="trip-checkins",
        scheduled_at="2026-12-01T12:00:00+00:00",
        purpose="review",
    ))

    assert len(store.get_pending_checkins(before_iso="2027-01-01T00:00:00+00:00")) == 1

    trip.status = "paused"
    store.save_trip(trip)
    assert store.get_pending_checkins(before_iso="2027-01-01T00:00:00+00:00") == []

    trip.status = "cancelled"
    store.save_trip(trip)
    assert store.get_pending_checkins(before_iso="2027-01-01T00:00:00+00:00") == []


def test_trip_status_filter(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    store.save_trip(Trip(trip_id="trip-active", name="Active", status="active"))
    store.save_trip(Trip(trip_id="trip-paused", name="Paused", status="paused"))
    store.save_trip(Trip(trip_id="trip-cancelled", name="Cancelled", status="cancelled"))
    store.save_trip(Trip(trip_id="trip-completed", name="Completed", status="completed"))
    planner = VacationPlannerOrchestrator(trip_store=store)

    active_choices, active_map = planner.get_trip_options("active")
    paused_choices, paused_map = planner.get_trip_options("paused")
    cancelled_choices, cancelled_map = planner.get_trip_options("cancelled")
    archived_choices, archived_map = planner.get_trip_options("archived")

    assert any("Active" in label for label in active_choices)
    assert set(active_map.values()) == {"trip-active"}
    assert any("Paused" in label for label in paused_choices)
    assert set(paused_map.values()) == {"trip-paused"}
    assert any("Cancelled" in label for label in cancelled_choices)
    assert set(cancelled_map.values()) == {"trip-cancelled"}
    assert any("Completed" in label for label in archived_choices)
    assert set(archived_map.values()) == {"trip-completed"}


def test_create_activate_and_restore_trip(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    planner = VacationPlannerOrchestrator(trip_store=store)

    created = planner.create_trip(
        name="Alaska cruise",
        destination="Alaska",
        start_date="2029-06-01",
        end_date="2029-06-14",
        status="active",
    )
    assert created is not None
    assert created.status == "active"
    assert store.get_selected_trip().trip_id == created.trip_id

    cancelled = planner.cancel_trip(created.trip_id)
    assert cancelled is not None
    assert cancelled.status == "cancelled"
    assert planner.switch_trip(created.trip_id) is None

    restored = planner.activate_trip(created.trip_id)
    assert restored is not None
    assert restored.status == "active"
    assert restored.model_extra["archived"] is False
    assert store.get_selected_trip().trip_id == created.trip_id

    restored_paused = planner.activate_trip(created.trip_id, restore_as="paused")
    assert restored_paused is not None
    assert restored_paused.status == "paused"


def test_workspace_create_and_activate_actions(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    planner = VacationPlannerOrchestrator(trip_store=store)

    created = planner.handle_workspace_action(
        "create_trip",
        {
            "name": "October 2027",
            "destination": "Alaska",
            "start_date": "2027-10-10",
            "end_date": "2027-10-17",
            "status": "paused",
        },
    )
    assert created["success"] is True
    trip_id = created["trip_id"]
    trip = store.get_trip(trip_id)
    assert trip is not None
    assert trip.status == "paused"

    planner.cancel_trip(trip_id)
    restored = planner.handle_workspace_action(
        "activate_trip",
        {"trip_id": trip_id, "restore_as": "active"},
    )
    assert restored["success"] is True
    assert store.get_trip(trip_id).status == "active"


def test_chat_lifecycle_actions_and_trip_list(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    feb = Trip(trip_id="trip-feb", name="February 2027", status="active")
    oct = Trip(trip_id="trip-oct", name="October 2027", status="active")
    store.save_trip(feb)
    store.save_trip(oct)
    planner = VacationPlannerOrchestrator(trip_store=store)
    planner._trip = feb

    def handle(message: str):
        return planner.handle_message(
            message,
            [],
            llm_call=lambda prompt, system="": "{}",
            rag_search=lambda query: [],
            skill_registry=None,
            now_iso="2026-11-28T00:00:00+00:00",
        )

    listed = handle("list my trips")
    assert "February 2027" in listed.message
    assert "October 2027" in listed.message

    created = handle("create trip named Alaska 2029")
    assert "Created" in created.message

    switched = handle("switch trip to October 2027")
    assert "Switched" in switched.message

    paused = handle("pause trip")
    assert "Paused" in paused.message
    assert store.get_trip("trip-oct").status == "paused"

    resumed = handle("resume trip")
    assert "Resumed" in resumed.message
    assert store.get_trip("trip-oct").status == "active"

    cancelled = handle("cancel trip")
    assert "Cancel" in cancelled.message
    cancelled_confirmed = handle("yes, cancel trip")
    assert "Cancelled" in cancelled_confirmed.message
    assert store.get_trip("trip-oct").status == "cancelled"

    restored = handle("activate trip October 2027")
    assert "Activated" in restored.message
    assert store.get_trip("trip-oct").status == "active"

    switched_back = handle("switch trip to February 2027")
    assert "Switched" in switched_back.message
    archive_prompt = handle("archive trip")
    assert "Archive" in archive_prompt.message
    archived = handle("yes, archive trip")
    assert "Archived" in archived.message
    assert store.get_trip("trip-feb").status == "completed"


def test_workspace_refresh_switches_all_trip_linked_data(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    feb = Trip(trip_id="trip-feb", name="February 2027", status="active", destination="Aruba")
    oct = Trip(trip_id="trip-oct", name="October 2027", status="active", destination="Alaska")
    store.save_trip(feb)
    store.save_trip(oct)
    planner = VacationPlannerOrchestrator(trip_store=store)
    planner._trip = feb

    first = planner.refresh_workspace()
    assert first["trips"]["rows"]
    assert planner.switch_trip("trip-oct") is not None
    refreshed = planner.refresh_workspace()

    assert "Alaska" in refreshed["overview"]
    assert refreshed["active"] is True
