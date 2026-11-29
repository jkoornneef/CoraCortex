from __future__ import annotations

from pathlib import Path

from src.plugins.orchestrators.vacation.models import (
    DiscoveryPlace,
    ExcursionStatus,
    Reservation,
    ReservationType,
    Trip,
    TripType,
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


def test_template_preview_has_no_side_effects(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    source = Trip(
        trip_id="trip-2026",
        name="February 2026 Cape Canaveral",
        destination="Cape Canaveral",
        start_date="2026-02-10",
        end_date="2026-02-17",
        ports_of_call=["St. Thomas", "St. Maarten"],
        status="active",
        model_extra={"origin": "Home", "cuisine_preferences": ["seafood"]},
    )
    store.save_trip(source)
    store.set_selected_trip(source.trip_id)
    planner = VacationPlannerOrchestrator(trip_store=store)

    preview = planner.build_trip_template_preview(
        source.trip_id,
        requested_sections=["route_pattern", "port_pattern"],
    )

    assert preview is not None
    assert preview.source["trip_id"] == source.trip_id
    assert preview.copied_sections == ["route_pattern", "port_pattern"]
    assert store.get_selected_trip().trip_id == source.trip_id
    assert source.start_date == "2026-02-10"


def test_create_trip_from_template_preserves_source_and_clears_commitments(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    source = Trip(
        trip_id="trip-2026",
        name="February 2026 Cape Canaveral",
        destination="Cape Canaveral",
        start_date="2026-02-10",
        end_date="2026-02-17",
        ports_of_call=["St. Thomas", "St. Maarten"],
        bookings=[{"name": "Old cabin"}],
        packing_list_doc="old-packing-list",
        road_trip_id="old-road-trip",
        status="completed",
        model_extra={"origin": "Home", "cuisine_preferences": ["seafood"]},
    )
    source.reservations = [
        Reservation(
            reservation_id="old-reservation",
            trip_id=source.trip_id,
            reservation_type=ReservationType.HOTEL,
            name="Old hotel",
            confirmation_number="OLD-123",
        )
    ]
    source.discovery_places = [
        DiscoveryPlace(
            place_id="old-place",
            trip_id=source.trip_id,
            location_key="st-thomas",
            name="Old beach",
            status=ExcursionStatus.KEPT,
        )
    ]
    store.save_trip(source)
    planner = VacationPlannerOrchestrator(trip_store=store)

    new_trip = planner.create_trip_from_template(
        {
            "source_trip_id": source.trip_id,
            "name": "February 2027 Cape Canaveral",
            "destination": "Cape Canaveral",
            "start_date": "2027-02-12",
            "end_date": "2027-02-19",
            "status": "active",
            "template_sections": ["travel_preferences", "route_pattern", "port_pattern"],
            "ports_of_call": ["St. Thomas", "St. Maarten"],
            "port_decisions": [
                {
                    "port": "St. Thomas",
                    "action": "stay_ship",
                },
                {
                    "port": "St. Maarten",
                    "action": "keep_liked",
                    "source_place_id": "old-place",
                    "source_place_name": "Old beach",
                },
            ],
        }
    )

    assert new_trip is not None
    assert new_trip.trip_id != source.trip_id
    assert new_trip.start_date == "2027-02-12"
    assert new_trip.ports_of_call == ["St. Thomas", "St. Maarten"]
    assert new_trip.reservations == []
    assert new_trip.bookings == []
    assert new_trip.discovery_places == []
    assert new_trip.packing_list_doc is None
    assert new_trip.road_trip_id is None
    assert new_trip.model_extra["template_source"]["source_trip_id"] == source.trip_id
    assert new_trip.model_extra["template_port_decisions"][0]["action"] == "stay_ship"
    assert store.get_trip(source.trip_id).bookings == [{"name": "Old cabin"}]
    assert store.get_trip(source.trip_id).reservations
    assert store.get_selected_trip().trip_id == new_trip.trip_id


def test_cancelled_template_source_is_rejected_and_unknown_sections_fail(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    source = Trip(trip_id="trip-cancelled", name="Cancelled", status="cancelled")
    store.save_trip(source)
    planner = VacationPlannerOrchestrator(trip_store=store)

    assert planner.build_trip_template_preview(source.trip_id) is None
    assert planner.create_trip_from_template(
        {
            "source_trip_id": source.trip_id,
            "name": "Cancelled template",
            "template_sections": ["route_pattern"],
        }
    ) is None

    active = Trip(trip_id="trip-active", name="Active", status="active")
    store.save_trip(active)
    assert planner.create_trip_from_template(
        {
            "source_trip_id": active.trip_id,
            "name": "Invalid template",
            "template_sections": ["unknown_section"],
        }
    ) is None


def test_template_port_decisions_control_discovery_and_todos(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    trip = Trip(
        trip_id="trip-template",
        name="Cruise 2027",
        trip_type=TripType.CRUISE,
        ports_of_call=["St. Thomas", "St. Maarten"],
        status="active",
        model_extra={
            "template_port_decisions": [
                {"port": "St. Thomas", "action": "stay_ship"},
                {
                    "port": "St. Maarten",
                    "action": "alternatives",
                    "source_place_name": "Old Beach",
                },
            ]
        },
    )
    store.save_trip(trip)
    planner = VacationPlannerOrchestrator(trip_store=store)
    planner._trip = trip

    assert planner.get_template_port_decision("St. Thomas")["action"] == "stay_ship"
    assert planner.get_template_port_decision("st. maarten")["action"] == "alternatives"
    assert "Template port decisions" in planner.get_discovery_html()

    todos = planner._generate_itinerary_todos()
    research_titles = [
        todo["title"]
        for todo in todos
        if "Research excursions" in todo["title"]
    ]
    assert not any("St. Thomas" in title for title in research_titles)
    assert any("St. Maarten" in title for title in research_titles)


def test_chat_template_preview_and_confirmation(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    source = Trip(
        trip_id="trip-cape-2026",
        name="Cape Canaveral 2026",
        destination="Cape Canaveral",
        ports_of_call=["St. Thomas"],
        status="completed",
    )
    store.save_trip(source)
    planner = VacationPlannerOrchestrator(trip_store=store)

    def handle(message: str):
        return planner.handle_message(
            message,
            [],
            llm_call=lambda prompt, system="": "{}",
            rag_search=lambda query: [],
            skill_registry=None,
            now_iso="2026-11-28T00:00:00+00:00",
        )

    preview = handle("start with my previous trip Cape Canaveral 2026")
    assert "Cape Canaveral 2026" in preview.message
    assert "will not be copied" in preview.message
    assert preview.needs_input is True

    created = handle("yes, create template")
    assert "Created" in created.message
    active = store.get_selected_trip()
    assert active is not None
    assert active.trip_id != source.trip_id
    assert active.ports_of_call == ["St. Thomas"]


def test_chat_template_edit_cancel_and_start_fresh(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    source = Trip(
        trip_id="trip-2026",
        name="Miami 2026",
        destination="Miami",
        ports_of_call=["Nassau"],
        status="completed",
    )
    store.save_trip(source)
    planner = VacationPlannerOrchestrator(trip_store=store)

    def handle(message: str):
        return planner.handle_message(
            message,
            [],
            llm_call=lambda prompt, system="": "{}",
            rag_search=lambda query: [],
            skill_registry=None,
            now_iso="2026-11-28T00:00:00+00:00",
        )

    preview = handle("start with previous trip Miami 2026")
    assert "Miami 2026" in preview.message

    destination = handle("change destination to Miami")
    assert "Miami" in destination.message
    assert planner._pending_template_request.destination == "Miami"

    dates = handle("set dates to 2027-02-12 to 2027-02-19")
    assert "2027-02-12" in dates.message
    assert planner._pending_template_request.start_date == "2027-02-12"
    assert planner._pending_template_request.end_date == "2027-02-19"

    ports = handle("change ports to Nassau, Cozumel")
    assert "Nassau" in ports.message
    assert planner._pending_template_request.ports_of_call == ["Nassau", "Cozumel"]

    cancelled = handle("cancel")
    assert "not changed" in cancelled.message
    assert planner._pending_template_request is None
    assert store.get_selected_trip() is None

    preview_again = handle("use Miami 2026 as template")
    assert preview_again.needs_input is True
    fresh = handle("start fresh")
    assert "from scratch" in fresh.message
    assert planner._pending_template_request is None
    active = store.get_selected_trip()
    assert active is not None
    assert active.trip_id != source.trip_id
    assert "template_source" not in active.model_extra


def test_chat_template_per_port_decisions(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    source = Trip(
        trip_id="trip-cruise",
        name="Cruise 2026",
        ports_of_call=["St. Thomas", "St. Maarten"],
        status="completed",
    )
    store.save_trip(source)
    planner = VacationPlannerOrchestrator(trip_store=store)

    def handle(message: str):
        return planner.handle_message(
            message,
            [],
            llm_call=lambda prompt, system="": "{}",
            rag_search=lambda query: [],
            skill_registry=None,
            now_iso="2026-11-28T00:00:00+00:00",
        )

    handle("start with previous trip Cruise 2026")
    ship = handle("stay on ship in St. Thomas")
    assert "Stay On The Ship" in ship.message or "stay on the ship" in ship.message

    keep = handle("keep Eagle Beach at St. Maarten")
    assert "keep the previously liked place" in keep.message

    alternatives = handle("find alternatives for Nassau")
    assert "find alternatives" in alternatives.message

    decisions = {
        item["port"]: item
        for item in planner._pending_template_request.port_decisions
    }
    assert decisions["St. Thomas"]["action"] == "stay_ship"
    assert decisions["St. Maarten"]["action"] == "keep_liked"
    assert decisions["St. Maarten"]["source_place_name"] == "Eagle Beach"
    assert decisions["Nassau"]["action"] == "alternatives"


def test_confirmation_without_pending_template_is_safe(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    planner = VacationPlannerOrchestrator(trip_store=store)

    result = planner.handle_message(
        "create template",
        [],
        llm_call=lambda prompt, system="": "{}",
        rag_search=lambda query: [],
        skill_registry=None,
        now_iso="2026-11-28T00:00:00+00:00",
    )

    assert "Choose a previous trip" in result.message
    assert result.needs_input is True
    assert store.list_trips() == []


def test_workspace_preview_and_create_template_actions(tmp_path: Path):
    store = TripStore(tmp_path / "trips.db")
    source = Trip(
        trip_id="trip-source",
        name="Miami cruise 2026",
        destination="Miami",
        start_date="2026-02-10",
        end_date="2026-02-17",
        ports_of_call=["Nassau"],
        road_trip_id="old-road-trip",
        status="completed",
    )
    store.save_trip(source)
    planner = VacationPlannerOrchestrator(trip_store=store)

    preview = planner.handle_workspace_action(
        "preview_trip_template",
        {
            "source_trip_id": source.trip_id,
            "template_sections": ["route_pattern", "port_pattern"],
        },
    )
    assert preview["success"] is True
    assert preview["preview"]["source"]["trip_id"] == source.trip_id
    assert store.get_trip(source.trip_id).road_trip_id == "old-road-trip"
    assert store.get_selected_trip() is None

    created = planner.handle_workspace_action(
        "create_trip_from_template",
        {
            "source_trip_id": source.trip_id,
            "name": "Miami cruise 2027",
            "destination": "Miami",
            "start_date": "2027-02-12",
            "end_date": "2027-02-19",
            "status": "active",
            "template_sections": ["route_pattern", "port_pattern"],
            "ports_of_call": ["Nassau", "Cozumel"],
            "port_decisions": [
                {"port": "Nassau", "action": "stay_ship"},
                {"port": "Cozumel", "action": "decide_later"},
            ],
        },
    )
    assert created["success"] is True
    new_trip = store.get_trip(created["trip_id"])
    assert new_trip is not None
    assert new_trip.ports_of_call == ["Nassau", "Cozumel"]
    assert new_trip.road_trip_id is None
    assert new_trip.reservations == []
    assert store.get_selected_trip().trip_id == new_trip.trip_id
