"""
Vacation Planner Orchestrator — multi-phase trip planning.

This is the first **OrchestratorPlugin** implementation.  It demonstrates
the pattern of a stateful, multi-session workflow that uses the LLM,
RAG, and atomic skills as resources while maintaining a state machine.

Phases:
    initial_planning → gather basic trip info
    itinerary_building → research, email check, RAG lookup
    booking → track bookings (future)
    preparation → packing, docs, road trip
    active → trip underway (future)
    post_trip → review, lessons (future)

See ``docs/ORCHESTRATOR-DESIGN.md`` for the full architecture.
"""

from __future__ import annotations

import logging
import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from src.plugins.orchestrators.base import (
    ExpertSurface,
    ExpertWorkspace,
    OrchestratorPlugin,
    OrchestratorResponse,
    OrchestratorStatus,
)
from src.plugins.orchestrators.vacation.extractor import TripExtractor
from src.plugins.orchestrators.vacation.discovery import (
    DISCOVERY_KEY,
    apply_attraction_preferences,
    build_segment_chain,
    build_candidate_routes,
    build_route_shape_comparison,
    calculate_distance_budget,
    calculate_trip_fit,
    fit_attractions,
    merge_discovery_intake,
    next_discovery_question,
    next_segment_start,
)
from src.plugins.orchestrators.vacation.dependencies import (
    evaluate_dependencies,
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
    utc_now_iso,
)
from src.plugins.orchestrators.vacation.models import (
    DiscoveryPlace,
    ExcursionStatus,
    ReservationStatus,
    ReservationType,
    TemplateSection,
    TripTemplatePreview,
    TripTemplateRequest,
    TripTemplateResult,
    TripStatus,
    Trip,
    TripCheckIn,
    TripType,
    TravelParty,
    VacationPhase,
)
from src.plugins.orchestrators.vacation.prompts import (
    analyze_rag_context,
    get_missing_fields,
    generate_trip_progress_report,
    analyze_email_itinerary,
    analyze_preferences,
    suggest_excursions,
    extract_ports_from_itinerary,
    confirm_itinerary,
    check_in_analysis,
    classify_bookings_complete,
    document_check_analysis,
    generate_document_todos,
    check_in_reminder_message,
    generate_packing_list,
    road_trip_plan,
    final_preparation_checklist,
    resolve_route_references,
    parse_discovery_request_prompt,
)
from src.plugins.orchestrators.vacation.store import TripStore
from src.plugins.orchestrators.config import VacationConfig

logger = logging.getLogger(__name__)


class VacationPlannerOrchestrator(OrchestratorPlugin):
    """Multi-phase vacation planning orchestrator.

    Parameters
    ----------
    trip_store:
        Persistence layer for trip state and check-ins.
    config:
        Optional :class:`~src.plugins.orchestrators.config.VacationConfig`.
        When omitted the dataclass defaults apply, so the orchestrator stays
        constructible in tests without a config file.
    """

    def __init__(
        self,
        trip_store: TripStore,
        config: "VacationConfig | None" = None,
        memory_store: Any = None,
        routing_service: Any = None,
        geocoding_service: Any = None,
    ) -> None:
        self._store = trip_store
        from src.workflows.engine import WorkflowEngine
        self.attach_workflow_engine(WorkflowEngine(trip_store.conn, "vacation_planner"))
        self._extractor = TripExtractor()
        self._trip: Trip | None = None
        self._config = config or VacationConfig()
        self._memory_store = memory_store
        self._routing_service = routing_service
        self._geocoding_service = geocoding_service
        #: The overnight question currently awaiting an answer, or ``None``.
        #:
        #: ⚠️ Deliberately **per-orchestrator, not per-turn**. A pending choice
        #: is offered on turn N and answered on turn N+1, so anything scoped to
        #: a single call (like ``ToolExchange``) would be discarded before the
        #: user could reply. The orchestrator is already per-conversation
        #: long-lived state — the same lifetime this needs.
        self._pending_choice: dict | None = None
        self._last_rejected_venue: str = ""
        self._pending_delete_trip_id: str | None = None
        self._pending_cancel_trip_id: str | None = None
        self._pending_archive_trip_id: str | None = None
        self._pending_template_request: TripTemplateRequest | None = None

    @property
    def pending_choice(self) -> dict | None:
        """The overnight question awaiting an answer, or ``None``.

        Read by the host (the Gradio picker) to render the options.  The
        ``ref`` in each option is an opaque id: the user clicks a button or
        types the hotel's name, and the host sends that back — never a bare
        ordinal, which would collide with an exit number on the same screen.
        """
        return self._pending_choice

    def get_workspace(self) -> ExpertWorkspace:
        """Describe the Vacation Planner's plugin-owned workspace surfaces."""
        return ExpertWorkspace(
            title="Vacation workspace",
            surfaces=(
                ExpertSurface("trips", "Trips", "trips"),
                ExpertSurface("overview", "Overview", "html"),
                ExpertSurface("itinerary", "Itinerary", "html"),
                ExpertSurface("discovery", "Discovery", "html"),
                ExpertSurface("map", "Map", "map"),
                ExpertSurface("reservations", "Reservations", "reservations"),
                ExpertSurface("checklist", "Checklist", "html"),
                ExpertSurface("comparison", "Compare", "html"),
            ),
        )

    def refresh_workspace(self) -> dict[str, Any]:
        """Refresh values for the generic Expert workspace host."""
        trip = self._load_active_trip()
        rows = self.get_reservation_rows()
        discovery_choices, discovery_choice_map = self.get_discovery_options()
        trip_rows = self.get_trip_rows()
        choices: list[str] = []
        choice_map: dict[str, str] = {}
        for label, reservation_id in self.get_reservation_options():
            choices.append(label)
            choice_map[label] = reservation_id
        return {
            "trips": {"rows": trip_rows},
            "overview": self.get_overview_html(),
            "itinerary": self.get_itinerary_html(),
            "discovery": self.get_discovery_html(),
            "map": self.get_map_html(),
            "discovery_choices": {
                "choices": discovery_choices,
                "choice_map": discovery_choice_map,
            },
            "reservations": {
                "rows": rows,
                "choices": choices,
                "choice_map": choice_map,
                "status": f"{len(rows)} reservation record(s).",
            },
            "checklist": self.get_checklist_html(),
            "comparison": self.get_comparison_html(),
            "active": trip is not None,
        }

    def handle_workspace_action(
        self,
        action_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Handle Vacation Planner controls without exposing them to main.py."""
        if action_id == "capture_text":
            text = str(payload.get("text") or "").strip()
            if not text:
                return {"success": False, "message": "Paste or drop reservation text before saving."}
            candidate = self.capture_reservation_text(
                text,
                source="manual",
                source_name=str(payload.get("source_name") or "Pasted confirmation"),
            )
            if candidate is None:
                return {"success": False, "message": "Could not create a reservation candidate."}
            return {
                "success": True,
                "message": (
                    f"Captured {candidate.get('name') or candidate.get('reservation_type')} "
                    "as a candidate. Review and confirm it below."
                ),
            }

        if action_id == "capture_files":
            raw_files = payload.get("files") or []
            if isinstance(raw_files, (str, Path)):
                raw_files = [raw_files]
            if not isinstance(raw_files, (list, tuple)):
                raw_files = []

            from src.ingestion.content_extract import extract_content

            captured = 0
            unsupported: list[str] = []
            for raw_file in raw_files:
                if not raw_file:
                    continue
                path = Path(str(raw_file))
                try:
                    text = extract_content(path, file_name=path.name)
                except Exception:
                    text = None
                if not text or not str(text).strip():
                    unsupported.append(path.name)
                    continue
                suffix = path.suffix.casefold()
                source = "email" if suffix == ".eml" else "file"
                candidate = self.capture_reservation_text(
                    str(text).strip(),
                    source=source,
                    source_name=path.name,
                    source_path=str(path),
                )
                if candidate is not None:
                    captured += 1
            message = f"Captured {captured} reservation candidate(s)."
            if unsupported:
                message += f" Could not read: {', '.join(unsupported)}"
            return {"success": captured > 0, "message": message, "captured": captured}

        if action_id == "get_reservation":
            reservation_id = str(payload.get("reservation_id") or "")
            reservation = self.get_reservation(reservation_id)
            if reservation is None:
                return {"success": False, "message": "Reservation not found.", "reservation": None}
            return {"success": True, "message": "", "reservation": reservation}

        if action_id == "update_reservation":
            reservation_id = str(payload.get("reservation_id") or "")
            if not reservation_id:
                return {"success": False, "message": "Select a reservation first."}
            fields = payload.get("fields")
            if not isinstance(fields, dict):
                fields = {}
            updated = self.update_reservation(reservation_id, fields)
            if updated is None:
                return {"success": False, "message": "Reservation not found."}
            return {"success": True, "message": "Reservation edits saved."}

        if action_id == "confirm_reservation":
            reservation_id = str(payload.get("reservation_id") or "")
            if not reservation_id:
                return {"success": False, "message": "Select a reservation first."}
            if self.confirm_reservation(reservation_id) is None:
                return {"success": False, "message": "Reservation not found."}
            return {"success": True, "message": "Reservation confirmed and stored."}

        if action_id == "discard_reservation":
            reservation_id = str(payload.get("reservation_id") or "")
            if not reservation_id:
                return {"success": False, "message": "Select a reservation first."}
            if not self.discard_reservation(reservation_id):
                return {"success": False, "message": "Reservation not found."}
            return {"success": True, "message": "Reservation candidate discarded."}

        if action_id == "switch_trip":
            trip_id = str(payload.get("trip_id") or "")
            if not trip_id:
                return {"success": False, "message": "Select a trip first."}
            trip = self.switch_trip(trip_id)
            if trip is None:
                return {"success": False, "message": "Trip not found or not active."}
            return {"success": True, "message": f"Switched to {trip.name}."}

        if action_id == "pause_trip":
            trip_id = str(payload.get("trip_id") or "")
            trip = self.pause_trip(trip_id or None)
            return (
                {"success": True, "message": f"Paused {trip.name}."}
                if trip
                else {"success": False, "message": "Trip not found."}
            )

        if action_id == "resume_trip":
            trip_id = str(payload.get("trip_id") or "")
            trip = self.resume_trip(trip_id)
            return (
                {"success": True, "message": f"Resumed {trip.name}."}
                if trip
                else {"success": False, "message": "Trip not found."}
            )

        if action_id in {"activate_trip", "restore_trip"}:
            trip_id = str(payload.get("trip_id") or "")
            restore_as = str(payload.get("restore_as") or "active")
            trip = self.activate_trip(trip_id, restore_as=restore_as)
            return (
                {
                    "success": True,
                    "message": f"{'Activated' if restore_as == 'active' else 'Restored'} {trip.name}.",
                }
                if trip
                else {"success": False, "message": "Trip not found or invalid restore state."}
            )

        if action_id == "create_trip":
            trip = self.create_trip(
                name=str(payload.get("name") or ""),
                destination=str(payload.get("destination") or ""),
                start_date=str(payload.get("start_date") or ""),
                end_date=str(payload.get("end_date") or ""),
                status=str(payload.get("status") or "active"),
            )
            return (
                {"success": True, "message": f"Created trip {trip.name}.", "trip_id": trip.trip_id}
                if trip
                else {"success": False, "message": "Trip name is required."}
            )

        if action_id == "preview_trip_template":
            source_trip_id = str(payload.get("source_trip_id") or "")
            sections = payload.get("template_sections")
            if not isinstance(sections, list):
                sections = []
            preview = self.build_trip_template_preview(
                source_trip_id,
                requested_sections=[str(item) for item in sections],
            )
            if preview is None:
                return {
                    "success": False,
                    "message": "The previous trip could not be found or selected.",
                }
            return {"success": True, "preview": preview.to_dict()}

        if action_id == "create_trip_from_template":
            request = TripTemplateRequest.from_dict(payload)
            trip = self.create_trip_from_template(request)
            if trip is None:
                return {
                    "success": False,
                    "message": "Could not create the trip template. Review the source, name, sections, and port choices.",
                }
            result = TripTemplateResult(trip_id=trip.trip_id, selected=True)
            return {
                "success": True,
                "message": f"Created trip {trip.name} from a previous trip template.",
                **result.to_dict(),
            }

        if action_id == "cancel_trip":
            trip_id = str(payload.get("trip_id") or "")
            if not bool(payload.get("confirmed", False)):
                return {"success": False, "message": "Cancellation confirmation required."}
            trip = self.cancel_trip(trip_id or None)
            return (
                {"success": True, "message": f"Cancelled {trip.name}."}
                if trip
                else {"success": False, "message": "Trip not found."}
            )

        if action_id == "archive_trip":
            trip_id = str(payload.get("trip_id") or "")
            if not bool(payload.get("confirmed", False)):
                return {"success": False, "message": "Archive confirmation required."}
            trip = self.archive_trip(trip_id or None)
            return (
                {"success": True, "message": f"Archived {trip.name}."}
                if trip
                else {"success": False, "message": "Trip not found."}
            )

        if action_id == "delete_trip":
            trip_id = str(payload.get("trip_id") or "")
            confirmed = bool(payload.get("confirmed", False))
            if not trip_id:
                return {"success": False, "message": "Select a trip first."}
            if not confirmed:
                return {"success": False, "message": "Delete confirmation required."}
            if not self.delete_trip(trip_id, confirmed=True):
                return {"success": False, "message": "Trip not found."}
            return {"success": True, "message": "Trip deleted permanently."}

        if action_id in {"keep_discovery", "discard_discovery", "defer_discovery", "reinstate_discovery"}:
            place_id = str(payload.get("place_id") or "")
            if not place_id:
                return {"success": False, "message": "Select a discovery place first."}
            status = {
                "keep_discovery": ExcursionStatus.KEPT,
                "discard_discovery": ExcursionStatus.DISCARDED,
                "defer_discovery": ExcursionStatus.DEFERRED,
                "reinstate_discovery": ExcursionStatus.INTERESTED,
            }[action_id]
            updated = self.set_discovery_status(
                place_id,
                status,
                reason=str(payload.get("reason") or "Updated from Vacation workspace"),
            )
            if updated is None:
                return {"success": False, "message": "Discovery place not found."}
            return {
                "success": True,
                "message": (
                    f"{updated.name} marked "
                    f"{updated.status.value.replace('_', ' ').title()}."
                ),
            }

        if action_id == "set_comparison_priorities":
            priorities = payload.get("priorities") or []
            self.set_comparison_priorities(
                [str(item) for item in priorities]
                if isinstance(priorities, (list, tuple))
                else []
            )
            return {"success": True, "message": "Comparison priorities saved."}

        if action_id == "add_comparison_candidate":
            candidate = payload.get("candidate")
            if not isinstance(candidate, dict):
                return {"success": False, "message": "Candidate details are required."}
            saved = self.add_comparison_candidate(candidate)
            if saved is None:
                return {"success": False, "message": "Could not add the candidate."}
            return {
                "success": True,
                "message": f"Added {saved.get('name') or saved.get('category')} to comparison.",
                "candidate_id": saved.get("candidate_id"),
            }

        return super().handle_workspace_action(action_id, payload)

    def _load_active_trip(self) -> Trip | None:
        if self._trip is None:
            self._trip = self._store.get_active_trip()
        self._sync_workflow_trip(self._trip)
        return self._trip

    def _sync_workflow_trip(self, trip: Any | None) -> None:
        if trip is None:
            return
        status = OrchestratorStatus.ACTIVE
        try:
            status = OrchestratorStatus(str(trip.status))
        except ValueError:
            status = OrchestratorStatus.ACTIVE
        self.sync_workflow(
            f"vacation:{trip.trip_id}",
            phase=str(trip.phase),
            status=status,
            context={
                "name": trip.name,
                "destination": trip.destination,
                "start_date": trip.start_date,
                "end_date": trip.end_date,
                "trip_type": trip.trip_type,
            },
        )

    def get_trip_options(self, status_filter: str = "all") -> tuple[list[str], dict[str, str]]:
        """Return (labels, label->trip_id) for the multi-trip workspace."""
        filter_key = str(status_filter or "all").strip().casefold()
        if filter_key == "archived":
            filter_key = TripStatus.COMPLETED.value
        if filter_key == "all":
            trips = self._store.list_trips()
        else:
            trips = self._store.list_trips(status=filter_key)
        choices: list[str] = []
        choice_map: dict[str, str] = {}
        selected = self._store.get_selected_trip()
        for trip in sorted(
            trips,
            key=lambda item: (
                0 if item.status == TripStatus.ACTIVE.value else 1,
                str(item.start_date or "9999-12-31"),
                str(item.updated_at or ""),
            ),
        ):
            status = str(trip.status or "active").replace("_", " ").title()
            dates = trip.start_date or "date not set"
            if trip.end_date:
                dates += f" -> {trip.end_date}"
            destination = str(trip.destination or "").strip()
            destination_suffix = f" | {destination}" if destination else ""
            label = f"{trip.name}{destination_suffix} | {dates} | {status}"
            if selected is not None and trip.trip_id == selected.trip_id:
                label += " | selected"
            choices.append(label)
            choice_map[label] = trip.trip_id
        return choices, choice_map

    def get_trip_rows(self, status_filter: str = "all") -> list[list[Any]]:
        filter_key = str(status_filter or "all").strip().casefold()
        if filter_key == "archived":
            filter_key = TripStatus.COMPLETED.value
        trips = (
            self._store.list_trips()
            if filter_key == "all"
            else self._store.list_trips(status=filter_key)
        )
        selected = self._store.get_selected_trip()
        rows: list[list[Any]] = []
        for trip in sorted(
            trips,
            key=lambda item: (
                0 if item.status == TripStatus.ACTIVE.value else 1,
                str(item.start_date or "9999-12-31"),
                str(item.updated_at or ""),
            ),
        ):
            rows.append([
                trip.trip_id,
                trip.name,
                trip.destination or "",
                trip.start_date or "",
                trip.end_date or "",
                str(trip.status or "active").replace("_", " ").title(),
                "Yes" if selected is not None and trip.trip_id == selected.trip_id else "No",
            ])
        return rows

    def get_trip_history_html(self) -> str:
        trips = self._store.list_trips()
        if not trips:
            return "<p>No trips are stored yet.</p>"
        import html

        rows: list[str] = []
        for trip in trips:
            status = str(trip.status or "active").replace("_", " ").title()
            name = html.escape(trip.name)
            destination = html.escape(trip.destination or "Not set")
            dates = html.escape(trip.start_date or "date not set")
            if trip.end_date:
                dates += " -> " + html.escape(trip.end_date)
            rows.append(
                "<tr>"
                f"<td><b>{name}</b></td>"
                f"<td>{destination}</td>"
                f"<td>{dates}</td>"
                f"<td>{status}</td>"
                "</tr>"
            )
        return (
            "<table style='width:100%;border-collapse:collapse'>"
            "<thead><tr><th>Name</th><th>Destination</th><th>Dates</th><th>Status</th></tr></thead>"
            "<tbody>" + "".join(rows) + "</tbody></table>"
        )

    def switch_trip(self, trip_id: str) -> Trip | None:
        trip = self._store.get_trip(trip_id)
        if trip is None or trip.status in {
            TripStatus.CANCELLED.value,
            TripStatus.COMPLETED.value,
        }:
            return None
        if not self._store.set_selected_trip(trip_id):
            return None
        self._trip = trip
        return trip

    def pause_trip(self, trip_id: str | None = None) -> Trip | None:
        trip = self._store.get_trip(trip_id) if trip_id else self._load_active_trip()
        if trip is None:
            return None
        trip.status = TripStatus.PAUSED.value
        trip.model_extra["paused_at"] = datetime.now(timezone.utc).isoformat()
        trip.model_extra["archived"] = False
        self._store.save_trip(trip)
        if self._trip and self._trip.trip_id == trip.trip_id:
            self._trip = trip
        return trip

    def resume_trip(self, trip_id: str) -> Trip | None:
        trip = self._store.get_trip(trip_id)
        if trip is None:
            return None
        trip.status = TripStatus.ACTIVE.value
        trip.model_extra.pop("paused_at", None)
        trip.model_extra["resumed_at"] = datetime.now(timezone.utc).isoformat()
        trip.model_extra["archived"] = False
        self._store.save_trip(trip)
        self._store.set_selected_trip(trip_id)
        self._trip = trip
        return trip

    def activate_trip(self, trip_id: str, *, restore_as: str = "active") -> Trip | None:
        """Restore a paused, cancelled, or archived trip as active or paused."""
        trip = self._store.get_trip(trip_id)
        if trip is None:
            return None
        target = str(restore_as or "active").strip().casefold()
        if target not in {TripStatus.ACTIVE.value, TripStatus.PAUSED.value}:
            return None
        trip.status = target
        trip.model_extra["restored_at"] = datetime.now(timezone.utc).isoformat()
        trip.model_extra["archived"] = False
        trip.model_extra.pop("paused_at", None)
        if target == TripStatus.PAUSED.value:
            trip.model_extra["paused_at"] = datetime.now(timezone.utc).isoformat()
        trip.phase = (
            VacationPhase.PREPARATION.value
            if trip.model_extra.get("bookings_complete")
            else VacationPhase.INITIAL_PLANNING.value
        )
        self._store.save_trip(trip)
        if self._store.set_selected_trip(trip_id):
            self._trip = trip
            return trip
        return None

    def create_trip(
        self,
        *,
        name: str,
        destination: str = "",
        start_date: str = "",
        end_date: str = "",
        status: str = "active",
    ) -> Trip | None:
        clean_name = " ".join(str(name or "").strip().split())
        if not clean_name:
            return None
        target = str(status or "active").strip().casefold()
        if target not in {TripStatus.ACTIVE.value, TripStatus.PAUSED.value}:
            target = TripStatus.ACTIVE.value
        trip = Trip(
            trip_id=str(uuid.uuid4()),
            name=clean_name,
            destination=str(destination or "").strip() or None,
            start_date=str(start_date or "").strip() or None,
            end_date=str(end_date or "").strip() or None,
            status=target,
            phase=VacationPhase.INITIAL_PLANNING.value,
            model_extra={"created_from": "trip_lifecycle_ui"},
        )
        self._store.save_trip(trip)
        self._store.set_selected_trip(trip.trip_id)
        self._trip = trip
        return trip

    def build_trip_template_preview(
        self,
        source_trip_id: str,
        *,
        requested_sections: list[str] | None = None,
    ) -> TripTemplatePreview | None:
        """Return a no-side-effect preview of a reusable trip template."""
        source = self._store.get_trip(str(source_trip_id or "").strip())
        if source is None or source.status == TripStatus.CANCELLED.value:
            return None

        valid_sections = {section.value for section in TemplateSection}
        if requested_sections is None:
            sections = sorted(valid_sections)
        else:
            sections = []
            for item in requested_sections:
                clean = str(item).strip().casefold()
                if clean in valid_sections and clean not in sections:
                    sections.append(clean)
            if not sections:
                sections = [
                    TemplateSection.TRAVEL_PREFERENCES.value,
                    TemplateSection.START_LOCATION.value,
                    TemplateSection.TRANSPORT_PATTERN.value,
                ]

        source_ports = list(source.ports_of_call)
        source_extra = source.model_extra if isinstance(source.model_extra, dict) else {}
        source_origin = str(
            source_extra.get("origin")
            or source_extra.get("start_location")
            or ""
        ).strip()
        source_destination = str(source.destination or "").strip()
        preview_source = {
            "trip_id": source.trip_id,
            "name": source.name,
            "destination": source_destination,
            "start_date": source.start_date or "",
            "end_date": source.end_date or "",
            "trip_type": source.trip_type.value if source.trip_type else "",
            "travel_party": source.travel_party.value if source.travel_party else "",
            "transport_mode": source.transport_mode or "",
            "start_location": source_origin,
            "ports_of_call": source_ports,
        }
        exclusions = [
            "reservations and confirmation numbers",
            "booked, paid, cancelled, or declined reservation statuses",
            "prices and currencies",
            "flights, rental cars, hotels, and restaurant bookings",
            "cruise cabin and ship assignments",
            "calendar events",
            "old discovery place records",
        ]
        candidates = [
            "fresh hotels and restaurants",
            "fresh flights or rental cars",
            "fresh cruise and excursion candidates",
            "fresh discovery places for retained ports",
        ]
        return TripTemplatePreview(
            source=preview_source,
            copied_sections=sections,
            new_candidates=candidates,
            exclusions=exclusions,
            is_ready=True,
        )

    def create_trip_from_template(
        self,
        source_trip_id: str | TripTemplateRequest | dict[str, Any] | None = None,
        request: TripTemplateRequest | dict[str, Any] | None = None,
    ) -> Trip | None:
        """Create a new trip from reviewed reusable template fields."""
        if isinstance(source_trip_id, (TripTemplateRequest, dict)):
            if request is not None:
                return None
            request = source_trip_id
            source_id = ""
            if isinstance(request, TripTemplateRequest):
                source_id = request.source_trip_id
            elif isinstance(request, dict):
                source_id = str(request.get("source_trip_id") or "")
        else:
            source_id = str(source_trip_id or "")
            if isinstance(request, dict):
                request = TripTemplateRequest.from_dict(request)
            if request is None:
                request = TripTemplateRequest(source_trip_id=source_id)

        if not isinstance(request, TripTemplateRequest):
            request = TripTemplateRequest.from_dict(request)
        if not request.source_trip_id:
            request.source_trip_id = source_id
        if not request.source_trip_id:
            return None

        source = self._store.get_trip(request.source_trip_id)
        if source is None or source.status == TripStatus.CANCELLED.value:
            return None

        clean_name = " ".join(str(request.name or "").strip().split())
        if not clean_name:
            clean_name = f"{source.name} - new plan"

        valid_sections = {section.value for section in TemplateSection}
        sections: list[str] = []
        for item in request.template_sections:
            clean = str(item).strip().casefold()
            if clean not in valid_sections:
                return None
            if clean not in sections:
                sections.append(clean)
        if not sections:
            sections = [
                TemplateSection.TRAVEL_PREFERENCES.value,
                TemplateSection.START_LOCATION.value,
                TemplateSection.TRANSPORT_PATTERN.value,
            ]

        valid_actions = {
            "keep_liked",
            "alternatives",
            "stay_ship",
            "decide_later",
        }
        port_decisions: list[dict[str, Any]] = []
        for item in request.port_decisions:
            port = str(item.get("port") or "").strip()
            action = str(item.get("action") or "").strip().casefold()
            if not port or action not in valid_actions:
                return None
            port_decisions.append({
                "port": port,
                "action": action,
                "source_place_id": str(item.get("source_place_id") or ""),
                "source_place_name": str(item.get("source_place_name") or ""),
                "source_trip_id": source.trip_id,
            })

        target_status = str(request.status or "active").strip().casefold()
        if target_status not in {
            TripStatus.ACTIVE.value,
            TripStatus.PAUSED.value,
        }:
            target_status = TripStatus.ACTIVE.value

        trip_type = source.trip_type
        if request.trip_type:
            try:
                trip_type = TripType(str(request.trip_type).strip().casefold())
            except ValueError:
                trip_type = source.trip_type
        travel_party = source.travel_party
        if request.travel_party:
            try:
                travel_party = TravelParty(str(request.travel_party).strip().casefold())
            except ValueError:
                travel_party = source.travel_party
        transport_mode = request.transport_mode or source.transport_mode

        source_extra = source.model_extra if isinstance(source.model_extra, dict) else {}
        model_extra: dict[str, Any] = {
            "template_source": {
                "source_trip_id": source.trip_id,
                "source_name": source.name,
                "copied_at": datetime.now(timezone.utc).isoformat(),
                "template_sections": sections,
            },
            "created_from": "trip_template_ui",
            "template_port_decisions": port_decisions,
        }
        if TemplateSection.TRAVEL_PREFERENCES.value in sections:
            for key in (
                "preferences",
                "cuisine_preferences",
                "accommodation_preferences",
                "trip_pace",
            ):
                if key in source_extra and source_extra[key] not in (None, "", []):
                    model_extra[key] = source_extra[key]
        if (
            TemplateSection.START_LOCATION.value in sections
            or TemplateSection.TRANSPORT_PATTERN.value in sections
            or TemplateSection.ROUTE_PATTERN.value in sections
        ):
            for key in ("origin", "start_location", "return_route_pattern", "additional_info"):
                if key in source_extra and source_extra[key] not in (None, "", []):
                    model_extra[key] = source_extra[key]
        if request.start_location:
            model_extra["origin"] = str(request.start_location).strip()
            model_extra["start_location"] = str(request.start_location).strip()

        copied_ports = [
            str(port).strip()
            for port in request.ports_of_call
            if str(port).strip()
        ]
        if not copied_ports and TemplateSection.PORT_PATTERN.value in sections:
            copied_ports = list(source.ports_of_call)

        trip = Trip(
            trip_id=str(uuid.uuid4()),
            name=clean_name,
            trip_type=trip_type,
            travel_party=travel_party,
            destination=str(request.destination or "").strip() or None,
            start_date=str(request.start_date or "").strip() or None,
            end_date=str(request.end_date or "").strip() or None,
            transport_mode=str(transport_mode or "").strip() or None,
            itinerary_source=None,
            itinerary_raw=None,
            ports_of_call=copied_ports,
            excursions=[],
            bookings=[],
            reservations=[],
            discovery_places=[],
            packing_list_doc=None,
            road_trip_id=None,
            phase=VacationPhase.INITIAL_PLANNING.value,
            status=target_status,
            model_extra=model_extra,
        )
        self._store.save_trip(trip)
        self._store.set_selected_trip(trip.trip_id)
        self._trip = trip
        return trip

    def cancel_trip(self, trip_id: str | None = None) -> Trip | None:
        trip = self._store.get_trip(trip_id) if trip_id else self._load_active_trip()
        if trip is None:
            return None
        trip.status = TripStatus.CANCELLED.value
        trip.model_extra["cancelled_at"] = datetime.now(timezone.utc).isoformat()
        trip.model_extra["archived"] = True
        self._store.save_trip(trip)
        if self._store.get_selected_trip() and self._store.get_selected_trip().trip_id == trip.trip_id:
            self._store.clear_selected_trip()
        if self._trip and self._trip.trip_id == trip.trip_id:
            self._trip = self._store.get_active_trip()
        return trip

    def archive_trip(self, trip_id: str | None = None) -> Trip | None:
        trip = self._store.get_trip(trip_id) if trip_id else self._load_active_trip()
        if trip is None:
            return None
        trip.status = TripStatus.COMPLETED.value
        trip.phase = VacationPhase.POST_TRIP.value
        trip.model_extra["archived"] = True
        trip.model_extra["archived_at"] = datetime.now(timezone.utc).isoformat()
        trip.model_extra["post_trip_review_needed"] = False
        self._store.save_trip(trip)
        if self._store.get_selected_trip() and self._store.get_selected_trip().trip_id == trip.trip_id:
            self._store.clear_selected_trip()
        if self._trip and self._trip.trip_id == trip.trip_id:
            self._trip = self._store.get_active_trip()
        return trip

    def delete_trip(self, trip_id: str, *, confirmed: bool = False) -> bool:
        if not confirmed:
            return False
        if self._store.delete_trip(trip_id):
            if self._trip and self._trip.trip_id == trip_id:
                self._trip = self._store.get_active_trip()
            return True
        return False

    def get_reservation_rows(self) -> list[list[str]]:
        """Return UI-safe reservation rows for the Gradio panel."""
        trip = self._load_active_trip()
        if trip is None:
            return []
        reservations = self._store.list_reservations(trip.trip_id)
        trip.reservations = reservations
        rows: list[list[str]] = []
        for reservation in reservations:
            dates = reservation.start_at
            if reservation.end_at:
                dates = f"{dates} → {reservation.end_at}" if dates else reservation.end_at
            rows.append([
                reservation.reservation_id,
                reservation.reservation_type.value,
                reservation.name,
                reservation.provider,
                reservation.confirmation_number,
                dates,
                reservation.location,
                "confirmed" if reservation.confirmed else "needs review",
                reservation.status.value,
                reservation.source_name or reservation.source,
            ])
        return rows

    def get_reservation_options(self) -> list[tuple[str, str]]:
        """Return (label, reservation_id) choices for the review dropdown."""
        trip = self._load_active_trip()
        if trip is None:
            return []
        options: list[tuple[str, str]] = []
        for reservation in self._store.list_reservations(trip.trip_id):
            label = reservation.name or reservation.reservation_type.value
            if reservation.confirmation_number:
                label += f" — {reservation.confirmation_number}"
            status = "confirmed" if reservation.confirmed else "needs review"
            options.append((f"{label} ({status})", reservation.reservation_id))
        return options

    def get_reservation(self, reservation_id: str) -> dict[str, Any] | None:
        reservation = self._store.get_reservation(str(reservation_id or "").strip())
        return reservation.to_dict() if reservation is not None else None

    def capture_reservation_text(
        self,
        text: str,
        *,
        source: str = "manual",
        source_name: str = "",
        source_path: str = "",
    ) -> dict[str, Any] | None:
        """Parse and persist one unconfirmed reservation candidate."""
        trip = self._load_active_trip()
        if trip is None:
            return None
        reservation = self._extractor.parse_manual_reservation(
            trip,
            text,
            source=source,
        )
        if reservation is None:
            return None
        reservation.source_name = str(source_name or "")
        reservation.source_path = str(source_path or "")
        reservation = self._store.save_reservation(reservation)
        trip.reservations = self._store.list_reservations(trip.trip_id)
        pending = trip.model_extra.setdefault("pending_reservation_ids", [])
        if not isinstance(pending, list):
            pending = []
        if reservation.reservation_id not in pending:
            pending.append(reservation.reservation_id)
        trip.model_extra["pending_reservation_ids"] = pending
        self._store.save_trip(trip)
        return reservation.to_dict()

    def update_reservation(
        self,
        reservation_id: str,
        fields: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Edit an existing reservation without changing confirmation semantics."""
        reservation = self._store.get_reservation(str(reservation_id or "").strip())
        if reservation is None:
            return None

        if "reservation_type" in fields:
            try:
                reservation.reservation_type = ReservationType(
                    str(fields["reservation_type"] or "other")
                )
            except ValueError:
                pass
        for field_name in (
            "name", "provider", "confirmation_number", "start_at", "end_at",
            "location", "currency", "cancellation_deadline", "source_name",
            "source_path", "raw_text",
        ):
            if field_name in fields:
                setattr(reservation, field_name, str(fields[field_name] or "").strip())
        if "cost" in fields:
            try:
                reservation.cost = (
                    float(fields["cost"]) if str(fields["cost"]).strip() else None
                )
            except (TypeError, ValueError):
                reservation.cost = None

        return self._store.save_reservation(reservation).to_dict()

    def confirm_reservation(self, reservation_id: str) -> dict[str, Any] | None:
        reservation = self._store.confirm_reservation(
            str(reservation_id or "").strip(),
            status=ReservationStatus.BOOKED,
        )
        if reservation is None:
            return None
        trip = self._load_active_trip()
        if trip is not None:
            trip.reservations = self._store.list_reservations(trip.trip_id)
            pending = trip.model_extra.get("pending_reservation_ids")
            if isinstance(pending, list):
                trip.model_extra["pending_reservation_ids"] = [
                    item for item in pending
                    if item != reservation.reservation_id
                ]
            self._store.save_trip(trip)
        return reservation.to_dict()

    def discard_reservation(self, reservation_id: str) -> bool:
        reservation_id = str(reservation_id or "").strip()
        deleted = self._store.delete_reservation(reservation_id)
        trip = self._load_active_trip()
        if trip is not None:
            trip.reservations = self._store.list_reservations(trip.trip_id)
            pending = trip.model_extra.get("pending_reservation_ids")
            if isinstance(pending, list):
                trip.model_extra["pending_reservation_ids"] = [
                    item for item in pending if item != reservation_id
                ]
            self._store.save_trip(trip)
        return deleted

    def update_reservation_and_dependencies(
        self,
        reservation_id: str,
        fields: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Update a reservation and re-run code-owned dependency evaluation."""
        updated = self.update_reservation(reservation_id, fields)
        if updated is None:
            return None
        trip = self._load_active_trip()
        if trip is not None:
            changes = trip.model_extra.setdefault("reservation_changes", [])
            if not isinstance(changes, list):
                changes = []
            changes.append({
                "reservation_id": reservation_id,
                "fields": dict(fields),
            })
            trip.model_extra["reservation_changes"] = changes
            trip.reservations = self._store.list_reservations(trip.trip_id)
            self._store.save_trip(trip)
            result = self.evaluate_dependency_items()
            updated["dependency_result"] = result
        return updated

    def add_comparison_candidate(
        self,
        fields: dict[str, Any],
    ) -> dict[str, Any] | None:
        trip = self._load_active_trip()
        if trip is None:
            return None
        name = str(fields.get("name") or "").strip()
        if not name:
            return None

        def _optional_float(key: str) -> float | None:
            value = fields.get(key)
            if value in (None, ""):
                return None
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        import uuid
        candidate = ComparisonCandidate(
            candidate_id=str(uuid.uuid4())[:12],
            category=str(fields.get("category") or "other").strip(),
            name=name,
            provider=str(fields.get("provider") or "").strip(),
            price=_optional_float("price"),
            currency=str(fields.get("currency") or "").strip(),
            rating=_optional_float("rating"),
            review_source=str(fields.get("review_source") or "").strip(),
            review_url=str(fields.get("review_url") or "").strip(),
            source_url=str(fields.get("source_url") or "").strip(),
            detour_miles=_optional_float("detour_miles"),
            parking=str(fields.get("parking") or "").strip(),
            breakfast=str(fields.get("breakfast") or "").strip(),
            dinner_nearby=str(fields.get("dinner_nearby") or "").strip(),
            cancellation=str(fields.get("cancellation") or "").strip(),
            notes=str(fields.get("notes") or "").strip(),
            captured_at=utc_now_iso(),
        )
        candidates = trip.model_extra.setdefault("comparison_candidates", [])
        if not isinstance(candidates, list):
            candidates = []
        candidates.append(candidate.to_dict())
        trip.model_extra["comparison_candidates"] = candidates
        self._store.save_trip(trip)
        return candidate.to_dict()

    def get_comparison_rows(self) -> list[list[Any]]:
        trip = self._load_active_trip()
        if trip is None:
            return []
        priorities = trip.model_extra.get("comparison_priorities", [])
        if not isinstance(priorities, list):
            priorities = []
        candidates = []
        for item in trip.model_extra.get("comparison_candidates", []):
            if isinstance(item, dict):
                candidates.append(ComparisonCandidate.from_dict(item))
        ranked = rank_comparison_candidates(
            candidates,
            priorities=priorities,
        )
        rows: list[list[Any]] = []
        for rank, result in enumerate(ranked, start=1):
            item = result["candidate"]
            price = ""
            if item["price"] is not None:
                price = f"{item['currency']} {item['price']:g}" if item["currency"] else f"{item['price']:g}"
            rows.append([
                rank,
                item["candidate_id"],
                item["category"],
                item["name"],
                item["provider"],
                price,
                item["rating"] if item["rating"] is not None else "",
                item["detour_miles"] if item["detour_miles"] is not None else "",
                item["parking"],
                item["breakfast"],
                item["dinner_nearby"],
                item["cancellation"],
                result["score"],
            ])
        return rows

    def set_comparison_priorities(self, priorities: list[str]) -> None:
        trip = self._load_active_trip()
        if trip is None:
            return
        cleaned = [
            str(priority).strip()
            for priority in priorities
            if str(priority).strip()
        ]
        trip.model_extra["comparison_priorities"] = cleaned
        self._store.save_trip(trip)

    def remove_comparison_candidate(self, candidate_id: str) -> bool:
        trip = self._load_active_trip()
        if trip is None:
            return False
        candidates = trip.model_extra.get("comparison_candidates", [])
        if not isinstance(candidates, list):
            return False
        kept = [
            item for item in candidates
            if not (
                isinstance(item, dict)
                and str(item.get("candidate_id") or "") == str(candidate_id)
            )
        ]
        trip.model_extra["comparison_candidates"] = kept
        self._store.save_trip(trip)
        return len(kept) != len(candidates)

    def get_research_links(
        self,
        *,
        category: str,
        origin: str = "",
        destination: str = "",
    ) -> dict[str, str]:
        return build_research_links(
            category=category,
            origin=origin,
            destination=destination,
        )

    def get_comparison_html(self) -> str:
        trip = self._load_active_trip()
        if trip is None:
            return "<p>No active comparison.</p>"
        import html
        rows = self.get_comparison_rows()
        if not rows:
            return "<p>No candidates to compare yet.</p>"
        parts = ["<h3>Candidate comparison</h3><ol>"]
        for row in rows:
            rank, _, category, name, provider, price, rating, detour, parking, breakfast, dinner, cancellation, score = row
            links = ""
            source = next(
                (
                    item for item in trip.model_extra.get("comparison_candidates", [])
                    if isinstance(item, dict)
                    and str(item.get("candidate_id") or "") == str(row[1])
                ),
                {},
            )
            source_links = []
            if isinstance(source, dict) and source.get("source_url"):
                source_links.append(
                    f"<a href='{html.escape(str(source['source_url']), quote=True)}' "
                    "target='_blank' rel='noopener'>Source</a>"
                )
            if isinstance(source, dict) and source.get("review_url"):
                source_links.append(
                    f"<a href='{html.escape(str(source['review_url']), quote=True)}' "
                    "target='_blank' rel='noopener'>Reviews</a>"
                )
            if source_links:
                links = "<br>" + " · ".join(source_links)
            parts.append(
                f"<li><b>{name}</b>"
                f" — {category}"
                f"{' / ' + provider if provider else ''}"
                f"<br>Score: {score:g}"
                f"{' | Price: ' + price if price else ''}"
                f"{' | Rating: ' + str(rating) if rating != '' else ''}"
                f"{' | Detour: ' + str(detour) + ' mi' if detour != '' else ''}"
                f"{' | Parking: ' + str(parking) if parking else ''}"
                f"{' | Breakfast: ' + str(breakfast) if breakfast else ''}"
                f"{' | Dinner nearby: ' + str(dinner) if dinner else ''}"
                f"{' | Cancellation: ' + str(cancellation) if cancellation else ''}"
                f"{links}"
                "</li>"
            )
        parts.append("</ol>")
        return "".join(parts)

    def build_mixed_trip(
        self,
        *,
        airport_origin: str,
        airport_destination: str,
        port_destination: str,
        cruise_start_at: str,
        airport_return: str,
        cruise_end_at: str,
        airport_home_arrival: str,
        transfer_buffer_hours: float | None = None,
    ) -> dict[str, Any] | None:
        """Persist a generic mixed trip segment chain."""
        trip = self._load_active_trip()
        if trip is None:
            return None
        if transfer_buffer_hours is None:
            transfer_buffer_hours = max(
                self._config.flight_transfer_min_hours,
                min(
                    self._config.flight_transfer_max_hours,
                    0.75,
                ),
            )
        origin = str(
            trip.model_extra.get(DISCOVERY_KEY, {}).get("origin")
            or trip.model_extra.get("origin")
            or ""
        ).strip()
        home_destination = str(trip.destination or origin).strip()
        segments = build_mixed_trip_segments(
            origin=origin or airport_origin,
            airport_origin=airport_origin,
            airport_destination=airport_destination,
            port_destination=port_destination,
            cruise_start_at=cruise_start_at,
            airport_return=airport_return,
            home_destination=home_destination,
            cruise_end_at=cruise_end_at,
            airport_home_arrival=airport_home_arrival,
            transfer_buffer_hours=transfer_buffer_hours,
        )
        fit = validate_mixed_trip(segments)
        trip.model_extra["mixed_trip_segments"] = [
            segment.to_dict() for segment in segments
        ]
        trip.model_extra["mixed_trip_fit"] = fit.to_dict()
        trip.model_extra["flight_transfer_buffer_hours"] = transfer_buffer_hours
        self._store.save_trip(trip)
        return {
            "segments": [segment.to_dict() for segment in segments],
            "fit": fit.to_dict(),
        }

    def get_mixed_trip_segments(self) -> list[dict[str, Any]]:
        trip = self._load_active_trip()
        if trip is None:
            return []
        segments = trip.model_extra.get("mixed_trip_segments")
        return [item for item in segments if isinstance(item, dict)] \
            if isinstance(segments, list) else []

    def execute_mixed_trip_segments(
        self,
        *,
        skill_registry: Any,
    ) -> dict[str, Any] | None:
        """Run only specialist-owned plan actions for persisted segments."""
        trip = self._load_active_trip()
        if trip is None:
            return None
        segments = trip.model_extra.get("mixed_trip_segments")
        if not isinstance(segments, list):
            return None

        road_skill = (
            skill_registry.get("road_trip_planner")
            if skill_registry is not None
            else None
        )
        flight_skill = (
            skill_registry.get("flight_planner")
            if skill_registry is not None
            else None
        )
        transfer_hours = float(
            trip.model_extra.get("flight_transfer_buffer_hours")
            or self._config.flight_transfer_min_hours
        )

        previous_arrival: str = ""
        executed: list[dict[str, Any]] = []
        for raw in segments:
            if not isinstance(raw, dict):
                continue
            segment = dict(raw)
            kind = str(segment.get("kind") or "").casefold()
            specialist = str(segment.get("specialist") or "")
            result: dict[str, Any] | None = None

            if kind == "road" and road_skill is not None:
                segment_start = (
                    previous_arrival
                    or str(segment.get("start_at") or "")
                )
                if previous_arrival:
                    segment_start = transfer_start_from_arrival(
                        previous_arrival,
                        buffer_hours=transfer_hours,
                    )
                result = road_skill.execute(
                    action="plan",
                    origin=segment.get("origin") or "",
                    destination=segment.get("destination") or "",
                    travel_date=str(segment.get("start_at") or "")[:10],
                    start_at=segment_start[-5:] if "T" in segment_start else "",
                    max_driving_days=1,
                    via_points=[],
                )
            elif kind == "flight" and flight_skill is not None:
                departure_date = str(segment.get("start_at") or "")[:10]
                result = flight_skill.execute(
                    action="search",
                    origin=segment.get("origin") or "",
                    destination=segment.get("destination") or "",
                    departure_date=departure_date,
                )
            elif kind == "cruise":
                result = {
                    "success": True,
                    "output": "Cruise segment retained for user confirmation.",
                    "data": {
                        "origin": segment.get("origin"),
                        "destination": segment.get("destination"),
                        "start_at": segment.get("start_at"),
                        "deadline_at": segment.get("deadline_at"),
                        "transfer_buffer_hours": segment.get(
                            "transfer_buffer_hours"
                        ),
                    },
                }

            if result is None:
                segment["execution"] = {
                    "success": False,
                    "output": f"No {specialist or kind} specialist is available.",
                }
                executed.append(segment)
                continue
            segment["execution"] = result
            segment["plan"] = result.get("data") or {}
            arrival = (
                str(result.get("data", {}).get("arrival_at") or "")
                if isinstance(result.get("data"), dict)
                else ""
            )
            if arrival:
                previous_arrival = transfer_start_from_arrival(
                    arrival,
                    buffer_hours=segment.get("transfer_buffer_hours") or 0,
                )
            executed.append(segment)

        trip.model_extra["mixed_trip_segments"] = executed
        fit = validate_mixed_trip([
            TripSegment(
                segment_id=str(item.get("segment_id") or ""),
                kind=str(item.get("kind") or ""),
                origin=str(item.get("origin") or ""),
                destination=str(item.get("destination") or ""),
                start_at=str(item.get("start_at") or ""),
                deadline_at=str(item.get("deadline_at") or ""),
                transfer_buffer_hours=float(
                    item.get("transfer_buffer_hours") or 0
                ),
                specialist=str(item.get("specialist") or ""),
                plan=item.get("plan") or {},
            )
            for item in executed
        ])
        trip.model_extra["mixed_trip_fit"] = fit.to_dict()
        self._store.save_trip(trip)
        return {
            "segments": executed,
            "fit": fit.to_dict(),
        }

    def get_template_port_decisions(self, trip: Trip | None = None) -> list[dict[str, Any]]:
        """Return code-owned per-port choices for the active template trip."""
        target = trip or self._load_active_trip()
        if target is None:
            return []
        decisions = target.model_extra.get("template_port_decisions", [])
        if not isinstance(decisions, list):
            return []
        return [dict(item) for item in decisions if isinstance(item, dict)]

    def get_template_port_decision(
        self,
        location: str,
        trip: Trip | None = None,
    ) -> dict[str, Any] | None:
        location_key = str(location or "").strip().casefold()
        if not location_key:
            return None
        for decision in self.get_template_port_decisions(trip):
            port = str(decision.get("port") or "").strip().casefold()
            if port == location_key:
                return decision
        return None

    def discover_excursions(
        self,
        message: str,
        *,
        skill_registry: Any,
        llm_call: Callable[..., str] | None = None,
    ) -> OrchestratorResponse:
        """Discover sourced places and persist a human-controlled shortlist."""
        trip = self._load_active_trip()
        if trip is None:
            return OrchestratorResponse(
                message="Start or activate a vacation trip before discovering excursions.",
                needs_input=True,
            )

        from src.plugins.orchestrators.vacation.discovery_excursions import (
            apply_port_window_feasibility,
            filter_discovery_places,
            get_port_window,
            parse_discovery_request,
            places_from_search_results,
            resolve_place,
        )

        request = parse_discovery_request(
            message,
            destination=trip.destination or "",
            ports=trip.ports_of_call,
        )
        if llm_call is not None:
            try:
                parsed_response = llm_call(
                    parse_discovery_request_prompt(trip, message),
                    system="Extract excursion discovery fields. JSON only.",
                )
                parsed = self._extractor._parse_json(parsed_response)
                extracted = TripExtractor.parse_discovery_request(parsed)
                if extracted.get("location"):
                    request["location"] = str(extracted["location"])
                if extracted.get("category"):
                    request["category"] = str(extracted["category"])
                if extracted.get("limit"):
                    request["limit"] = int(extracted["limit"])
            except Exception:
                logger.debug("Discovery intent extraction failed; using code parser")
        location = request["location"] or trip.destination or "destination"
        template_decision = self.get_template_port_decision(location, trip)
        if template_decision and template_decision.get("action") == "stay_ship":
            return OrchestratorResponse(
                message=(
                    f"Keeping **{location}** as a ship day. "
                    "No excursion search or shortlist will be added."
                ),
                needs_input=True,
            )
        category = request["category"]
        query_parts = [f"Top {request['limit']}"]
        if category:
            query_parts.append(category)
        query_parts.append("places in")
        query_parts.append(location)
        query_parts.append("attractions landmarks")
        query = " ".join(query_parts)

        web_skill = skill_registry.get("web_search") if skill_registry else None
        if web_skill is None:
            return OrchestratorResponse(
                message=(
                    "Web search is unavailable, so I cannot verify a destination shortlist. "
                    "Paste a source URL or destination list and I can store it without inventing facts."
                ),
                needs_input=True,
            )
        try:
            response = web_skill.execute(query=query)
        except Exception as exc:
            logger.warning("Excursion discovery search failed: %s", exc)
            return OrchestratorResponse(
                message="The live search failed. No places were invented or added.",
                needs_input=True,
            )

        if getattr(response, "empty", True):
            return OrchestratorResponse(
                message=f"No verified web results were found for **{location}**.",
                needs_input=True,
            )

        excluded = trip.model_extra.get("discovery_excluded_categories", [])
        if not isinstance(excluded, list):
            excluded = []
        excluded_names: list[str] = []
        if template_decision and template_decision.get("action") == "alternatives":
            source_name = str(template_decision.get("source_place_name") or "").strip()
            if source_name:
                excluded_names.append(source_name)
        places = places_from_search_results(
            trip_id=trip.trip_id,
            location_key=location.casefold(),
            category=category or "other",
            results=response.results,
            limit=request["limit"],
        )
        if template_decision and template_decision.get("action") == "keep_liked":
            liked_name = str(template_decision.get("source_place_name") or "").strip().casefold()
            if liked_name:
                places.sort(
                    key=lambda place: (
                        0 if place.name.casefold() == liked_name else 1,
                        place.rank,
                    )
                )
                for rank, place in enumerate(places, start=1):
                    place.rank = rank
                    if place.name.casefold() == liked_name:
                        place.model_extra["template_source"] = {
                            "source_trip_id": template_decision.get("source_trip_id"),
                            "source_place_id": template_decision.get("source_place_id"),
                            "source_place_name": template_decision.get("source_place_name"),
                            "decision": "keep_liked",
                        }

        try:
            geocoder = self._geocoding()
        except Exception:
            geocoder = None
        origin_lat: float | None = None
        origin_lon: float | None = None
        if geocoder is not None:
            try:
                origin = geocoder.resolve(location)
                origin_lat = float(origin.lat)
                origin_lon = float(origin.lon)
            except Exception:
                origin_lat = None
                origin_lon = None
        try:
            routing = self._routing()
        except Exception:
            routing = None
        port_window = get_port_window(trip, location)
        for place in places:
            place = resolve_place(place, geocoder)
            apply_port_window_feasibility(
                place,
                window=port_window,
                origin_lat=origin_lat,
                origin_lon=origin_lon,
                routing_service=routing,
            )
            self._store.save_discovery_place(place)
            trip.discovery_places.append(place)
        trip.discovery_places = filter_discovery_places(
            trip.discovery_places,
            excluded_categories=excluded,
            excluded_names=excluded_names,
        )
        self._store.save_trip(trip)
        return OrchestratorResponse(
            message=self._render_discovery_list(trip, location),
            needs_input=True,
        )

    def set_discovery_status(
        self,
        place_id: str,
        status: ExcursionStatus,
        *,
        reason: str = "",
    ) -> DiscoveryPlace | None:
        place = self._store.set_discovery_place_status(
            place_id,
            status,
            reason=reason,
        )
        trip = self._load_active_trip()
        if place is not None and trip is not None:
            trip.discovery_places = self._store.list_discovery_places(trip.trip_id)
            self._store.save_trip(trip)
        return place

    def discard_discovery_category(
        self,
        category: str,
        *,
        reason: str = "",
    ) -> int:
        trip = self._load_active_trip()
        if trip is None:
            return 0
        category_key = str(category or "").strip().casefold()
        if not category_key:
            return 0
        excluded = trip.model_extra.setdefault("discovery_excluded_categories", [])
        if not isinstance(excluded, list):
            excluded = []
            trip.model_extra["discovery_excluded_categories"] = excluded
        if category_key not in excluded:
            excluded.append(category_key)
        count = 0
        for place in self._store.list_discovery_places(trip.trip_id):
            if place.category.casefold() == category_key:
                self.set_discovery_status(
                    place.place_id,
                    ExcursionStatus.DISCARDED,
                    reason=reason,
                )
                count += 1
        trip.discovery_places = self._store.list_discovery_places(trip.trip_id)
        self._store.save_trip(trip)
        return count

    def reinstate_discovery_place(self, place_id: str) -> DiscoveryPlace | None:
        return self.set_discovery_status(
            place_id,
            ExcursionStatus.INTERESTED,
            reason="Reinstated by user",
        )

    def _is_discovery_request(self, message: str) -> bool:
        lowered = str(message or "").casefold()
        return bool(
            re.search(r"\btop\s+\d+\b", lowered)
            or re.search(r"\b(top|best)\s+(?:beaches|forts|historic|landmarks|museums|nature|scenic)\b", lowered)
            or re.search(r"\bwhat\s+(?:beaches|forts|historic|landmarks|places|things)\b", lowered)
            or re.search(r"\b(show|find|list)\s+(?:me\s+)?(?:top\s+)?(?:beaches|forts|historic|landmarks|attractions)\b", lowered)
            or re.search(r"\bi\s+(?:really\s+)?like\s+(?:beaches|forts|historic|landmarks)\b", lowered)
            or re.search(r"\bwhat\s+(?:is|are)\s+(?:good|worth|recommended)\b.*\b(?:beaches?|forts?|historic|landmarks?|attractions?)\b", lowered)
        )

    def _maybe_handle_discovery_status(
        self,
        message: str,
        skill_registry: Any,
    ) -> OrchestratorResponse | None:
        lowered = str(message or "").strip().casefold()
        trip = self._load_active_trip()
        if trip is None:
            return None

        category_match = re.match(
            r"^(keep|discard|ignore|remove)\s+(beaches?|coasts?|forts?|historic(?:al)?\s+(?:landmarks?|buildings?|sites?)|museums?|nature|parks?|viewpoints?)(?:\s+from\s+(?:the\s+)?(?:list|shortlist))?$",
            lowered,
        )
        if category_match:
            action = category_match.group(1)
            category_text = category_match.group(2)
            category = {
                "beach": "beach",
                "beaches": "beach",
                "coast": "beach",
                "coasts": "beach",
                "fort": "fort",
                "forts": "fort",
                "museum": "museum",
                "museums": "museum",
                "nature": "nature",
                "parks": "nature",
                "viewpoint": "viewpoint",
                "viewpoints": "viewpoint",
            }.get(category_text, "historic" if "historic" in category_text else category_text)
            if action in {"discard", "ignore", "remove"}:
                count = self.discard_discovery_category(
                    category,
                    reason=str(message).strip(),
                )
                return OrchestratorResponse(
                    message=(
                        f"Discarded {count} {category} candidate(s). "
                        "They will stay out of this trip's shortlist."
                    ),
                    needs_input=True,
                )
            if action == "keep":
                excluded = trip.model_extra.get("discovery_excluded_categories", [])
                if isinstance(excluded, list) and category in excluded:
                    excluded.remove(category)
                    trip.model_extra["discovery_excluded_categories"] = excluded
                    self._store.save_trip(trip)

        direct = re.match(
            r"^(keep|discard|reinstate)\s+(.+)$",
            lowered,
        )
        if not direct:
            return None
        action, name_fragment = direct.groups()
        name_fragment = name_fragment.strip().rstrip(".")
        places = self._store.list_discovery_places(trip.trip_id)
        match = next(
            (
                place for place in places
                if name_fragment in place.name.casefold()
                or place.name.casefold() in name_fragment
            ),
            None,
        )
        if match is None:
            return OrchestratorResponse(
                message=f"I could not match **{name_fragment}** in the saved shortlist.",
                needs_input=True,
            )
        if action == "keep":
            updated = self.set_discovery_status(
                match.place_id,
                ExcursionStatus.KEPT,
                reason=str(message).strip(),
            )
        elif action == "reinstate":
            updated = self.reinstate_discovery_place(match.place_id)
        else:
            updated = self.set_discovery_status(
                match.place_id,
                ExcursionStatus.DISCARDED,
                reason=str(message).strip(),
            )
        if updated is None:
            return None
        return OrchestratorResponse(
            message=(
                f"Updated **{updated.name}** to "
                f"{updated.status.value.replace('_', ' ')}."
            ),
            needs_input=True,
        )

    def _render_discovery_list(self, trip: Trip, location: str) -> str:
        places = [
            place
            for place in self._store.list_discovery_places(trip.trip_id)
            if str(place.name or "").strip()
            and (place.source_urls or place.source_names)
        ]
        kept = [
            place for place in places
            if place.status == ExcursionStatus.KEPT
        ]
        active = [
            place for place in places
            if place.status != ExcursionStatus.DISCARDED
        ]
        if not active:
            return f"No active excursion shortlist remains for **{location}**."
        lines = [f"## Excursion discovery — {location}", ""]
        lines.append(
            "These are source-based discovery candidates, not confirmed offers."
        )
        for place in active[:25]:
            status = place.status.value.replace("_", " ")
            coordinate = (
                f" | map: {place.lat:.4f}, {place.lon:.4f}"
                if place.lat is not None and place.lon is not None
                else " | map: unresolved"
            )
            sources = ", ".join(place.source_names) or "web search"
            feasibility = place.model_extra.get("port_feasibility")
            feasibility_text = ""
            if isinstance(feasibility, dict):
                travel_minutes = feasibility.get("travel_minutes")
                distance_miles = feasibility.get("distance_miles")
                feasible = feasibility.get("feasible")
                if isinstance(travel_minutes, (int, float)):
                    feasibility_text = f" | travel: {travel_minutes:g} min"
                if isinstance(distance_miles, (int, float)):
                    feasibility_text += f" | distance: {distance_miles:g} mi"
                if feasible is True:
                    feasibility_text += " | port window: feasible"
                elif feasible is False:
                    feasibility_text += " | port window: outside return time"
                elif feasibility.get("status") == "unavailable":
                    feasibility_text += " | port window: unavailable"
                if not feasibility.get("reason") and not travel_minutes:
                    feasibility_text += " | uncertainty: live travel unavailable"
            lines.append(
                f"{place.rank}. **{place.name}** — {place.category or 'other'} — {status}{coordinate}\n"
                f"   Source: {sources}{feasibility_text}"
            )
            if place.source_urls:
                lines.append(f"   Link: {place.source_urls[0]}")
        if kept:
            lines.append("")
            lines.append(f"Kept: {len(kept)}")
        lines.append("")
        lines.append(
            "Reply with `keep <name>`, `discard <name>`, "
            "`discard beaches`, or `reinstate <name>`."
        )
        return "\n".join(lines)

    def get_overview_html(self) -> str:
        trip = self._load_active_trip()
        if trip is None:
            return "<p>No active vacation trip.</p>"
        name = str(trip.name or "Vacation").replace("<", "&lt;").replace(">", "&gt;")
        destination = str(trip.destination or "Not set").replace("<", "&lt;").replace(">", "&gt;")
        dates = trip.start_date or "Start not set"
        if trip.end_date:
            dates += f" → {trip.end_date}"
        party = trip.travel_party.value if trip.travel_party else "Not set"
        transport = trip.transport_mode or "Not set"
        reservations = self._store.list_reservations(trip.trip_id)
        confirmed = sum(1 for item in reservations if item.confirmed)
        mixed_fit = trip.model_extra.get("mixed_trip_fit")
        mixed_line = ""
        if isinstance(mixed_fit, dict):
            mixed_line = (
                f"<p><b>Mixed-trip segments:</b> "
                f"{mixed_fit.get('segment_count', 0)} | "
                f"{mixed_fit.get('total_buffer_hours', 0):g}h transfer buffer</p>"
            )
        return (
            "<div class='vacation-overview'>"
            f"<h3>{name}</h3>"
            f"<p><b>Destination:</b> {destination}</p>"
            f"<p><b>Dates:</b> {dates}</p>"
            f"<p><b>Party:</b> {party}</p>"
            f"<p><b>Transport:</b> {transport}</p>"
            f"<p><b>Lifecycle:</b> {trip.phase.replace('_', ' ').title()}</p>"
            f"<p><b>Reservations:</b> {confirmed} confirmed / "
            f"{len(reservations)} total</p>"
            f"{mixed_line}"
            "</div>"
        )

    def get_map_payload(self) -> dict[str, Any]:
        """Return code-owned map nodes and route legs for Gradio/Leaflet."""
        trip = self._load_active_trip()
        if trip is None:
            return {"center": [43.6532, -79.3832], "zoom": 5, "nodes": [], "legs": []}

        nodes: list[dict[str, Any]] = []
        legs: list[dict[str, Any]] = []

        origin = str(
            trip.model_extra.get(DISCOVERY_KEY, {}).get("origin")
            or ""
        ).strip()
        resolved_origin = None
        if origin:
            try:
                resolved_origin = self._geocoding().resolve(origin)
            except Exception:
                resolved_origin = None
        if origin:
            nodes.append({
                "label": origin,
                "kind": "origin",
                "lat": (
                    float(resolved_origin.lat)
                    if resolved_origin is not None
                    else None
                ),
                "lon": (
                    float(resolved_origin.lon)
                    if resolved_origin is not None
                    else None
                ),
            })

        selected = trip.model_extra.get("road_trip_candidate_selected")
        if isinstance(selected, dict):
            lat = selected.get("destination_lat")
            lon = selected.get("destination_lon")
            if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
                nodes.append({
                    "label": str(selected.get("destination") or "Destination"),
                    "kind": "destination",
                    "lat": float(lat),
                    "lon": float(lon),
                })

        starting_location = ""
        if trip.ports_of_call:
            starting_location = str(trip.ports_of_call[0])
        elif trip.destination:
            starting_location = str(trip.destination)
        if starting_location:
            try:
                start_place = self._geocoding().resolve(starting_location)
                start_coords = [float(start_place.lat), float(start_place.lon)]
            except Exception:
                start_coords = None
            nodes.append({
                "label": starting_location,
                "kind": "start",
                "lat": start_coords[0] if start_coords else None,
                "lon": start_coords[1] if start_coords else None,
            })

        discovery_nodes: list[dict[str, Any]] = []
        for place in trip.discovery_places:
            if place.status == ExcursionStatus.DISCARDED:
                continue
            if not str(place.name or "").strip():
                continue
            if not (place.source_urls or place.source_names):
                continue
            discovery_nodes.append({
                "place_id": place.place_id,
                "label": place.name,
                "kind": f"excursion_{place.status.value}",
                "category": place.category,
                "rank": place.rank,
                "lat": place.lat,
                "lon": place.lon,
                "location": place.location_text,
                "source_urls": list(place.source_urls),
            })
        nodes.extend(discovery_nodes)

        for segment in trip.model_extra.get("road_trip_segments", []) or []:
            if not isinstance(segment, dict):
                continue
            leg_origin = str(segment.get("origin") or "")
            leg_destination = str(segment.get("destination") or "")
            leg_origin_coords = None
            leg_destination_coords = None
            for label, is_origin in (
                (leg_origin, True),
                (leg_destination, False),
            ):
                if not label:
                    continue
                try:
                    place = self._geocoding().resolve(label)
                    coords = [float(place.lat), float(place.lon)]
                except Exception:
                    coords = None
                if is_origin:
                    leg_origin_coords = coords
                else:
                    leg_destination_coords = coords
            legs.append({
                "side": str(segment.get("side") or ""),
                "origin": leg_origin,
                "destination": leg_destination,
                "origin_coords": leg_origin_coords,
                "destination_coords": leg_destination_coords,
                "travel_date": str(segment.get("travel_date") or ""),
                "start_at": str(segment.get("start_at") or ""),
            })

        for reservation in self._store.list_reservations(trip.trip_id):
            if reservation.location:
                reservation_coords = None
                try:
                    place = self._geocoding().resolve(reservation.location)
                    reservation_coords = [float(place.lat), float(place.lon)]
                except Exception:
                    reservation_coords = None
                nodes.append({
                    "label": reservation.name or reservation.reservation_type.value,
                    "kind": reservation.reservation_type.value,
                    "location": reservation.location,
                    "lat": reservation_coords[0] if reservation_coords else None,
                    "lon": reservation_coords[1] if reservation_coords else None,
                    "reservation_id": reservation.reservation_id,
                })

        coordinate_nodes = [
            node for node in nodes
            if isinstance(node.get("lat"), (int, float))
            and isinstance(node.get("lon"), (int, float))
        ]
        if coordinate_nodes:
            center_lat = sum(float(node["lat"]) for node in coordinate_nodes) / len(coordinate_nodes)
            center_lon = sum(float(node["lon"]) for node in coordinate_nodes) / len(coordinate_nodes)
            center = [center_lat, center_lon]
            has_discovery = any(
                str(node.get("kind") or "").startswith("excursion_")
                for node in coordinate_nodes
            )
            zoom = 12 if has_discovery and len(coordinate_nodes) == 1 else 10
            if not has_discovery:
                zoom = 5
        else:
            center = [43.6532, -79.3832]
            zoom = 5
        return {
            "center": center,
            "zoom": zoom,
            "nodes": nodes,
            "legs": legs,
            "discarded_count": sum(
                place.status == ExcursionStatus.DISCARDED
                for place in trip.discovery_places
            ),
        }

    def get_map_html(self) -> str:
        """Render a safe Leaflet/OpenStreetMap HTML surface."""
        payload = self.get_map_payload()
        import html
        import json
        nodes_json = html.escape(json.dumps(payload["nodes"], ensure_ascii=False), quote=True)
        legs_json = html.escape(json.dumps(payload["legs"], ensure_ascii=False), quote=True)
        return (
            "<div id='vacation-map'"
            f" data-center='{html.escape(json.dumps(payload['center']), quote=True)}'"
            f" data-zoom='{payload['zoom']}'"
            f" data-nodes='{nodes_json}'"
            f" data-legs='{legs_json}'"
            " style='height:420px;border-radius:12px;overflow:hidden'>"
            "<p style='padding:1rem'>Loading map…</p></div>"
        )

    def get_discovery_options(self) -> tuple[list[str], dict[str, str]]:
        trip = self._load_active_trip()
        if trip is None:
            return [], {}
        choices: list[str] = []
        choice_map: dict[str, str] = {}
        places = self._store.list_discovery_places(trip.trip_id)
        for place in places:
            label = (
                f"{place.rank}. {place.name} "
                f"({place.status.value.replace('_', ' ')})"
            )
            choices.append(label)
            choice_map[label] = place.place_id
        return choices, choice_map

    def get_discovery_html(self) -> str:
        trip = self._load_active_trip()
        if trip is None:
            return "<p>No active excursion discovery.</p>"
        import html

        template_decisions = self.get_template_port_decisions(trip)
        template_html = ""
        if template_decisions:
            labels = {
                "keep_liked": "Keep liked place",
                "alternatives": "Find alternatives",
                "stay_ship": "Stay on ship",
                "decide_later": "Decide later",
            }
            rows = []
            for decision in template_decisions:
                port = html.escape(str(decision.get("port") or ""))
                action = labels.get(
                    str(decision.get("action") or ""),
                    str(decision.get("action") or "Decide later"),
                )
                rows.append(
                    f"<li><b>{port}</b>: {html.escape(action)}</li>"
                )
            template_html = (
                "<p><b>Template port decisions</b></p><ul>"
                + "".join(rows)
                + "</ul>"
            )

        places = [
            place
            for place in self._store.list_discovery_places(trip.trip_id)
            if str(place.name or "").strip()
            and (place.source_urls or place.source_names)
        ]
        if not places:
            return (
                template_html +
                "<p>No excursion shortlist yet.</p>"
                "<p>Ask for “Top 10 beaches in Aruba” or "
                "“Top forts and historic landmarks in Saint Martin”.</p>"
            )
        rows: list[str] = []
        for place in places:
            status = place.status.value.replace("_", " ")
            category = html.escape(place.category or "other")
            name = html.escape(place.name)
            reason = html.escape(place.user_reason)
            source = ", ".join(html.escape(item) for item in place.source_names)
            source_links = "".join(
                f"<a href='{html.escape(url, quote=True)}' target='_blank'>Source</a>"
                for url in place.source_urls[:2]
            )
            coordinate = (
                f"{place.lat:.4f}, {place.lon:.4f}"
                if place.lat is not None and place.lon is not None
                else "unresolved"
            )
            rows.append(
                "<tr>"
                f"<td>{place.rank}</td>"
                f"<td><b>{name}</b><br><small>{category}</small></td>"
                f"<td>{html.escape(status.title())}</td>"
                f"<td>{html.escape(coordinate)}</td>"
                f"<td>{html.escape(source or 'web search')} {source_links}</td>"
                f"<td>{reason}</td>"
                "</tr>"
            )
        kept = sum(place.status == ExcursionStatus.KEPT for place in places)
        discarded = sum(place.status == ExcursionStatus.DISCARDED for place in places)
        return (
            "<div>"
            f"{template_html}"
            f"<p><b>Kept:</b> {kept} &nbsp; <b>Discarded:</b> {discarded}</p>"
            "<table style='width:100%;border-collapse:collapse'>"
            "<thead><tr>"
            "<th>Rank</th><th>Place</th><th>Status</th>"
            "<th>Coordinates</th><th>Sources</th><th>User reason</th>"
            "</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></div>"
        )

    def get_itinerary_html(self) -> str:
        trip = self._load_active_trip()
        if trip is None:
            return "<p>No active vacation itinerary.</p>"
        mixed = trip.model_extra.get("mixed_trip_segments")
        if isinstance(mixed, list) and mixed:
            parts = ["<h3>Mixed-trip segments</h3><ol>"]
            for segment in mixed:
                if not isinstance(segment, dict):
                    continue
                kind = str(segment.get("kind") or "segment").title()
                origin = str(segment.get("origin") or "")
                destination = str(segment.get("destination") or "")
                start = str(segment.get("start_at") or "")
                deadline = str(segment.get("deadline_at") or "")
                specialist = str(segment.get("specialist") or "")
                details = f"<br><small>{kind}"
                if start:
                    details += f" · starts {start}"
                if deadline:
                    details += f" · deadline {deadline}"
                if specialist:
                    details += f" · specialist {specialist}"
                details += "</small>"
                parts.append(
                    f"<li><b>{origin} → {destination}</b>{details}</li>"
                )
            parts.append("</ol>")
            fit = trip.model_extra.get("mixed_trip_fit")
            if isinstance(fit, dict):
                parts.append(
                    "<p><b>Transfer buffer:</b> "
                    f"{fit.get('total_buffer_hours', 0):g} hours "
                    f"({fit.get('segment_count', 0)} segments).</p>"
                )
            return "".join(parts)
        segments = trip.model_extra.get("road_trip_segments")
        if not isinstance(segments, list) or not segments:
            parts = ["<h3>Itinerary</h3>"]
            if trip.ports_of_call:
                parts.append("<ul>")
                for port in trip.ports_of_call:
                    parts.append(
                        f"<li>{str(port).replace('<', '&lt;').replace('>', '&gt;')}</li>"
                    )
                parts.append("</ul>")
            else:
                parts.append("<p>No itinerary or road-trip segments yet.</p>")
            return "".join(parts)

        parts = ["<h3>Measured road-trip segments</h3><ol>"]
        for segment in segments:
            side = str(segment.get("side") or "segment").title()
            origin = str(segment.get("origin") or "").replace("<", "&lt;").replace(">", "&gt;")
            destination = str(segment.get("destination") or "").replace("<", "&lt;").replace(">", "&gt;")
            date = str(segment.get("travel_date") or "TBD")
            start = str(segment.get("start_at") or "")
            clock = f" at {start}" if start else ""
            parts.append(
                f"<li><b>{side}:</b> {origin} → {destination}"
                f"<br><small>{date}{clock}</small></li>"
            )
        parts.append("</ol>")
        return "".join(parts)

    def get_checklist_html(self) -> str:
        trip = self._load_active_trip()
        if trip is None:
            return "<p>No active vacation checklist.</p>"
        reservations = self._store.list_reservations(trip.trip_id)
        result = evaluate_dependencies(
            trip,
            reservations,
            now_iso=datetime.now(timezone.utc).isoformat(),
            early_flight_hour=self._config.early_flight_hour,
            airport_drive_threshold_hours=self._config.airport_drive_threshold_hours,
            long_trip_days=self._config.long_trip_days,
            cancellation_todo_days=self._config.cancellation_todo_days,
            document_check_threshold_days=self._config.document_check_threshold_days,
        )
        trip.model_extra["dependency_items"] = [
            item.to_dict() for item in result.items
        ]
        trip.model_extra["reservation_conflicts"] = [
            conflict.to_dict() for conflict in result.conflicts
        ]
        self._store.save_trip(trip)
        parts = ["<h3>Vacation checklist</h3><ul>"]
        if not result.items:
            parts.append("<li>No dependency open items found.</li>")
        for item in result.items:
            status = "Open" if item.status == "open" else item.status.title()
            parts.append(
                f"<li><b>{status}: {item.title}</b>"
                f"<br>{item.description}</li>"
            )
        parts.append("</ul>")
        return "".join(parts)

    def evaluate_dependency_items(self) -> dict[str, Any]:
        trip = self._load_active_trip()
        if trip is None:
            return {"items": [], "conflicts": [], "blocking": []}
        reservations = self._store.list_reservations(trip.trip_id)
        from src.clock import now_iso as clock_now_iso
        result = evaluate_dependencies(
            trip,
            reservations,
            now_iso=clock_now_iso(),
            early_flight_hour=self._config.early_flight_hour,
            airport_drive_threshold_hours=self._config.airport_drive_threshold_hours,
            long_trip_days=self._config.long_trip_days,
            cancellation_todo_days=self._config.cancellation_todo_days,
            document_check_threshold_days=self._config.document_check_threshold_days,
        )
        trip.model_extra["dependency_items"] = [
            item.to_dict() for item in result.items
        ]
        trip.model_extra["reservation_conflicts"] = [
            conflict.to_dict() for conflict in result.conflicts
        ]
        self._store.save_trip(trip)
        return {
            "items": [item.to_dict() for item in result.items],
            "conflicts": [conflict.to_dict() for conflict in result.conflicts],
            "blocking": [item.to_dict() for item in result.blocking_items],
        }

    def mark_dependency_not_needed(self, rule_id: str) -> list[str]:
        trip = self._load_active_trip()
        if trip is None:
            return []
        rule_id = str(rule_id or "").strip()
        if not rule_id:
            return []
        not_needed = trip.model_extra.setdefault(
            "dependency_not_needed",
            [],
        )
        if not isinstance(not_needed, list):
            not_needed = []
        if rule_id not in not_needed:
            not_needed.append(rule_id)
        trip.model_extra["dependency_not_needed"] = not_needed
        self._store.save_trip(trip)
        return not_needed

    def _maybe_mark_dependency_not_needed(
        self,
        message: str,
    ) -> OrchestratorResponse | None:
        """Record an explicit 'not needed' answer for an open dependency."""
        lowered = str(message or "").strip().casefold()
        if not re.search(r"\b(?:not needed|not necessary|we don't need|no need)\b", lowered):
            return None
        dependency = self.evaluate_dependency_items()
        matched: list[str] = []
        for item in dependency["blocking"]:
            rule_id = str(item["rule_id"])
            title = str(item["title"]).casefold()
            rule_terms = rule_id.replace("_", " ").casefold()
            if (
                rule_terms in lowered
                or any(term in lowered and term in title for term in (
                    "hotel", "cruise", "flight", "parking", "transfer",
                    "rental", "insurance", "document", "lodging",
                ))
            ):
                self.mark_dependency_not_needed(rule_id)
                matched.append(item["title"])
        if not matched:
            return None
        return OrchestratorResponse(
            message="Marked not needed: " + ", ".join(matched) + ".",
            needs_input=False,
        )

    def _routing(self) -> Any:
        if self._routing_service is None:
            from src.config import AppConfig
            from src.llm.routing import get_service
            self._routing_service = get_service(AppConfig.from_file().routing)
        return self._routing_service

    def _geocoding(self) -> Any:
        if self._geocoding_service is None:
            from src.config import AppConfig
            from src.llm.geocoding import get_service
            self._geocoding_service = get_service(AppConfig.from_file().geocoding)
        return self._geocoding_service

    def _maybe_handle_stay(
        self,
        message: str,
        road_trip_skill: Any,
        trip: Trip,
    ) -> OrchestratorResponse | None:
        """Answer an overnight question, or offer one.

        Returns ``None`` when the message is not about sleeping anywhere, so
        the caller falls through to its normal planning path.  Otherwise
        returns the response to send — with ``needs_choice`` attached when a
        list of options is being offered.

        Three cases, in order:

        1. The skill already has a question out and the user is answering it
           (``_pending_choice`` set, and the message looks like an answer).
        2. The user asks where to stay and nothing is pending — make an offer.
        3. Anything else — not our business.
        """
        text = str(message or "").strip()
        if not text:
            return None

        asks_about_stay = self._asks_about_stay(text)
        skill_pending = getattr(road_trip_skill, "_pending_choice", None)
        stay_pending = bool(skill_pending and skill_pending.get("kind") == "overnight")

        # 1. Answering: there is a question outstanding and this looks like a
        #    reply to it.
        #
        #    ⚠️ This is checked **before** the "are they asking?" test, and it
        #    must stay that way. A reply very often contains a stay word — the
        #    traveller picked "Fairfield Inn", so their answer literally
        #    contains "Inn". Testing for a question first routed every such
        #    answer back into a fresh proposal, so the choice was silently
        #    ignored and the picker never closed.
        if stay_pending and (
            not self._is_fresh_stay_question(text)
            and self._looks_like_an_answer(text)
        ):
            result = road_trip_skill.execute(action="choose_stay", choice=text)
            self._pending_choice = None
            if result.get("success"):
                return OrchestratorResponse(
                    message=str(result.get("output") or ""),
                    actions_taken=[f"Booked overnight: {self._stop_label(road_trip_skill)}"],
                    needs_input=True,
                )
            # The answer was not usable — put the question back so the user
            # can try again rather than losing the list.
            self._pending_choice = dict(skill_pending)
            return OrchestratorResponse(
                message=str(result.get("output") or "I didn't catch that."),
                needs_input=True,
                needs_choice=dict(skill_pending),
            )

        # 2. Asking where to stay.  Re-offers when the traveller asks again
        #    while an offer is already out ("actually, what about night 3?").
        if asks_about_stay and (not stay_pending or self._is_fresh_stay_question(text)):
            result = road_trip_skill.execute(action="suggest_stay")
            request = result.get("needs_choice")
            if request:
                self._pending_choice = dict(request)
                return OrchestratorResponse(
                    message=str(result.get("output") or ""),
                    needs_input=True,
                    needs_choice=dict(request),
                )
            # Nothing near that day.  Say so plainly rather than inventing a
            # hotel; the skill's own wording explains why.
            return OrchestratorResponse(
                message=str(result.get("output") or "I have no suggestion for that night."),
                needs_input=True,
            )

        return None

    @staticmethod
    def _meal_alternative_request(
        text: str, *, default_meal: str = "",
    ) -> dict[str, Any] | None:
        """Extract a meal and optional day/date from an alternatives request."""
        import re

        lowered = str(text or "").casefold()
        meal_match = re.search(r"\b(breakfast|lunch|dinner|snack)\b", lowered)
        asks_alternative = re.search(
            r"\b(what else|something else|another|different|alternative|other options|more options)\b",
            lowered,
        )
        if (not meal_match and not default_meal) or not asks_alternative:
            return None

        params: dict[str, Any] = {
            "meal": meal_match.group(1) if meal_match else default_meal,
        }
        ordinal_days = {
            "first": 1, "second": 2, "third": 3, "fourth": 4,
            "fifth": 5, "sixth": 6,
        }
        day_match = re.search(
            r"\b(?:day\s+|on(?:\s+the)?\s+)(first|second|third|fourth|fifth|sixth|\d+|\d+(?:st|nd|rd|th))\b",
            lowered,
        )
        if day_match:
            token = day_match.group(1)
            if token in ordinal_days:
                params["day"] = ordinal_days[token]
            else:
                params["day"] = int(re.match(r"\d+", token).group())

        month_days = {
            "jan": 1, "january": 1, "feb": 2, "february": 2,
            "mar": 3, "march": 3, "apr": 4, "april": 4,
            "may": 5, "jun": 6, "june": 6, "jul": 7,
            "july": 7, "aug": 8, "august": 8, "sep": 9,
            "sept": 9, "september": 9, "oct": 10, "october": 10,
            "nov": 11, "november": 11, "dec": 12, "december": 12,
        }
        date_match = re.search(
            r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(\d{1,2})\b",
            lowered,
        )
        if date_match:
            params["day_date_month_day"] = (
                month_days[date_match.group(1)], int(date_match.group(2))
            )
        return params

    def _maybe_handle_meal_venues(
        self, message: str, road_trip_skill: Any,
    ) -> OrchestratorResponse | None:
        """Offer meal alternatives or resolve a typed answer to that offer."""
        text = str(message or "").strip()
        if not text:
            return None
        pending = getattr(road_trip_skill, "_pending_choice", None)
        pending_meal = (
            str(pending.get("meal") or "")
            if pending and pending.get("kind") == "meal_venue" else ""
        )
        params = self._meal_alternative_request(text, default_meal=pending_meal)
        if params is not None and pending_meal and "day" not in params:
            params["day"] = int(pending.get("day_index", 0)) + 1
        if pending and pending.get("kind") == "meal_venue" and not params:
            if self._looks_like_an_answer(text):
                result = road_trip_skill.execute(action="choose_meal_venue", choice=text)
                if result.get("success"):
                    self._pending_choice = None
                return OrchestratorResponse(
                    message=str(result.get("output") or ""),
                    needs_input=not bool(result.get("success")),
                    needs_choice=dict(pending) if not result.get("success") else None,
                )
        if params is None:
            return None

        trip_plan = getattr(road_trip_skill, "_current_trip_plan", None)
        if trip_plan is not None and "day_date_month_day" in params:
            month, day_of_month = params.pop("day_date_month_day")
            matching = next((
                day for day in (getattr(trip_plan, "days", None) or [])
                if str(getattr(day, "date", "") or "")[5:10]
                == f"{month:02d}-{day_of_month:02d}"
            ), None)
            if matching is not None:
                params["day"] = int(matching.day_index) + 1
        result = road_trip_skill.execute(action="suggest_meal_venues", **params)
        request = result.get("needs_choice")
        if request:
            self._pending_choice = dict(request)
        return OrchestratorResponse(
            message=str(result.get("output") or ""),
            needs_input=bool(request),
            needs_choice=dict(request) if request else None,
        )

    @staticmethod
    def _stop_label(road_trip_skill: Any) -> str:
        """The name of the overnight just filed, for the actions log."""
        plan = getattr(road_trip_skill, "_current_trip_plan", None)
        for day in getattr(plan, "days", []) or []:
            for stop in reversed(list(getattr(day, "stops", []) or [])):
                if getattr(stop, "source", "") == "user":
                    return getattr(stop, "label", "") or "overnight"
        return "overnight"

    @staticmethod
    def _asks_about_stay(text: str) -> bool:
        """True when the message is asking where to sleep.

        Keyword-based rather than an LLM call: this is a routing decision on
        a short, closed set of phrasings, and an extra model call per turn to
        decide it costs more than it is worth.

        ⚠️ Matched on **word boundaries**. A substring match on ``"inn"`` reads
        "Miami", "dining" and "morning" as hotel questions, and ``"night"``
        reads "tonight" and "midnight" — so an ordinary question about the
        weather would open the hotel picker over the top of it. The user's
        whole trip is a driving trip; "inn" and "night" occur inside ordinary
        English constantly.
        """
        import re

        lowered = text.lower()
        words = set(re.findall(r"[a-z']+", lowered))
        stay_words = {
            "stay", "staying", "sleep", "sleeping", "hotel", "hotels",
            "motel", "motels", "night", "nights", "lodging", "inn", "inns",
            "accommodation", "overnight",
        }
        if words & stay_words:
            return True
        # A multi-word phrase the word set cannot express.
        return any(
            phrase in lowered
            for phrase in ("where to sleep", "place to stay", "stay the night",
                           "book a room", "booked a room")
        )

    @staticmethod
    def _is_fresh_stay_question(text: str) -> bool:
        """True when the traveller is asking *again*, not answering.

        An outstanding offer means almost every message is a reply — including
        ones containing "Inn" or "hotel". The exception is a message that
        opens a *new* question: "actually, where should we stay on night 3?".
        Those are recognisable because they ask rather than answer — a
        question word or an explicit "instead"/"rather"/"change".

        Getting this wrong in either direction is bad: treat a fresh question
        as an answer and the picker closes on the wrong night; treat an answer
        as a fresh question and the choice is discarded.
        """
        lowered = text.lower()
        fresh_markers = (
            "actually", "instead", "rather", "change", "different",
            "what about", "how about", "what if", "let's try", "lets try",
        )
        if any(marker in lowered for marker in fresh_markers):
            return True
        # A question with no "?" is still a question when it asks where/which.
        asking_words = ("where", "which", "what", "suggest", "recommend",
                        "find", "any idea", "options")
        return any(word in lowered for word in asking_words)

    @staticmethod
    def _looks_like_an_answer(text: str) -> bool:
        """True when the message reads as a reply to the outstanding question.

        ⚠️ An acknowledgement is judged **word-wise**: a reply is filler only
        when *every* word is filler ("ok thanks", "sounds good thank you").
        Whole-string matching missed every multi-word courtesy, and booking a
        hotel because the traveller said "ok thanks" is exactly the failure
        this guards against.

        Word-wise matching is safe in the other direction too, because a real
        selection always contains a word that is **not** filler: "Fairfield
        Inn please" keeps "fairfield" and stays an answer. Matching on filler
        words alone — never on the absence of a stay word — is what makes that
        true.

        ⚠️ A **bare digit** is always a selection. The regex extracts no words
        from "2", so a word-only test read it as empty and threw the answer
        away — and typing a number is the single most common way to answer.
        """
        import re

        text = text.strip()
        if not text:
            return False
        if re.fullmatch(r"\d+[.)]?", text):
            return True
        words = re.findall(r"[a-z']+", text.lower())
        if not words:
            return False
        filler = {
            "ok", "okay", "thanks", "thank", "you", "sure", "yes", "no",
            "yep", "nope", "got", "it", "sounds", "good", "fine", "cool",
            "great", "problem", "np", "will", "do", "right", "understood",
            "done", "please", "appreciate", "much", "cheers", "ta", "alright",
        }
        if all(word in filler for word in words):
            return False
        return True

    # -- Rejecting a place, and answering the scope question ---------------

    #: Words that introduce a rejection of something currently on the plan.
    #: Word-set based, never substring — see :meth:`_asks_about_stay` for why
    #: that matters here ("no" inside "know", "not" inside "nothing").
    _REJECT_WORDS = frozenset({
        "not", "no", "skip", "avoid", "never", "dont", "don't", "rather",
        "instead", "exclude", "hate", "dislike", "without", "drop",
    })

    @classmethod
    def _looks_like_rejection(cls, text: str) -> bool:
        """True when the traveller is turning something down.

        ⚠️ Requires a rejection cue **and** something that could be a venue.
        A bare "no" or "not" is far too common to treat as a venue rejection —
        it is also the answer to "shall I book the Fairfield?", where removing
        a stop is not what was meant.

        Three signals, in order of confidence:

        1. a **capitalised** token — the traveller named a specific thing;
        2. a **venue-shaped word** ("pizza", "hotel") — even lowercase;
        3. a **short** message that is little more than the cue plus a name.

        (3) exists because people type venue names in lowercase casually —
        "not cici's" is a rejection, and without it the traveller's words are
        dropped by a heuristic meant to catch exactly that. It is bounded to
        short messages so that "no, not the second night, the first is fine"
        does not get read as a rejection of some arbitrary word.
        """
        import re

        raw = str(text or "").strip()
        words = set(re.findall(r"[a-z']+", raw.lower()))
        if not words & cls._REJECT_WORDS:
            return False
        if words & cls._VENUE_SHAPES:
            return True
        if re.search(r"(?<![.!?]\s)\b[A-Z][A-Za-z']+", raw[1:]):
            return True
        # Count only words that survive the cue and the filler, so "no cici's
        # for me" is two content words and "i don't want cici's" is two, while
        # "no, not the second night, the first is fine" is six and is plainly
        # a sentence rather than a named place.
        content = [
            w for w in words
            if w not in cls._REJECT_WORDS and w not in cls._REJECT_FILLER
        ]
        return 1 <= len(content) <= 3

    #: Words that make a token look like a place rather than prose. Used only
    #: to *support* a rejection that already has a rejection cue.
    _VENUE_SHAPES = frozenset({
        "pizza", "pizzas", "restaurant", "restaurants", "cafe", "coffee",
        "hotel", "hotels", "motel", "inn", "grill", "diner", "diner",
        "steakhouse", "buffet", "bar", "brewery", "subs", "taco", "tacos",
        "burger", "burgers", "chain", "place", "spot", "park", "museum",
        "attraction", "beach", "trail",
    })

    #: Words that carry no identifying information in "not cici's for me".
    #: ⚠️ Stripped before the name is taken, so the venue is never "i", "the"
    #: or "thanks". A regex that grabs the first non-cue word produces exactly
    #: those — "i don't want cici's" yielded "i", and removing a stop called
    #: "i" is worse than doing nothing.
    _REJECT_FILLER = frozenset({
        "i", "we", "us", "me", "you", "it", "that", "this", "the", "a", "an",
        "for", "to", "of", "in", "on", "at", "and", "or", "but", "please",
        "want", "wanna", "would", "like", "think", "really", "much", "very",
        "too", "so", "just", "thanks", "thank", "suggest", "suggests",
        "suggested", "recommend", "recommends", "any", "some", "more",
        "instead", "rather", "maybe", "possibly", "id", "lets", "let",
        "ok", "okay", "yes", "no", "sure", "yep", "nope", "cool", "fine",
        "great", "alright", "right", "done", "understood", "s", "t",
        "ever", "forever", "always",
        # Trailing reason clauses. ⚠️ "not cici's, it's closed" otherwise
        # yields the venue as "cici's it's closed" — harmless for the skill's
        # substring match, but it means the name handed to ``remove_stop`` is
        # not the name of anything. Cut the reason off at the first of these
        # so the venue is the part before it.
        "closed", "shut", "bankrupt", "gone", "shutting", "permanently",
        "here", "there", "again", "anymore", "instead",
    })

    @classmethod
    def _rejected_venue(cls, text: str) -> str:
        """The name the traveller rejected, or ``""``.

        ⚠️ Strips the rejection cue *and* filler words, then takes what is
        left. The skill matches by substring, so returning "cici's" finds
        "Cici's Pizza" — an approximate name is fine here in a way it is not
        for an id.

        Multi-word names are kept whole ("taco bell", not "taco"): a brand is
        frequently two words, and a truncated name matches nothing.

        Returns ``""`` rather than guessing when nothing identifiable is left,
        so the caller leaves the turn alone instead of removing something
        arbitrary.
        """
        import re

        raw = " ".join(str(text or "").split())
        if not raw:
            return ""

        # A capitalised run is a proper name by construction — take it whole,
        # and only when it is not the first word (that is usually "Not").
        stripped = raw
        for cue in ("don't", "dont", "not", "no", "never", "skip",
                    "avoid", "rather", "instead", "exclude", "drop"):
            stripped = re.sub(rf"\b{cue}\b", " ", stripped, flags=re.IGNORECASE)
        for match in re.finditer(
            r"\b([A-Z][A-Za-z&'.]*(?:\s+[A-Z][A-Za-z&'.]*)*)",
            stripped,
        ):
            candidate = match.group(1).strip(" .,'!")
            if candidate:
                return candidate

        # Otherwise: whatever survives the cue and the filler.
        tokens = re.findall(r"[A-Za-z][A-Za-z&']*", stripped)
        content = [
            word
            for word in tokens
            if word.lower() not in cls._REJECT_FILLER
            and word.lower() not in cls._REJECT_WORDS
        ]
        # ⚠️ Split a **contraction**, never a possessive. "cici's" is the name
        # and must stay whole; "it's" is filler and must go. The only safe
        # discriminator is the stem being a known contraction stem — blindly
        # splitting every "'s" turned every name ending in s into "cici s",
        # which then matched nothing in the corpus.
        stems = {"it", "that", "there", "here", "he", "she", "we", "they",
                 "what", "who", "let", "i"}
        split: list[str] = []
        for word in content:
            head, sep, tail = word.partition("'")
            if sep and head.lower() in stems:
                # A contraction: keep the stem ("it's" → "it", already filler),
                # drop the "s", and keep any real tail ("don't" → "don").
                if tail and tail.lower() not in {"s", ""}:
                    split.append(tail)
            else:
                # A possessive or a name ("cici's", "chili's") — leave it.
                split.append(word)
        content = split
        # More than this is a sentence, not a name — the traveller is talking,
        # not rejecting a venue, and guessing here removes the wrong thing.
        if not content or len(content) > 3:
            return ""
        return " ".join(content)

    def _maybe_answer_calendar(
        self, message: str, skill_registry: Any,
    ) -> OrchestratorResponse | None:
        """Answer the road-trip skill's calendar question, or ``None``.

        Returns ``None`` for anything that is not a yes/no, so a question the
        traveller has stopped thinking about cannot swallow their next request.
        The skill owns the question and the event; this only carries the reply
        across, exactly as the stay and scope questions do.
        """
        from src.plugins.skills.road_trip_planner import (
            CALENDAR_KIND,
            calendar_answer,
        )

        road_trip_skill = (
            skill_registry.get("road_trip_planner") if skill_registry else None
        )
        if road_trip_skill is None:
            return None
        pending = getattr(road_trip_skill, "_pending_choice", None)
        if not pending or pending.get("kind") != CALENDAR_KIND:
            return None

        text = str(message or "").strip()
        if not text or calendar_answer(text, pending) is None:
            return None

        result = road_trip_skill.execute(action="choose_calendar", choice=text)
        self._pending_choice = None
        added = bool((result.get("data") or {}).get("calendar"))
        # Only reported when the skill actually did something: a refusal ("no
        # active plan") must not be logged in the actions list as a skipped
        # calendar, which would read as a decision the traveller never made.
        actions: list[str] = []
        if result.get("success"):
            actions.append(
                "Added trip to calendar" if added else "Skipped the calendar"
            )
        return OrchestratorResponse(
            message=str(result.get("output") or ""),
            actions_taken=actions,
            needs_input=bool(result.get("needs_choice")),
            needs_choice=result.get("needs_choice"),
        )

    def _maybe_answer_graduation(
        self, message: str, skill_registry: Any,
    ) -> OrchestratorResponse | None:
        """Answer an outstanding "save this venue as a preference?" question.

        Same shape as :meth:`_maybe_answer_calendar` — the question lives on
        the road-trip skill (it asked, on its plan reply), so the answer is
        routed there and the result passed back unchanged. Returns ``None``
        when no graduation question is pending or the message is not a Yes/No
        answer, leaving the turn to normal dispatch.
        """
        from src.plugins.skills.road_trip_planner import (
            GRADUATION_KIND,
            graduation_answer,
        )

        road_trip_skill = (
            skill_registry.get("road_trip_planner") if skill_registry else None
        )
        if road_trip_skill is None:
            return None
        pending = getattr(road_trip_skill, "_pending_choice", None)
        if not pending or pending.get("kind") != GRADUATION_KIND:
            return None

        text = str(message or "").strip()
        if not text or graduation_answer(text, pending) is None:
            return None

        result = road_trip_skill.execute(action="choose_graduation", choice=text)
        self._pending_choice = None
        graduated = bool((result.get("data") or {}).get("graduated"))
        actions: list[str] = []
        if result.get("success") and graduated:
            actions.append(
                f"Saved {(result.get('data') or {}).get('name', 'venue')} "
                "as a travel preference"
            )
        return OrchestratorResponse(
            message=str(result.get("output") or ""),
            actions_taken=actions,
            needs_input=False,
        )

    def _maybe_answer_scope(
        self, message: str, road_trip_skill: Any,
    ) -> OrchestratorResponse | None:
        """Answer an outstanding rejection-scope question, or ``None``.

        ⚠️ Runs **before** the keyword dispatch in
        :meth:`_handle_preparation`, and that ordering is load-bearing for the
        same reason the overnight check is: "all trips" contains none of
        "drive"/"packing"/"checklist", so it would fall to the default menu,
        the question would never be answered, and the traveller would be left
        looking at buttons for a question that can no longer be replied to.

        Unlike the overnight path this does **not** try to distinguish a fresh
        question from a reply. A scope question has exactly three answers and
        they are all short — there is nothing here that could plausibly be a
        new request, and a mis-routed "what about night 3?" is better served
        by falling through to the normal dispatch than by being force-fed to
        ``choose_scope``.
        """
        pending = getattr(road_trip_skill, "_pending_choice", None) or self._pending_choice
        if not pending or pending.get("kind") != "rejection_scope":
            return None

        text = str(message or "").strip()
        if not text:
            return None
        # Only a reply that plausibly *is* a scope answer. Anything else falls
        # through so a new question is not swallowed by a stale prompt.
        if not self._scope_answer_words(text):
            return None

        result = road_trip_skill.execute(action="choose_scope", choice=text)
        self._pending_choice = None
        request = result.get("needs_choice")
        if result.get("success"):
            return OrchestratorResponse(
                message=str(result.get("output") or ""),
                actions_taken=[f"Rejection scope set: {result.get('data', {}).get('scope')}"],
                needs_input=False,
            )
        return OrchestratorResponse(
            message=str(result.get("output") or "I didn't catch that."),
            needs_input=True,
            needs_choice=request or dict(pending),
        )

    @classmethod
    def _scope_answer_words(cls, text: str) -> bool:
        """True when *text* reads as an answer to the scope question.

        Word-set matched. Substring would read "trip" inside "tropical" and
        "all" inside "small" as answers, which is the same class of bug as
        ``_asks_about_stay`` reading "Miami" as a hotel question.
        """
        import re

        words = set(re.findall(r"[a-z']+", str(text or "").lower()))
        return bool(words & {
            "today", "tonight", "trip", "all", "forever", "always",
            "never", "any", "route", "journey",
        })

    def _maybe_handle_rejection(
        self, message: str, road_trip_skill: Any,
    ) -> OrchestratorResponse | None:
        """Route "not Cici's" to ``remove_stop``, or ``None`` if it is not one.

        ⚠️ The reason is forwarded **verbatim**. It is what lets the skill infer
        that a stated closure is permanent and skip the scope question
        entirely — asking a traveller to confirm the duration of something
        their own sentence just settled is friction for nothing.
        """
        text = str(message or "").strip()
        if not text:
            return None
        pending = getattr(road_trip_skill, "_pending_choice", None)
        if pending and pending.get("kind") == "rejection_scope":
            # A question is outstanding. This message is either its answer
            # (handled earlier) or a fresh question — do not treat it as a new
            # rejection, or "no, all trips" would re-enter the removal path.
            return None
        permanent = bool(re.search(r"\b(ever|forever|never|always)\b", text, re.I))
        venue = self._rejected_venue(text)
        if not venue and permanent:
            venue = self._last_rejected_venue
        contextual_global = bool(permanent and venue)
        if not self._looks_like_rejection(text) and not contextual_global:
            return None
        if re.search(r"\b(don't like|dont like|do not like|dislike|hate)\b", text, re.I):
            dislike_text = re.sub(
                r"\b(?:i|we)\s+(?:don't|dont|do not)\s+like\s+",
                "",
                text,
                flags=re.I,
            )
            dislike_text = re.sub(
                r"\s+for\s+(?:breakfast|lunch|dinner|snack)\b.*$",
                "",
                dislike_text,
                flags=re.I,
            )
            venue = self._rejected_venue("not " + dislike_text.strip()) or venue
        if not venue:
            # A rejection cue with no venue in it ("no, not that night") is
            # not something we can remove. Say nothing and let normal
            # dispatch have the turn.
            return None

        meal_match = re.search(r"\b(breakfast|lunch|dinner|snack)\b", text, re.I)
        if permanent:
            result = road_trip_skill.execute(
                action="remember_meal_dislike", name=venue,
            )
            if result.get("success"):
                self._last_rejected_venue = ""
                road_trip_skill.execute(
                    action="remove_stop", name=venue, remember=False,
                )
                return OrchestratorResponse(
                    message=str(result.get("output") or ""),
                    actions_taken=[f"Remembered {venue} is globally excluded"],
                )
        if not permanent and re.search(r"\b(don't like|dont like|dislike|hate)\b", text, re.I):
            meal = meal_match.group(1).casefold() if meal_match else ""
            if not meal:
                trip_plan = getattr(road_trip_skill, "_current_trip_plan", None)
                for plan_day in (getattr(trip_plan, "days", None) or []):
                    for stop in (getattr(plan_day, "stops", None) or []):
                        if (
                            getattr(getattr(stop, "kind", None), "value", "") == "meal"
                            and venue.casefold() in str(getattr(stop, "label", "")).casefold()
                        ):
                            meal = str(getattr(stop, "meal", "") or "").casefold()
                            break
                    if meal:
                        break
            if meal:
                result = road_trip_skill.execute(
                    action="remember_meal_dislike", name=venue, meal=meal,
                )
                if result.get("success"):
                    self._last_rejected_venue = venue
                    return OrchestratorResponse(
                        message=str(result.get("output") or ""),
                        actions_taken=[f"Remembered {venue} is not wanted for {meal}"],
                    )

        result = road_trip_skill.execute(
            action="remove_stop", name=venue, reason=text,
        )
        if not result.get("success"):
            # Refused (e.g. nothing matched). Fall through rather than
            # reporting a failure for something we mis-read.
            return None

        self._last_rejected_venue = venue

        request = result.get("needs_choice")
        if request:
            self._pending_choice = dict(request)
        return OrchestratorResponse(
            message=str(result.get("output") or ""),
            actions_taken=[f"Removed {venue}"],
            needs_input=bool(request),
            needs_choice=dict(request) if request else None,
        )

    # -- OrchestratorPlugin interface ---------------------------------------

    @property
    def name(self) -> str:
        return "vacation_planner"

    @property
    def description(self) -> str:
        return (
            "Long-running vacation/trip planning. Handles research, booking "
            "tracking, document checks, packing lists, and road trip "
            "coordination. Activate when user mentions planning a trip, "
            "vacation, cruise, or travel."
        )

    def get_activation_markers(self) -> tuple[str, ...]:
        return (
            "trip", "vacation", "travel", "road trip", "drive",
            "itinerary", "hotel", "flight", "destination", "cruise",
            "pack for", "stay in", "would like to visit", "want to visit",
            "like to visit", "plan to visit", "journey", "route",
        )

    @staticmethod
    def _is_past_trip_lookup(message: str) -> bool:
        text = " ".join(str(message or "").lower().split())
        return bool(
            re.search(
                r"\b(?:when|where)\s+did\s+(?:we|i|you)\s+"
                r"(?:visit|go|travel|stay|fly|drive|arrive|leave)\b|"
                r"\bwhat\s+did\s+(?:we|i|you)\s+"
                r"(?:do|see|visit|eat|stay|take|experience)\b",
                text,
            )
        )

    @staticmethod
    def _normalise_place_text(value: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", str(value or "").casefold()))

    def _active_trip_matches_query(self, query: str) -> bool:
        trip = self._trip or self._store.get_active_trip()
        if trip is None:
            return False
        self._trip = trip

        normalized_query = f" {self._normalise_place_text(query)} "
        places = [trip.destination, *trip.ports_of_call]
        return any(
            place
            and f" {self._normalise_place_text(place)} " in normalized_query
            for place in places
        )

    def matches_query(self, query: str) -> bool:
        if self._is_past_trip_lookup(query):
            return False
        return super().matches_query(query)

    def can_handle(self, message: str, history: list[dict[str, str]]) -> bool:
        if self._is_past_trip_lookup(message):
            return False
        if not super().can_handle(message, history):
            return False

        normalized_message = " ".join(str(message or "").lower().split())
        if re.search(r"\bwhat\s+(?:can|could)\s+(?:we|i)\s+do\b", normalized_message):
            return self._active_trip_matches_query(message)
        return True

    @property
    def phase(self) -> str:
        if self._trip:
            return self._trip.phase
        return "uninitialized"

    @property
    def status(self) -> OrchestratorStatus:
        if self._trip:
            try:
                return OrchestratorStatus(self._trip.status)
            except ValueError:
                return OrchestratorStatus.ACTIVE
        return OrchestratorStatus.ACTIVE

    def get_context(self) -> list[dict[str, Any]] | None:
        if not self._trip:
            return None
        return [
            {
                "source": "vacation_planner",
                "content": self._trip.to_context_block(),
            }
        ]

    def handle_message(
        self,
        message: str,
        history: list[dict[str, str]],
        *,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        text_lower = str(message or "").casefold()
        nameless_global_followup = bool(
            re.search(r"\b(ever|forever|never|always)\b", text_lower)
            and re.search(r"\b(this|it|that)\b", text_lower)
            and not self._rejected_venue(message)
        )
        if self._last_rejected_venue and not nameless_global_followup:
            self._last_rejected_venue = ""

        # Load active trip if not in memory
        if self._trip is None:
            self._trip = self._store.get_active_trip()

        if self._pending_delete_trip_id:
            if re.search(r"\b(?:yes|confirm|delete\s+(?:it|trip)|permanent)\b", text_lower):
                trip_id = self._pending_delete_trip_id
                trip = self._store.get_trip(trip_id)
                deleted = self.delete_trip(trip_id, confirmed=True)
                self._pending_delete_trip_id = None
                if deleted:
                    return OrchestratorResponse(
                        message=f"Deleted **{trip.name if trip else 'the trip'}** and its linked trip data.",
                        needs_input=False,
                    )
            if re.search(r"\b(?:no|cancel|keep|do not|don't)\b", text_lower):
                self._pending_delete_trip_id = None
                return OrchestratorResponse(
                    message="Delete cancelled. The trip was kept.",
                    needs_input=True,
                )

        if self._pending_cancel_trip_id:
            if re.search(r"\b(?:yes|confirm|cancel\s+(?:it|trip))\b", text_lower):
                trip_id = self._pending_cancel_trip_id
                trip = self.cancel_trip(trip_id)
                self._pending_cancel_trip_id = None
                if trip:
                    return OrchestratorResponse(
                        message=(
                            f"Cancelled **{trip.name}**. "
                            "The trip remains in history and its data is retained."
                        ),
                        needs_input=False,
                    )
            if re.search(r"\b(?:no|keep|do not|don't)\b", text_lower):
                self._pending_cancel_trip_id = None
                return OrchestratorResponse(
                    message="Cancellation cancelled. The trip was kept active.",
                    needs_input=True,
                )

        if self._pending_archive_trip_id:
            if re.search(r"\b(?:yes|confirm|archive\s+(?:it|trip))\b", text_lower):
                trip_id = self._pending_archive_trip_id
                trip = self.archive_trip(trip_id)
                self._pending_archive_trip_id = None
                if trip:
                    return OrchestratorResponse(
                        message=(
                            f"Archived **{trip.name}**. "
                            "The trip remains in history and is not deleted."
                        ),
                        needs_input=False,
                    )
            if re.search(r"\b(?:no|keep|do not|don't)\b", text_lower):
                self._pending_archive_trip_id = None
                return OrchestratorResponse(
                    message="Archive cancelled. The trip was kept.",
                    needs_input=True,
                )

        if self._pending_template_request is not None:
            port_keep = re.search(
                r"\bkeep\s+(?P<place>.+?)\s+(?:at|in|for)\s+(?P<port>[A-Za-z][A-Za-z .'-]+)$",
                text_lower,
            )
            port_stay = re.search(
                r"\bstay\s+(?:on\s+)?(?:the\s+)?ship\s+(?:at|in|for)\s+"
                r"(?P<port>[A-Za-z][A-Za-z .'-]+)$",
                text_lower,
            )
            port_alternatives = re.search(
                r"\b(?:find\s+alternatives|find\s+something\s+new)\s+(?:at|in|for)\s+"
                r"(?P<port>[A-Za-z][A-Za-z .'-]+)$",
                text_lower,
            )
            port_decision = None
            if port_keep:
                port_decision = {
                    "port": " ".join(port_keep.group("port").strip().title().split()),
                    "action": "keep_liked",
                    "source_place_name": " ".join(port_keep.group("place").strip().title().split()),
                }
            elif port_stay:
                port_decision = {
                    "port": " ".join(port_stay.group("port").strip().title().split()),
                    "action": "stay_ship",
                }
            elif port_alternatives:
                port_decision = {
                    "port": " ".join(port_alternatives.group("port").strip().title().split()),
                    "action": "alternatives",
                }
            if port_decision:
                decisions = [
                    dict(item)
                    for item in self._pending_template_request.port_decisions
                    if str(item.get("port") or "").strip().casefold()
                    != str(port_decision["port"]).strip().casefold()
                ]
                decisions.append(port_decision)
                self._pending_template_request.port_decisions = decisions
                action_text = {
                    "keep_liked": "keep the previously liked place",
                    "alternatives": "find alternatives",
                    "stay_ship": "stay on the ship",
                }[port_decision["action"]]
                return OrchestratorResponse(
                    message=(
                        f"For **{port_decision['port']}**, the template will "
                        f"{action_text}. Reply 'create template', edit another "
                        "port, or cancel."
                    ),
                    needs_input=True,
                )

            edit_destination = re.search(
                r"\b(?:change|edit|set)\s+(?:the\s+)?destination\s+(?:to\s+)?(.+)",
                text_lower,
            )
            if edit_destination:
                destination = " ".join(edit_destination.group(1).strip().split()).title()
                destination = destination.rstrip(".")
                self._pending_template_request.destination = destination
                return OrchestratorResponse(
                    message=(
                        f"Updated the template destination to **{destination}**. "
                        "Reply 'create template', edit it again, or cancel."
                    ),
                    needs_input=True,
                )

            edit_dates = re.search(
                r"\b(?:change|edit|set)\s+(?:the\s+)?dates?\s+(?:to\s+)?"
                r"(\d{4}-\d{2}-\d{2})\s+(?:to|through|-)\s+"
                r"(\d{4}-\d{2}-\d{2})",
                text_lower,
            )
            if edit_dates:
                self._pending_template_request.start_date = edit_dates.group(1)
                self._pending_template_request.end_date = edit_dates.group(2)
                return OrchestratorResponse(
                    message=(
                        "Updated the template dates to "
                        f"**{edit_dates.group(1)} to {edit_dates.group(2)}**. "
                        "Reply 'create template', edit it again, or cancel."
                    ),
                    needs_input=True,
                )

            edit_ports = re.search(
                r"\b(?:change|edit|set)\s+(?:the\s+)?ports?\s+(?:to\s+)?(.+)",
                text_lower,
            )
            if edit_ports:
                ports = [
                    port.strip().title()
                    for port in edit_ports.group(1).rstrip(".").split(",")
                    if port.strip()
                ]
                self._pending_template_request.ports_of_call = ports
                return OrchestratorResponse(
                    message=(
                        f"Updated the template ports to **{', '.join(ports)}**. "
                        "Reply 'create template', edit it again, or cancel."
                    ),
                    needs_input=True,
                )

            if re.search(r"\b(?:yes|confirm|create\s+(?:it|template)|create\s+from\s+template)\b", text_lower):
                pending = self._pending_template_request
                trip = self.create_trip_from_template(pending)
                self._pending_template_request = None
                if trip is not None:
                    return OrchestratorResponse(
                        message=(
                            f"Created **{trip.name}** from a previous trip template "
                            "and made it the selected trip."
                        ),
                        needs_input=True,
                    )
                return OrchestratorResponse(
                    message="The template could not be created. Review the source trip and template choices.",
                    needs_input=True,
                )
            if re.search(r"\b(?:no|cancel|keep|do not|don't)\b", text_lower):
                self._pending_template_request = None
                return OrchestratorResponse(
                    message="Template cancelled. The selected trip was not changed.",
                    needs_input=True,
                )
            if re.search(r"\b(?:start\s+fresh|new\s+from\s+scratch)\b", text_lower):
                self._pending_template_request = None
                trip = self.create_trip(name="New trip")
                if trip is not None:
                    return OrchestratorResponse(
                        message=(
                            f"Created **{trip.name}** from scratch "
                            "and made it the selected trip."
                        ),
                        needs_input=True,
                    )

        template_intent = re.search(
            r"\b(?:start|plan|create)\b.*\b(?:previous|last|prior)\s+trip\b"
            r"|"
            r"\b(?:use|start)\b.*\b(?:as\s+a\s+)?template\b"
            r"|"
            r"\b(?:copy|duplicate)\b.*\btrip\b",
            text_lower,
        )
        if re.search(r"\b(?:create\s+template|yes,\s*create\s+(?:it|template)|confirm\s+template)\b", text_lower):
            return OrchestratorResponse(
                message="There is no template waiting for confirmation. Choose a previous trip first.",
                needs_input=True,
            )
        if template_intent:
            trips = [
                trip for trip in self._store.list_trips()
                if trip.status != TripStatus.CANCELLED.value
            ]
            source = None
            for trip in trips:
                if trip.name.casefold() in text_lower:
                    source = trip
                    break
            if source is None and len(trips) == 1:
                source = trips[0]
            if source is None and re.search(r"\b(?:last|previous|prior)\s+trip\b", text_lower):
                source = trips[0] if trips else None

            if source is None:
                names = ", ".join(trip.name for trip in trips[:5])
                suffix = f" Available trips: {names}." if names else ""
                return OrchestratorResponse(
                    message=f"Which previous trip should I use as the starting point?{suffix}",
                    needs_input=True,
                )

            preview = self.build_trip_template_preview(source.trip_id)
            if preview is None:
                return OrchestratorResponse(
                    message="That trip cannot be used as a template.",
                    needs_input=True,
                )
            request = TripTemplateRequest(
                source_trip_id=source.trip_id,
                name=f"{source.name} - new plan",
                destination=source.destination or "",
                template_sections=list(preview.copied_sections),
                trip_type=source.trip_type.value if source.trip_type else "",
                travel_party=source.travel_party.value if source.travel_party else "",
                transport_mode=source.transport_mode or "",
                start_location=str(
                    source.model_extra.get("origin")
                    or source.model_extra.get("start_location")
                    or ""
                ).strip(),
                ports_of_call=list(source.ports_of_call),
            )
            self._pending_template_request = request
            return OrchestratorResponse(
                message=(
                    f"Use **{source.name}** as a template? I would reuse "
                    f"{', '.join(preview.copied_sections)} and rediscover "
                    "hotels, restaurants, flights, rental cars, cruise options, "
                    "and excursions. Old reservations and confirmation numbers "
                    "will not be copied. Reply 'create template', edit the "
                    "template, or cancel."
                ),
                needs_input=True,
            )

        switch_match = re.search(
            r"\b(?:switch|use|open|work on)\s+(?:the\s+)?(?:trip\s+)?(.+)",
            text_lower,
        )
        if switch_match:
            fragment = switch_match.group(1).strip().rstrip(".")
            trips = self._store.list_trips()
            matched = next(
                (
                    trip for trip in trips
                    if fragment in trip.name.casefold()
                    or trip.name.casefold() in fragment
                ),
                None,
            )
            if matched is not None:
                switched = self.switch_trip(matched.trip_id)
                if switched is not None:
                    return OrchestratorResponse(
                        message=f"Switched to **{switched.name}**.",
                        needs_input=True,
                    )

        create_match = re.search(
            r"\b(?:create|start|plan)\s+(?:a\s+)?(?:new\s+)?trip(?:\s+(?:named|called)\s+(.+)|\s+for\s+(.+)|\s*[:\-]\s*(.+))?$",
            text_lower,
        )
        if create_match:
            captured = next(
                (value for value in create_match.groups() if value),
                "",
            )
            name = " ".join(str(captured or "New trip").strip().split())
            if name.casefold() in {"", "trip"}:
                name = "New trip"
            trip = self.create_trip(name=name)
            if trip:
                return OrchestratorResponse(
                    message=(
                        f"Created **{trip.name}** and made it the selected trip. "
                        "Tell me the destination and dates."
                    ),
                    needs_input=True,
                )

        activate_match = re.search(
            r"\b(?:activate|restore|reopen)\s+(?:the\s+)?(?:trip\s+)?(.+)",
            text_lower,
        )
        if activate_match:
            fragment = activate_match.group(1).strip().rstrip(".")
            matched = next(
                (
                    trip for trip in self._store.list_trips()
                    if fragment in trip.name.casefold()
                    or trip.name.casefold() in fragment
                ),
                None,
            )
            if matched:
                restored = self.activate_trip(matched.trip_id)
                if restored:
                    return OrchestratorResponse(
                        message=f"Activated **{restored.name}** and selected it.",
                        needs_input=True,
                    )

        if re.search(r"\b(?:pause|suspend|hold)\s+(?:the\s+)?trip\b", text_lower):
            trip = self.pause_trip()
            if trip:
                return OrchestratorResponse(
                    message=f"Paused **{trip.name}**. You can resume it later.",
                    needs_input=False,
                )
        if re.search(r"\b(?:resume|continue|reactivate)\s+(?:the\s+)?trip\b", text_lower):
            trip = self.resume_trip(self._trip.trip_id) if self._trip else None
            if trip:
                return OrchestratorResponse(
                    message=f"Resumed **{trip.name}**.",
                    needs_input=False,
                )
        if re.search(r"\b(?:cancel|canceled|cancelled)\s+(?:the\s+)?trip\b", text_lower):
            trip = self._load_active_trip()
            if trip:
                self._pending_cancel_trip_id = trip.trip_id
                return OrchestratorResponse(
                    message=(
                        f"Cancel **{trip.name}**? It will remain in trip history "
                        "with reservations and notes retained. "
                        "Reply 'yes, cancel trip' to confirm."
                    ),
                    needs_input=True,
                )
        if re.search(r"\b(?:archive|close|retire)\s+(?:the\s+)?trip\b", text_lower):
            trip = self._load_active_trip()
            if trip:
                self._pending_archive_trip_id = trip.trip_id
                return OrchestratorResponse(
                    message=(
                        f"Archive **{trip.name}**? The complete trip and linked data "
                        "will remain in history. Reply 'yes, archive trip' to confirm."
                    ),
                    needs_input=True,
                )
        if re.search(r"\b(?:delete|remove)\s+(?:the\s+)?trip\b", text_lower):
            trip = self._load_active_trip()
            if trip:
                self._pending_delete_trip_id = trip.trip_id
                return OrchestratorResponse(
                    message=(
                        f"Delete **{trip.name}** permanently? This removes the trip, "
                        "check-ins, reservations, and discovery places. "
                        "Reply 'yes, delete trip' to confirm."
                    ),
                    needs_input=True,
                )
        if re.search(r"\b(?:list|show)\s+(?:my\s+)?trips\b", text_lower):
            choices, _ = self.get_trip_options()
            lines = ["**Trip history:**", ""]
            lines.extend(f"- {choice}" for choice in choices)
            return OrchestratorResponse(
                message="\n".join(lines) if choices else "No trips are stored yet.",
                needs_input=False,
            )
        if self._trip is not None:
            if self._trip.status == TripStatus.PAUSED.value:
                return OrchestratorResponse(
                    message=f"**{self._trip.name}** is paused. Say 'resume trip' to continue planning.",
                    needs_input=True,
                )
            if self._trip.status == TripStatus.CANCELLED.value:
                return OrchestratorResponse(
                    message=f"**{self._trip.name}** is cancelled and remains in trip history.",
                    needs_input=False,
                )
            if self._trip.status == TripStatus.COMPLETED.value:
                return OrchestratorResponse(
                    message=f"**{self._trip.name}** is archived and remains in trip history.",
                    needs_input=False,
                )
        if self._trip is not None:
            phase = self._determine_phase()
            self._trip.phase = phase.value
            if phase in (
                VacationPhase.ACTIVE,
                VacationPhase.POST_TRIP,
            ):
                self._store.save_trip(self._trip)

        discovery_status_reply = self._maybe_handle_discovery_status(
            message,
            skill_registry,
        )
        if discovery_status_reply is not None:
            return discovery_status_reply

        if self._is_discovery_request(message):
            return self.discover_excursions(
                message,
                skill_registry=skill_registry,
                llm_call=llm_call,
            )

        dependency_reply = self._maybe_mark_dependency_not_needed(message)
        if dependency_reply is not None:
            return dependency_reply

        reservation_reply = self._answer_pending_reservation(message)
        if reservation_reply is not None:
            return reservation_reply
        manual_reservation_reply = self._capture_manual_reservation(message)
        if manual_reservation_reply is not None:
            return manual_reservation_reply

        # An outstanding calendar question is answered before the phase
        # dispatch, for the same reason the scope and stay questions are:
        # "no" contains none of the phase keywords, so it would fall to the
        # default handler and strand a question that is on screen right now.
        calendar_reply = self._maybe_answer_calendar(message, skill_registry)
        if calendar_reply is not None:
            return calendar_reply
        # Graduation for the identical reason, and only one of the two can be
        # pending — the skill holds a single choice slot.
        graduation_reply = self._maybe_answer_graduation(message, skill_registry)
        if graduation_reply is not None:
            return graduation_reply

        road_trip_skill = skill_registry.get("road_trip_planner") if skill_registry else None
        if getattr(road_trip_skill, "_current_trip_plan", None) is not None:
            scope_reply = self._maybe_answer_scope(message, road_trip_skill)
            if scope_reply is not None:
                return scope_reply
            if self._is_stop_time_edit(message):
                return self._handle_road_trip(
                    message, llm_call, rag_search, skill_registry, now_iso
                )
            if (
                callable(getattr(road_trip_skill, "has_pending_stop_move", None))
                and road_trip_skill.has_pending_stop_move()
            ):
                return self._handle_road_trip(
                    message, llm_call, rag_search, skill_registry, now_iso
                )
            meal_reply = self._maybe_handle_meal_venues(message, road_trip_skill)
            if meal_reply is not None:
                return meal_reply
            rejection_reply = self._maybe_handle_rejection(message, road_trip_skill)
            if rejection_reply is not None:
                return rejection_reply

        pending_route_clarification = bool(
            self._trip
            and self._trip.model_extra.get("direct_road_trip_request")
            and not self._trip.model_extra.get("road_trip_plan")
        )
        pending_drive_increase = bool(
            road_trip_skill
            and callable(getattr(road_trip_skill, "has_pending_drive_increase", None))
            and road_trip_skill.has_pending_drive_increase()
        )
        pending_stop_move = bool(
            road_trip_skill
            and callable(getattr(road_trip_skill, "has_pending_stop_move", None))
            and road_trip_skill.has_pending_stop_move()
        )
        direct_coordinate_road_trip = bool(
            self._is_direct_road_trip_request(message)
            and re.search(
                r"\bcoordinates?\s*[:=]?\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
                r"\s*,\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)",
                message,
                re.IGNORECASE,
            )
        )
        active_schedule_edit = bool(
            self._trip
            and self._trip.model_extra.get("road_trip_plan")
            and (
                self._is_overnight_boundary_edit(message)
                or self._is_dated_drive_time_edit(message)
                or self._is_day_driving_increase_edit(message)
                or pending_drive_increase
                or self._is_stop_time_edit(message)
                or pending_stop_move
            )
        )
        route_resolution = None
        if (
            not pending_route_clarification
            and not active_schedule_edit
            and not direct_coordinate_road_trip
            and self._should_resolve_route_request(message, history)
        ):
            route_resolution = self._resolve_route_request(
                message, history, llm_call, rag_search, now_iso
            )
            if route_resolution and route_resolution.get("intent") == "eta":
                return self._answer_eta(
                    message, route_resolution, skill_registry, now_iso
                )

        if active_schedule_edit:
            return self._handle_road_trip(
                message, llm_call, rag_search, skill_registry, now_iso
            )

        candidate_reply = self._maybe_answer_candidate_route(
            message,
            skill_registry=skill_registry,
        )
        if candidate_reply is not None:
            return candidate_reply

        route_shape_reply = self._maybe_answer_route_shape(
            message,
            skill_registry=skill_registry,
        )
        if route_shape_reply is not None:
            return route_shape_reply

        attraction_reply = self._maybe_answer_attraction_preferences(
            message,
            skill_registry=skill_registry,
        )
        if attraction_reply is not None:
            return attraction_reply

        # Determine current phase
        phase = self._determine_phase()
        if phase == VacationPhase.ACTIVE:
            return self._handle_active_trip(message, skill_registry)
        if phase == VacationPhase.POST_TRIP:
            return self._handle_post_trip(message)

        # A "bookings are done" statement advances the state machine.  Without
        # this, ``bookings_complete`` was read by ``_determine_phase`` but
        # never written by anything, so a confirmed itinerary parked the trip
        # in BOOKING forever and the whole PREPARATION phase - including the
        # road trip, packing list, and final checklist paths - was
        # unreachable through handle_message.
        if phase == VacationPhase.BOOKING and self._classify_bookings_done(
            message, llm_call
        ):
            dependency = self.evaluate_dependency_items()
            blocking = dependency["blocking"]
            if blocking:
                lines = "\n".join(
                    f"- **{item['title']}**: {item['description']}"
                    for item in blocking
                )
                return OrchestratorResponse(
                    message=(
                        "Bookings are not complete yet. I found these blocking "
                        "dependency items:\n\n"
                        + lines
                        + "\n\nResolve these items or mark each one 'not needed'."
                    ),
                    needs_input=True,
                )
            actions = self.mark_bookings_complete()
            self._store.save_trip(self._trip)
            return OrchestratorResponse(
                message=(
                    "Marked bookings as complete — moving on to "
                    "**preparation**.\n\n"
                    + self._handle_preparation(
                        message, llm_call, rag_search, skill_registry, now_iso
                    ).message
                ),
                actions_taken=actions,
                needs_input=True,
            )

        # Dispatch to phase handler
        if phase == VacationPhase.INITIAL_PLANNING:
            return self._handle_initial_planning(
                message, history, llm_call, rag_search, skill_registry,
                now_iso, route_resolution,
            )
        elif phase == VacationPhase.ITINERARY_BUILDING:
            return self._handle_itinerary_building(
                message, llm_call, rag_search, skill_registry, now_iso
            )
        elif phase == VacationPhase.PREPARATION:
            return self._handle_preparation(
                message, llm_call, rag_search, skill_registry, now_iso
            )
        else:
            return OrchestratorResponse(
                message=(
                    f"Your trip is in the **{phase.value}** phase. "
                    "What would you like to do?"
                ),
            )

    def check_in(
        self,
        *,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
        checkin_purpose: str = "scheduled_review",
    ) -> OrchestratorResponse | None:
        """Scheduled check-in — review trip progress, check documents,
        and suggest next actions.

        Called by the scheduler when a check-in timer fires, or by the
        user asking for a trip status update.
        """
        if self._trip is None:
            self._trip = self._store.get_active_trip()
        if self._trip is None or self._trip.status != "active":
            return None

        trip = self._trip
        actions_taken: list[str] = []

        # 1. Calculate days until trip
        days_until = self._days_until(trip.start_date) if trip.start_date else None

        # 2. Gather open todos
        open_todos: list[str] = []
        todo_skill = skill_registry.get("todo_ops") if skill_registry else None
        if todo_skill:
            try:
                result = todo_skill.execute(action="list", status="open")
                if isinstance(result, dict) and "todos" in result:
                    open_todos = [
                        t.get("title", "")
                        for t in result["todos"]
                        if t.get("due_date", "")
                    ]
            except Exception as exc:
                logger.debug("Failed to list todos during check-in: %s", exc)

        # 3. Search RAG for updates since last check-in
        rag_evidence = ""
        rag_results = []
        try:
            # Search for recent trip-related notes
            results = rag_search(f"{trip.destination} trip updates notes")
            if results:
                rag_results.extend(results)
            # Search for any document-related notes
            doc_results = rag_search("passport visa vaccine travel documents")
            if doc_results:
                rag_results.extend(doc_results)
            if rag_results:
                rag_evidence = "\n".join(
                    getattr(r, "content", str(r)) for r in rag_results
                )
        except Exception as exc:
            logger.debug("RAG search during check-in failed: %s", exc)

        # 4. Generate check-in analysis with LLM
        prompt = check_in_analysis(
            trip, open_todos, rag_evidence,
            days_until if days_until is not None else -1,
            checkin_purpose,
        )
        report = llm_call(
            prompt,
            system="You are a travel planning assistant conducting a check-in.",
        )

        # 5. If we're getting close to the trip, check documents
        document_summary = ""
        if (
            days_until is not None
            and days_until <= self._config.document_check_threshold_days
        ):
            doc_analysis = self._check_documents(trip, rag_search, llm_call, skill_registry)
            if doc_analysis:
                document_summary = doc_analysis
                actions_taken.append("Checked document requirements")

        # 6. Mark this check-in as complete
        pending_checkins = self._store.get_pending_checkins(before_iso=now_iso)
        for ci in pending_checkins:
            if ci.trip_id == trip.trip_id:
                self._store.mark_checkin_complete(
                    ci.checkin_id,
                    notes=f"Completed during {checkin_purpose}",
                )
                actions_taken.append(f"Completed check-in: {ci.purpose}")
                break

        # 7. Build response
        parts = [report]
        if document_summary:
            parts.append(f"\n---\n\n{document_summary}")
        if actions_taken:
            parts.append("\n**Actions taken:**")
            for action in actions_taken:
                parts.append(f"- ✓ {action}")

        return OrchestratorResponse(
            message="\n".join(parts),
            actions_taken=actions_taken,
            needs_input=False,
        )

    def schedule_checkins(self, now_iso: str) -> list[str]:
        """Schedule check-in reminders based on trip dates.

        Creates TripCheckIn records in the store.  Called after trip
        creation or when dates change.

        Returns a list of check-in purposes that were scheduled.
        """
        if self._trip is None:
            self._trip = self._store.get_active_trip()
        if self._trip is None or not self._trip.start_date:
            return []

        trip = self._trip
        start = datetime.fromisoformat(trip.start_date)
        now = datetime.fromisoformat(now_iso)
        # ``start_date`` parses naive (it is a date, not an instant) while
        # callers may pass a timezone-aware ``now``.  Comparing the two
        # raises TypeError, so normalise both to naive UTC before comparing.
        if start.tzinfo is not None:
            start = start.astimezone(timezone.utc).replace(tzinfo=None)
        if now.tzinfo is not None:
            now = now.astimezone(timezone.utc).replace(tzinfo=None)
        scheduled: list[str] = []

        # Offsets and their purposes come from config.  The label is derived
        # from the number so a custom offset still gets a meaningful name
        # rather than the old behaviour where an offset not present in the
        # hardcoded pair list was scheduled with no purpose at all.
        for days_before in self._config.checkin_offsets_days:
            purpose = f"checkin_{days_before}d_before"
            checkin_date = start - timedelta(days=days_before)
            if checkin_date > now:
                # Check if this check-in already exists
                existing = self._store.get_checkins_for_trip(trip.trip_id)
                already_scheduled = any(
                    ci.purpose == purpose for ci in existing
                )
                if not already_scheduled:
                    ci = TripCheckIn(
                        checkin_id=str(uuid.uuid4())[:12],
                        trip_id=trip.trip_id,
                        scheduled_at=checkin_date.isoformat(),
                        purpose=purpose,
                    )
                    self._store.save_checkin(ci)
                    scheduled.append(purpose)

        if scheduled:
            logger.info(
                "Scheduled %d check-ins for trip %s: %s",
                len(scheduled), trip.trip_id, scheduled,
            )
        return scheduled

    def _check_documents(
        self,
        trip: Trip,
        rag_search: Callable[..., Any],
        llm_call: Callable[..., str],
        skill_registry: Any,
    ) -> str:
        """Check document requirements and create todos for missing items."""
        # 1. Search RAG for document-related notes
        rag_evidence = ""
        try:
            results = rag_search("passport visa vaccine travel documents expiry")
            if results:
                rag_evidence = "\n".join(
                    getattr(r, "content", str(r)) for r in results
                )
        except Exception:
            pass

        # 2. Use LLM to analyze document requirements
        prompt = document_check_analysis(trip, rag_evidence)
        response = llm_call(
            prompt,
            system="Analyze travel document requirements. JSON only.",
        )
        analysis = self._extractor._parse_json(response)

        if not analysis:
            return ""

        # 3. Generate todos for items that need action
        todo_skill = skill_registry.get("todo_ops") if skill_registry else None
        if todo_skill and analysis:
            todos_prompt = generate_document_todos(trip, str(analysis))
            todos_response = llm_call(
                todos_prompt,
                system="Generate document-check todos. JSON array only.",
            )
            todos = self._extractor._parse_json(todos_response)
            if isinstance(todos, list):
                for todo in todos:
                    if isinstance(todo, dict) and todo.get("title"):
                        try:
                            todo_skill.execute(
                                action="create",
                                title=todo["title"],
                                priority=todo.get("priority", "medium"),
                            )
                        except Exception as exc:
                            logger.debug("Failed to create document todo: %s", exc)

        # 4. Return summary
        summary = analysis.get("summary", "")
        if not summary:
            # Build summary from individual items
            parts = []
            for key in ("passport", "visas", "vaccines", "insurance"):
                item = analysis.get(key, {})
                if isinstance(item, dict) and item.get("status") == "needs_action":
                    parts.append(f"- **{key.title()}**: {item.get('action', 'needs attention')}")
            if parts:
                summary = "Document items needing attention:\n" + "\n".join(parts)

        return summary

    # -- Phase: Initial Planning -------------------------------------------

    @staticmethod
    def _should_resolve_route_request(
        message: str, history: list[dict[str, str]]
    ) -> bool:
        context = " ".join(
            [message]
            + [
                str(item.get("content") or item.get("message") or "")
                for item in history[-8:]
                if isinstance(item, dict)
            ]
        ).casefold()
        eta_signal = re.search(
            r"\b(?:eta|what time|when should i leave|how long|pick ?up|"
            r"pickup|arrive|arrival|leave|leaving)\b",
            context,
        )
        personal_reference = re.search(
            r"\b(?:home|house|cottage|sister|brother|mom|mother|dad|father|"
            r"boat|party|here|there|my)\b",
            context,
        )
        route_signal = re.search(
            r"\b(?:from|to|drive|driving|route|road trip|travel|airport|"
            r"get to|leave|arrive|pick ?up|pickup)\b",
            context,
        )
        plan_signal = re.search(r"\b(?:plan|schedule|map out)\b", message, re.I)
        return bool(
            route_signal
            and (
                eta_signal
                or personal_reference
                or plan_signal
            )
        )

    def _resolve_route_request(
        self,
        message: str,
        history: list[dict[str, str]],
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        now_iso: str,
    ) -> dict[str, Any] | None:
        sources: dict[str, str] = {"current_message": message}
        evidence: list[dict[str, str]] = [
            {"source_id": "current_message", "kind": "user message", "content": message}
        ]
        history_context: list[dict[str, str]] = []
        for index, item in enumerate(history[-8:]):
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "user")
            content = str(item.get("content") or item.get("message") or "").strip()
            if not content:
                continue
            history_context.append({"role": role, "content": content})
            if role.casefold() == "user":
                source_id = f"conversation:{index}"
                sources[source_id] = content
                evidence.append({
                    "source_id": source_id,
                    "kind": "prior user message",
                    "content": content,
                })

        if self._memory_store is not None:
            try:
                saved_location = self._memory_store.get("user_location")
            except Exception as exc:
                logger.debug("Could not read saved user location: %s", exc)
                saved_location = None
            if isinstance(saved_location, dict):
                location_text = str(
                    saved_location.get("text") or saved_location.get("city") or ""
                ).strip()
            else:
                location_text = str(saved_location or "").strip()
            if location_text:
                sources["memory:user_location"] = location_text
                evidence.append({
                    "source_id": "memory:user_location",
                    "kind": "saved user location",
                    "content": location_text,
                })
            try:
                freeform = str(self._memory_store.freeform() or "")[:8000]
            except Exception as exc:
                logger.debug("Could not read freeform memory: %s", exc)
                freeform = ""
            if freeform.strip():
                sources["memory.md"] = freeform
                evidence.append({
                    "source_id": "memory.md",
                    "kind": "freeform memory",
                    "content": freeform,
                })

        if self._trip is not None:
            trip_origin = (
                self._trip.model_extra.get("road_trip_origin")
                or self._trip.model_extra.get("origin")
                or self._trip.model_extra.get("start_location")
            )
            trip_destination = (
                self._trip.destination
                or self._trip.model_extra.get("destination")
            )
            if trip_origin or trip_destination:
                trip_context = (
                    f"Origin: {trip_origin or 'unknown'}; "
                    f"destination: {trip_destination or 'unknown'}"
                )
                sources["active_trip"] = trip_context
                evidence.append({
                    "source_id": "active_trip",
                    "kind": "active trip state",
                    "content": trip_context,
                })

        query = " ".join(
            [message]
            + [
                item["content"]
                for item in history_context
                if item["role"].casefold() == "user"
            ][-4:]
        )[:800]
        try:
            results = rag_search(query) or []
        except Exception as exc:
            logger.debug("RAG route lookup failed: %s", exc)
            results = []
        for index, result in enumerate(results[:6]):
            if isinstance(result, dict):
                content = str(result.get("content") or "").strip()
                source_id = str(
                    result.get("evidence_id") or result.get("doc_id")
                    or result.get("source_path") or f"result-{index}"
                )
            else:
                content = str(getattr(result, "content", "") or "").strip()
                source_id = str(
                    getattr(result, "evidence_id", None)
                    or getattr(result, "doc_id", None)
                    or f"result-{index}"
                )
            if not content:
                continue
            source_id = f"rag:{source_id}"
            if source_id in sources:
                continue
            content = content[:2000]
            sources[source_id] = content
            evidence.append({
                "source_id": source_id,
                "kind": "RAG result",
                "content": content,
            })

        prompt = resolve_route_references(
            message, evidence, history_context, now_iso
        )
        try:
            resolution = TripExtractor._parse_json(
                llm_call(
                    prompt,
                    system=(
                        "Resolve travel references using only the supplied "
                        "evidence. Return JSON only."
                    ),
                )
            )
        except Exception as exc:
            logger.debug("Route reference resolution failed: %s", exc)
            return None
        if resolution.get("intent") not in {"eta", "plan"}:
            return None
        resolution["_sources"] = sources
        resolution["_request_context"] = " ".join(
            [message]
            + [
                item["content"]
                for item in history_context
                if item["role"].casefold() == "user"
            ][-4:]
        )
        return resolution

    @staticmethod
    def _normalized_evidence(text: str) -> str:
        return re.sub(r"\s+", " ", str(text or "")).strip().casefold()

    @classmethod
    def _verified_quote(
        cls, citation: Any, sources: dict[str, str]
    ) -> tuple[str, str] | None:
        if not isinstance(citation, dict):
            return None
        source_id = str(citation.get("source_id") or "")
        quote = str(citation.get("quote") or "").strip()
        source = sources.get(source_id)
        if not source or not quote:
            return None
        if cls._normalized_evidence(quote) not in cls._normalized_evidence(source):
            return None
        return source_id, quote

    @classmethod
    def _verified_place(
        cls, place: Any, citation: Any, sources: dict[str, str]
    ) -> str | None:
        value = str(place or "").strip()
        verified = cls._verified_quote(citation, sources)
        if (
            not value
            or verified is None
            or cls._normalized_evidence(value)
            not in cls._normalized_evidence(verified[1])
        ):
            return None
        return value

    def _answer_eta(
        self,
        message: str,
        resolution: dict[str, Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        if resolution.get("clarification_needed"):
            return OrchestratorResponse(
                message=(
                    "I found more than one possible place in the available "
                    "notes. Which starting point and destination did you mean?"
                ),
                needs_input=True,
            )
        sources = resolution.get("_sources", {})
        origin = self._verified_place(
            resolution.get("origin"), resolution.get("origin_evidence"), sources
        )
        destination = self._verified_place(
            resolution.get("destination"),
            resolution.get("destination_evidence"),
            sources,
        )
        if not origin or not destination:
            return OrchestratorResponse(
                message=(
                    "What starting point and destination should I use? I "
                    "couldn't verify both places from the conversation or saved notes."
                ),
                needs_input=True,
            )

        duration = self._saved_route_duration(
            resolution, sources, message
        )
        basis = "saved estimate"
        if duration is None:
            skill = skill_registry.get("road_trip_planner") if skill_registry else None
            if skill is None:
                return OrchestratorResponse(
                    message=(
                        "I found the places, but I can't measure the route right "
                        "now. No trip plan was created."
                    ),
                    needs_input=True,
                )
            result = skill.execute(
                action="estimate_eta", origin=origin, destination=destination
            )
            data = result.get("data") if isinstance(result, dict) else None
            if not isinstance(data, dict):
                return OrchestratorResponse(
                    message=(
                        "I couldn't measure a driving route between those places. "
                        "No trip plan was created."
                    ),
                    needs_input=True,
                )
            try:
                duration = int(data.get("duration_minutes"))
            except (TypeError, ValueError):
                duration = 0
            if not result.get("success") or duration <= 0:
                return OrchestratorResponse(
                    message=(
                        "I couldn't measure a driving route between those places. "
                        "No trip plan was created."
                    ),
                    needs_input=True,
                )
            basis = "measured route"

        duration_text = self._format_duration(duration)
        time_reference = resolution.get("time_reference")
        verified_time = self._verified_quote(
            time_reference, sources
        ) if isinstance(time_reference, dict) else None
        answer_kind = (
            str(time_reference.get("answer_kind") or "duration")
            if verified_time and isinstance(time_reference, dict)
            else "duration"
        )
        time_kind = (
            str(time_reference.get("kind") or "none")
            if verified_time and isinstance(time_reference, dict)
            else "none"
        )
        time_text = None
        if answer_kind != "duration" and verified_time:
            quote = verified_time[1]
            use_meridiem = bool(re.search(r"\b(?:am|pm|a\.m\.|p\.m\.)\b", quote, re.I))
            if time_kind == "arrival_deadline":
                clock = self._clock_minutes(quote)
                if clock is not None:
                    time_text = self._format_clock(clock - duration, use_meridiem)
                    result_text = f"leave by {time_text}"
                else:
                    result_text = ""
            elif time_kind == "departure_clock":
                clock = self._clock_minutes(quote)
                if clock is not None:
                    time_text = self._format_clock(clock + duration, use_meridiem)
                    result_text = f"arrive around {time_text}"
                else:
                    result_text = ""
            elif time_kind == "departure_offset":
                offset = self._parse_duration_minutes(quote)
                try:
                    current = datetime.fromisoformat(now_iso.replace("Z", "+00:00"))
                except ValueError:
                    current = None
                if offset is not None and current is not None:
                    arrival = current + timedelta(minutes=offset + duration)
                    clock = arrival.hour * 60 + arrival.minute
                    time_text = self._format_clock(clock, True)
                    result_text = f"arrive around {time_text}"
                else:
                    result_text = ""
            else:
                result_text = ""
            if time_text:
                return OrchestratorResponse(
                    message=(
                        f"Using the {basis} of about {duration_text} from "
                        f"{origin} to {destination}, you should {result_text}. "
                        "This does not include live traffic. No trip plan was created."
                    )
                )

        return OrchestratorResponse(
            message=(
                f"The {basis} from {origin} to {destination} is about "
                f"{duration_text}. This does not include live traffic. "
                "No trip plan was created."
            )
        )

    @classmethod
    def _saved_route_duration(
        cls,
        resolution: dict[str, Any],
        sources: dict[str, str],
        message: str,
    ) -> int | None:
        citation = resolution.get("duration_evidence")
        verified = cls._verified_quote(citation, sources)
        if verified is None or not isinstance(citation, dict):
            return None
        quote = verified[1]
        origin_ref = str(citation.get("origin_reference") or "").strip()
        destination_ref = str(citation.get("destination_reference") or "").strip()
        if (
            not origin_ref
            or not destination_ref
            or cls._normalized_evidence(origin_ref) not in cls._normalized_evidence(quote)
            or cls._normalized_evidence(destination_ref) not in cls._normalized_evidence(quote)
        ):
            return None
        combined = cls._normalized_evidence(
            resolution.get("_request_context") or message
        )
        if cls._normalized_evidence(destination_ref) not in combined:
            return None
        origin_in_request = cls._normalized_evidence(origin_ref) in combined
        home_alias = bool(re.search(r"\b(?:home|house)\b", combined))
        home_reference = bool(re.search(r"\b(?:home|house)\b", origin_ref, re.I))
        if not origin_in_request and not (home_alias and home_reference):
            return None
        return cls._parse_duration_minutes(quote)

    @staticmethod
    def _parse_duration_minutes(text: str) -> int | None:
        value = str(text or "").casefold()
        numbers = {"a": 1, "an": 1, "one": 1, "half": 0.5}

        def amount(raw: str) -> float:
            return numbers[raw] if raw in numbers else float(raw)

        hours = re.search(
            r"\b(a|an|one|half|\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)\b", value
        )
        minutes = re.search(
            r"\b(a|an|one|\d+(?:\.\d+)?)\s*-?\s*(?:minutes?|mins?|min|m)\b",
            value,
        )
        total = 0.0
        if hours:
            total += amount(hours.group(1)) * 60
        if minutes:
            total += amount(minutes.group(1))
        return round(total) if total > 0 else None

    @staticmethod
    def _clock_minutes(text: str) -> int | None:
        value = str(text or "")
        match = re.search(
            r"\b(?:at|by|around|before)\s+(\d{1,2})(?::(\d{2}))?\s*"
            r"(a\.m\.|p\.m\.|am|pm)?\b",
            value,
            re.I,
        )
        if not match:
            match = re.search(
                r"\b(\d{1,2}):(\d{2})\s*(a\.m\.|p\.m\.|am|pm)?\b",
                value,
                re.I,
            )
        if not match:
            return None
        hour = int(match.group(1))
        minute = int(match.group(2) or 0)
        meridiem = (match.group(3) or "").replace(".", "").casefold()
        if hour > 23 or minute > 59 or (meridiem and not 1 <= hour <= 12):
            return None
        if meridiem == "pm" and hour != 12:
            hour += 12
        elif meridiem == "am" and hour == 12:
            hour = 0
        return hour * 60 + minute

    @staticmethod
    def _format_clock(total_minutes: int, use_meridiem: bool) -> str:
        hour, minute = divmod(total_minutes % (24 * 60), 60)
        if use_meridiem:
            suffix = "AM" if hour < 12 else "PM"
            display_hour = hour % 12 or 12
            return f"{display_hour}:{minute:02d} {suffix}"
        return f"{hour % 12 or 12}:{minute:02d}"

    @staticmethod
    def _format_duration(total_minutes: int) -> str:
        hours, minutes = divmod(total_minutes, 60)
        if hours and minutes:
            return f"{hours} hours {minutes} minutes"
        if hours:
            return f"{hours} hour{'s' if hours != 1 else ''}"
        return f"{minutes} minutes"

    def _handle_initial_planning(
        self,
        message: str,
        history: list[dict[str, str]],
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
        route_resolution: dict[str, Any] | None = None,
    ) -> OrchestratorResponse:
        """Gather basic trip info: destination, dates, type, party."""
        actions_taken: list[str] = []

        if route_resolution and route_resolution.get("intent") == "plan":
            if route_resolution.get("clarification_needed"):
                return OrchestratorResponse(
                    message=(
                        "I found more than one possible place in the available "
                        "notes. Which starting point and destination did you mean?"
                    ),
                    needs_input=True,
                )
            route_origin = self._verified_place(
                route_resolution.get("origin"),
                route_resolution.get("origin_evidence"),
                route_resolution.get("_sources", {}),
            )
            route_destination = self._verified_place(
                route_resolution.get("destination"),
                route_resolution.get("destination_evidence"),
                route_resolution.get("_sources", {}),
            )
            if not route_origin or not route_destination:
                return OrchestratorResponse(
                    message=(
                        "I couldn't ground both places from the available "
                        "conversation or saved notes. What are the starting "
                        "point and destination?"
                    ),
                    needs_input=True,
                )

        # 1. Extract trip details from the user's message
        extraction = self._extractor.extract(message, self._trip, llm_call)
        if route_resolution and route_resolution.get("intent") == "plan":
            extraction["destination"] = route_destination
            additional = extraction.get("additional_info")
            if not isinstance(additional, dict):
                additional = {}
            additional["origin"] = route_origin
            extraction["additional_info"] = additional

        # 2. Create or merge into trip
        if self._trip is None:
            trip_id = str(uuid.uuid4())[:12]
            self._trip = Trip(
                trip_id=trip_id,
                name=extraction.get("name") or "Planned Trip",
                created_at=now_iso,
                updated_at=now_iso,
            )
        self._trip = TripExtractor.merge_into_trip(self._trip, extraction)

        discovery_enabled = self._is_open_ended_road_trip_discovery(
            message,
            extraction,
        )

        previous_discovery_question = None
        existing_state = self._trip.model_extra.get(DISCOVERY_KEY)
        if isinstance(existing_state, dict):
            previous_discovery_question = next_discovery_question(existing_state)

        merge_discovery_intake(
            self._trip.model_extra,
            message=message,
            extraction=extraction,
            answering=previous_discovery_question,
            discovery_enabled=discovery_enabled,
        )
        state = self._trip.model_extra.get(DISCOVERY_KEY)
        if isinstance(state, dict) and not state.get("origin"):
            origin = self._resolve_road_trip_origin()
            if origin:
                state["origin"] = origin
                self._trip.model_extra[DISCOVERY_KEY] = state

        discovery_state = self._trip.model_extra.get(DISCOVERY_KEY)
        if (
            isinstance(discovery_state, dict)
            and not self._trip.model_extra.get("road_trip_discovery_complete")
            and (
                self._is_open_ended_road_trip_discovery(message, extraction)
                or next_discovery_question(discovery_state) is not None
            )
        ):
            return self._handle_road_trip_discovery(
                llm_call=llm_call,
                now_iso=now_iso,
            )

        if self._is_direct_road_trip_request(message):
            self._trip.model_extra["direct_road_trip_request"] = message
        if route_resolution and route_resolution.get("intent") == "plan":
            self._trip.model_extra["direct_road_trip_request"] = message
            self._trip.model_extra["origin"] = route_origin
            self._trip.destination = route_destination

        direct_road_trip_request = self._trip.model_extra.get(
            "direct_road_trip_request"
        )
        if direct_road_trip_request:
            direct_details = self._parse_direct_road_trip_request(
                direct_road_trip_request
            )
            if self._trip.model_extra.get("route_endpoints_verified"):
                direct_details.pop("origin", None)
                direct_details.pop("destination", None)
            self._trip.model_extra.update(direct_details)
            if direct_details.get("destination"):
                self._trip.destination = direct_details["destination"]
        if route_resolution and route_resolution.get("intent") == "plan":
            self._trip.model_extra["origin"] = route_origin
            self._trip.destination = route_destination
            self._trip.model_extra["route_endpoints_verified"] = True

        # 3. Determine phase after merge
        self._trip.phase = self._determine_phase().value
        self._store.save_trip(self._trip)

        # 4. Check what's still missing
        missing = get_missing_fields(self._trip)

        if direct_road_trip_request and not missing:
            return self._handle_road_trip(
                f"{direct_road_trip_request}\n{message}",
                llm_call,
                rag_search,
                skill_registry,
                now_iso,
            )

        # 5. If we have enough for initial setup, create calendar + todos
        # These write to the user's real calendar and todo store without
        # asking, so the operator can turn them off.
        if not missing and self._config.auto_create_artifacts:
            actions_taken = self._create_initial_artifacts(skill_registry)

        # 6. Generate response
        if missing:
            response_text = self._extractor.generate_followup(
                self._trip, missing, llm_call
            )
            return OrchestratorResponse(
                message=response_text,
                actions_taken=actions_taken,
                needs_input=True,
            )
        else:
            # Phase is complete — generate confirmation
            # Schedule check-ins now that we have dates
            scheduled = self.schedule_checkins(now_iso)
            if scheduled:
                actions_taken.append(
                    f"Scheduled {len(scheduled)} check-ins: {', '.join(scheduled)}"
                )
            response_text = self._build_confirmation(actions_taken)
            return OrchestratorResponse(
                message=response_text,
                actions_taken=actions_taken,
            )

    @staticmethod
    def _is_direct_road_trip_request(message: str) -> bool:
        lowered = message.lower()
        return "road trip" in lowered and any(
            term in lowered for term in ("plan", "schedule", "itinerary")
        )

    @staticmethod
    def _is_overnight_boundary_edit(message: str) -> bool:
        lowered = (message or "").casefold()
        names_a_night = re.search(
            r"\b(?:first|second|third|fourth|fifth|\d+(?:st|nd|rd|th)?)"
            r"[\s-]+(?:over)?night\b",
            lowered,
        ) or re.search(r"\bnight\s+of\s+", lowered)
        changes_location = re.search(
            r"\b(?:move|change|shift|stop|stay)\b", lowered
        ) and re.search(r"\b(?:to|in|at|near|around)\s+\w", lowered)
        return bool(names_a_night and changes_location)

    @staticmethod
    def _is_dated_drive_time_edit(message: str) -> bool:
        text = (message or "").casefold()
        has_date = bool(
            re.search(r"\b\d{4}-\d{2}-\d{2}\b", text)
            or re.search(
                r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|"
                r"may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
                r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+\d{1,2}\b",
                text,
            )
        )
        has_hours = bool(re.search(r"\b\d+(?:\.\d+)?\s*(?:hours?|hrs?)\b", text))
        has_change = bool(re.search(r"\b(?:less|reduce|shorter|cut)\b", text))
        return has_date and has_hours and has_change

    @staticmethod
    def _is_day_driving_increase_edit(message: str) -> bool:
        text = (message or "").casefold()
        has_selector = bool(
            re.search(
                r"\b(?:(?:first|second|third|fourth|fifth)\s+"
                r"(?:driving\s+)?day|\d+(?:st|nd|rd|th)\s+"
                r"(?:driving\s+)?day|day\s+(?:\d+|one|two|three|four|"
                r"five|first|second|third|fourth|fifth))\b",
                text,
            )
            or re.search(r"\b\d{4}-\d{2}-\d{2}\b", text)
            or re.search(
                r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|"
                r"may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
                r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+\d{1,2}\b",
                text,
            )
        )
        has_increase = bool(
            re.search(
                r"\b(?:longer|farther|further|more|increase|extend|another|extra)\b",
                text,
            )
        )
        return has_selector and has_increase

    @staticmethod
    def _is_stop_time_edit(message: str) -> bool:
        text = (message or "").casefold()
        has_stop_subject = bool(re.search(
            r"\b(?:breakfast|lunch|dinner|snack|break|rest stop|rest break)\b",
            text,
        ))
        names_break_location = bool(re.search(
            r"\b(?:there(?:'s| is)\s+(?:a|an|the)?\s*\w+.*?\d+(?:\.\d+)?\s+miles?\s+down|"
            r"don't\s+want\s+to\s+stop\s+in\s+|do\s+not\s+want\s+to\s+stop\s+in\s+)",
            text,
        ))
        has_time_or_move = bool(re.search(
            r"\b(?:move|shift|earlier|later|sooner|push\s+on|stop\s+there)\b"
            r"|\b\d+(?:\.\d+)?\s*(?:hours?|hrs?|minutes?|mins?)\b",
            text,
        ))
        return bool((has_stop_subject or names_break_location) and has_time_or_move)

    def _maybe_answer_candidate_route(
        self,
        message: str,
        skill_registry: Any = None,
    ) -> OrchestratorResponse | None:
        """Record a persisted 1/2/3 candidate selection."""
        if self._trip is None:
            return None
        candidates = self._trip.model_extra.get("road_trip_candidates")
        if not isinstance(candidates, list) or not candidates:
            return None
        if self._trip.model_extra.get("road_trip_candidate_selected") is not None:
            return None

        lowered = str(message or "").strip().casefold()
        match = re.fullmatch(r"(?:route\s*)?([1-3])(?:[.)])?", lowered)
        if not match:
            return None

        index = int(match.group(1)) - 1
        if index >= len(candidates):
            return None
        selected = candidates[index]
        if not bool(selected.get("feasible")):
            return OrchestratorResponse(
                message=(
                    f"Route {index + 1} exceeds the current driving budget. "
                    "Choose a feasible route, or add more days."
                ),
                needs_input=True,
            )

        self._trip.model_extra["road_trip_candidate_selected"] = {
            "index": index + 1,
            **selected,
        }
        try:
            origin = str(
                self._trip.model_extra.get(DISCOVERY_KEY, {}).get("origin")
                or ""
            )
            must_visit = [
                str(name).strip()
                for name in self._trip.model_extra.get(DISCOVERY_KEY, {}).get(
                    "must_visit", []
                )
                if str(name).strip()
            ]
            shape = build_route_shape_comparison(
                origin=origin,
                destination=str(selected.get("destination") or ""),
                destination_lat=float(selected.get("destination_lat") or 0),
                destination_lon=float(selected.get("destination_lon") or 0),
                geocoding_service=self._geocoding(),
                routing_service=self._routing(),
                via_points=must_visit,
            )
            self._trip.model_extra["road_trip_route_shape"] = {
                "outbound_miles": shape.outbound_miles,
                "outbound_hours": shape.outbound_hours,
                "return_miles": shape.return_miles,
                "return_hours": shape.return_hours,
                "out_and_back_miles": shape.out_and_back_miles,
                "out_and_back_hours": shape.out_and_back_hours,
                "loop_miles": shape.loop_miles,
                "loop_hours": shape.loop_hours,
                "loop_available": shape.loop_available,
                "border_crossing": shape.border_crossing,
                "default_shape": shape.default_shape,
                "loop_return_via_points": shape.loop_return_via_points,
            }
        except Exception as exc:
            logger.warning("Road-trip route shape comparison unavailable: %s", exc)
            self._trip.model_extra["road_trip_route_shape"] = {
                "loop_available": False,
                "border_crossing": False,
                "default_shape": "out-and-back",
            }
        self._trip.model_extra["road_trip_route_shape_pending"] = "choose"
        self._store.save_trip(self._trip)

        shape = self._trip.model_extra["road_trip_route_shape"]
        if shape.get("loop_available"):
            return OrchestratorResponse(
                message=(
                    f"Selected route {index + 1}: **{selected.get('label')}** "
                    f"via {selected.get('destination')}.\n\n"
                    f"Choose a route shape: **out-and-back** "
                    f"(about {shape.get('out_and_back_miles', 0):g} miles) "
                    f"or **loop** "
                    f"(about {shape.get('loop_miles', 0):g} miles). "
                    f"Your current default is out-and-back."
                ),
                needs_input=True,
            )
        selected["route_shape"] = "out-and-back"
        self._trip.model_extra["road_trip_route_shape_selected"] = "out-and-back"
        self._trip.model_extra["road_trip_route_shape_pending"] = None
        handoff = self._handoff_selected_candidate(
            skill_registry=skill_registry,
        )
        if handoff is not None:
            return handoff
        return OrchestratorResponse(
            message=(
                f"Selected route {index + 1}: **{selected.get('label')}** "
                f"via {selected.get('destination')}.\n\n"
                "No distinct measured loop route was found, so the "
                "route shape is **out-and-back**."
            ),
            needs_input=False,
        )

    def _maybe_answer_route_shape(
        self,
        message: str,
        *,
        skill_registry: Any = None,
    ) -> OrchestratorResponse | None:
        """Resolve out-and-back, loop, and border confirmation choices."""
        if self._trip is None:
            return None
        pending = self._trip.model_extra.get("road_trip_route_shape_pending")
        if pending not in {"choose", "border-confirm"}:
            return None

        lowered = str(message or "").strip().casefold()
        shape = self._trip.model_extra.get("road_trip_route_shape") or {}

        if pending == "border-confirm":
            if re.search(r"\b(?:yes|confirm|ok|correct|go ahead)\b", lowered):
                self._trip.model_extra["road_trip_route_shape_selected"] = "loop"
                selected = self._trip.model_extra.get(
                    "road_trip_candidate_selected",
                )
                if isinstance(selected, dict):
                    selected["route_shape"] = "loop"
                self._trip.model_extra["road_trip_border_confirmed"] = True
                self._trip.model_extra["road_trip_route_shape_pending"] = None
                handoff = self._handoff_selected_candidate(
                    skill_registry=skill_registry,
                )
                if handoff is not None:
                    return handoff
            if re.search(r"\b(?:no|cancel|nevermind|never mind|out-and-back)\b", lowered):
                self._trip.model_extra["road_trip_route_shape_selected"] = "out-and-back"
                selected = self._trip.model_extra.get(
                    "road_trip_candidate_selected",
                )
                if isinstance(selected, dict):
                    selected["route_shape"] = "out-and-back"
                self._trip.model_extra["road_trip_border_confirmed"] = False
                self._trip.model_extra["road_trip_route_shape_pending"] = None
                handoff = self._handoff_selected_candidate(
                    skill_registry=skill_registry,
                )
                if handoff is not None:
                    return handoff
            return OrchestratorResponse(
                message="Should I use the loop, or keep the out-and-back route?",
                needs_input=True,
            )

        if re.search(r"\bout[- ]and[- ]back|same route|return (?:the )?same\b", lowered):
            self._trip.model_extra["road_trip_route_shape_selected"] = "out-and-back"
            selected = self._trip.model_extra.get("road_trip_candidate_selected")
            if isinstance(selected, dict):
                selected["route_shape"] = "out-and-back"
            self._trip.model_extra["road_trip_route_shape_pending"] = None
            handoff = self._handoff_selected_candidate(
                skill_registry=skill_registry,
            )
            if handoff is not None:
                return handoff
            return OrchestratorResponse(
                message="Using an out-and-back route.",
                needs_input=False,
            )

        if re.search(r"\bloop\b", lowered):
            if not shape.get("loop_available"):
                return OrchestratorResponse(
                    message="I could not verify a distinct measured loop. Using out-and-back is safer.",
                    needs_input=True,
                )
            if shape.get("border_crossing"):
                self._trip.model_extra["road_trip_route_shape_pending"] = "border-confirm"
                return OrchestratorResponse(
                    message=(
                        "This loop may cross the origin and destination country boundary. "
                        "Do you confirm that you want the loop route?"
                    ),
                    needs_input=True,
                )
            self._trip.model_extra["road_trip_route_shape_selected"] = "loop"
            selected = self._trip.model_extra.get("road_trip_candidate_selected")
            if isinstance(selected, dict):
                selected["route_shape"] = "loop"
            self._trip.model_extra["road_trip_route_shape_pending"] = None
            handoff = self._handoff_selected_candidate(
                skill_registry=skill_registry,
            )
            if handoff is not None:
                return handoff

        return OrchestratorResponse(
            message="Choose **out-and-back** or **loop**.",
            needs_input=True,
        )

    def _maybe_answer_attraction_preferences(
        self,
        message: str,
        skill_registry: Any = None,
    ) -> OrchestratorResponse | None:
        """Re-rank or reject persisted attraction choices and re-fit them."""
        if self._trip is None:
            return None
        segments = self._trip.model_extra.get("road_trip_segments")
        if not isinstance(segments, list) or not segments:
            return None
        text = str(message or "").strip()
        lowered = text.casefold()
        if not re.search(
            r"\b(?:rank|prefer|priority|reject|skip|remove|not interested|no attractions?)\b",
            lowered,
        ):
            return None

        preferences = self._trip.model_extra.setdefault(
            "road_trip_attraction_preferences",
            {"ranked_names": [], "rejected_names": []},
        )
        if not isinstance(preferences, dict):
            preferences = {"ranked_names": [], "rejected_names": []}
            self._trip.model_extra["road_trip_attraction_preferences"] = preferences
        ranked = [
            str(name).strip()
            for name in preferences.setdefault("ranked_names", [])
            if str(name).strip()
        ]
        rejected = [
            str(name).strip()
            for name in preferences.setdefault("rejected_names", [])
            if str(name).strip()
        ]

        reject_match = re.search(
            r"\b(?:reject|skip|remove|not interested in)\s+(.+)",
            text,
            re.I,
        )
        if reject_match:
            names = [
                name.strip(" .")
                for name in re.split(r"\s*(?:,| and | & )\s*", reject_match.group(1))
                if name.strip(" .")
            ]
            for name in names:
                if name.casefold() not in {item.casefold() for item in rejected}:
                    rejected.append(name)

        rank_match = re.search(
            r"\b(?:rank|prefer|priority)\s*(?:attractions?\s*)?(?:as\s*)?"
            r"(.+?)(?=;|\breject\b|\bskip\b|\bremove\b|\bnot interested\b|$)",
            text,
            re.I,
        )
        if rank_match:
            names = [
                name.strip(" .")
                for name in re.split(r"\s*(?:,|>| then | -> | and | & )\s*", rank_match.group(1))
                if name.strip(" .")
            ]
            ranked = names

        existing_options: list[dict[str, Any]] = []
        for segment in segments:
            for attraction in segment.get("attractions") or []:
                if isinstance(attraction, dict):
                    existing_options.append(dict(attraction))
            for attraction in segment.get("deferred_attractions") or []:
                if isinstance(attraction, dict):
                    existing_options.append(dict(attraction))

        unique: list[dict[str, Any]] = []
        seen: set[str] = set()
        for option in existing_options:
            name = str(option.get("name") or "").strip()
            key = name.casefold()
            if name and key not in seen:
                seen.add(key)
                unique.append(option)

        reranked = apply_attraction_preferences(
            unique,
            ranked_names=ranked,
            rejected_names=rejected,
        )
        discovery = self._trip.model_extra.get(DISCOVERY_KEY) or {}
        duration_days = int(discovery.get("duration_days") or 1)
        driving_share = float(
            discovery.get("driving_share")
            or getattr(self._config, "driving_share", 0.75)
        )
        fit = fit_attractions(
            reranked,
            duration_days=duration_days,
            driving_share=driving_share,
            dwell_hours_per_attraction=float(
                getattr(self._config, "attraction_visit_hours", 1.5)
            ),
        )

        if segments:
            segments[0]["attractions"] = [
                dict(item) for item in fit.selected
            ]
            segments[0]["deferred_attractions"] = [
                dict(item) for item in fit.deferred
            ]
            for segment in segments[1:]:
                segment["attractions"] = []
                segment["deferred_attractions"] = []
        preferences["ranked_names"] = ranked
        preferences["rejected_names"] = rejected
        self._trip.model_extra["road_trip_attraction_preferences"] = preferences
        self._trip.model_extra["road_trip_segments"] = segments
        self._trip.model_extra["road_trip_attraction_fit"] = {
            "available_hours": fit.available_hours,
            "dwell_hours_per_attraction": fit.dwell_hours_per_attraction,
            "selected_count": len(fit.selected),
            "deferred_count": len(fit.deferred),
            "feasible": fit.feasible,
        }
        self._store.save_trip(self._trip)

        handoff = self._handoff_selected_candidate(
            skill_registry=skill_registry,
        )
        if handoff is not None:
            return handoff

        selected_names = [
            str(item.get("name") or "").strip()
            for item in fit.selected
        ]
        deferred_names = [
            str(item.get("name") or "").strip()
            for item in fit.deferred
        ]
        return OrchestratorResponse(
            message=(
                f"Updated the attraction preference list.\n\n"
                f"- Fits: {', '.join(selected_names) if selected_names else 'none'}\n"
                f"- Deferred: {', '.join(deferred_names) if deferred_names else 'none'}\n"
                f"- Available attraction time: {fit.available_hours:.1f} hours"
            ),
            needs_input=False,
        )

    def _capture_manual_reservation(
        self,
        message: str,
    ) -> OrchestratorResponse | None:
        """Capture a manually stated booking as an unconfirmed candidate."""
        if self._trip is None:
            return None
        lowered = str(message or "").casefold()
        status_statement = re.search(
            r"\b(?:bookings?\s+(?:are\s+)?(?:complete|done|finished|sorted)"
            r"|done\s+(?:with\s+)?(?:the\s+)?bookings?"
            r"|all\s+(?:bookings?\s+)?(?:done|set|complete|sorted))\b",
            lowered,
        )
        status_flights = re.search(
            r"\b(?:we|we've|i)\s+(?:have\s+)?booked\s+(?:the\s+)?flights?\b",
            lowered,
        )
        if status_statement or status_flights:
            return None
        capture_cue = re.search(
            r"\b(?:i booked|we booked|reservation(?: number)?|confirmation(?: number)?|"
            r"booking confirmation|hotel confirmation|flight confirmation)\b",
            lowered,
        )
        if not capture_cue:
            return None
        reservation = self._extractor.parse_manual_reservation(
            self._trip,
            message,
            source="manual",
        )
        if reservation is None:
            return None
        reservation = self._store.save_reservation(reservation)
        self._trip.reservations.append(reservation)
        pending = self._trip.model_extra.setdefault(
            "pending_reservation_ids",
            [],
        )
        if not isinstance(pending, list):
            pending = []
        if reservation.reservation_id not in pending:
            pending.append(reservation.reservation_id)
        self._trip.model_extra["pending_reservation_ids"] = pending
        self._store.save_trip(self._trip)
        return OrchestratorResponse(
            message=(
                f"I found a possible **{reservation.reservation_type.value}** "
                f"reservation.\n\n"
                f"Name: {reservation.name or 'Not provided'}\n"
                f"Confirmation: {reservation.confirmation_number or 'Not provided'}\n"
                f"Is this a confirmed, active reservation?"
            ),
            needs_input=True,
        )

    def _capture_reservation_candidates(
        self,
        candidates: list,
        *,
        source: str,
    ) -> list:
        """Persist extracted candidates as unconfirmed reservations."""
        if self._trip is None:
            return []
        pending = self._trip.model_extra.setdefault(
            "pending_reservation_ids",
            [],
        )
        if not isinstance(pending, list):
            pending = []
        stored: list = []
        for reservation in candidates:
            if getattr(reservation, "source", "") != source:
                reservation.source = source
            saved = self._store.save_reservation(reservation)
            self._trip.reservations.append(saved)
            if saved.reservation_id not in pending:
                pending.append(saved.reservation_id)
            stored.append(saved)
        self._trip.model_extra["pending_reservation_ids"] = pending
        self._store.save_trip(self._trip)
        return stored

    def _answer_pending_reservation(
        self,
        message: str,
    ) -> OrchestratorResponse | None:
        """Confirm or discard pending reservation candidates."""
        if self._trip is None:
            return None
        pending = self._trip.model_extra.get("pending_reservation_ids")
        if not isinstance(pending, list) or not pending:
            return None
        lowered = str(message or "").strip().casefold()
        if not re.search(r"\b(?:yes|confirm|confirmed|correct|active|booked)\b", lowered) \
                and not re.search(r"\b(?:no|discard|cancel|not a reservation|incorrect)\b", lowered):
            return None

        confirmed = bool(re.search(
            r"\b(?:yes|confirm|confirmed|correct|active|booked)\b",
            lowered,
        ))
        changed: list[str] = []
        from src.plugins.orchestrators.vacation.models import (
            ReservationStatus,
        )
        for reservation_id in list(pending):
            if confirmed:
                reservation = self._store.confirm_reservation(
                    reservation_id,
                    status=ReservationStatus.BOOKED,
                )
                if reservation is not None:
                    changed.append(reservation.name or reservation.reservation_type.value)
                    for index, in_memory in enumerate(
                        list(self._trip.reservations)
                    ):
                        if in_memory.reservation_id == reservation_id:
                            self._trip.reservations[index] = reservation
                            break
            else:
                self._store.delete_reservation(reservation_id)
                for index, reservation in enumerate(list(self._trip.reservations)):
                    if reservation.reservation_id == reservation_id:
                        del self._trip.reservations[index]
                        break
                changed.append(reservation_id)
        self._trip.model_extra["pending_reservation_ids"] = []
        self._store.save_trip(self._trip)
        if confirmed:
            names = ", ".join(changed) if changed else "the reservation"
            return OrchestratorResponse(
                message=f"Confirmed and stored: {names}.",
                needs_input=False,
            )
        return OrchestratorResponse(
            message="Discarded the unconfirmed reservation candidate.",
            needs_input=False,
        )

    @staticmethod
    def _parse_direct_road_trip_request(message: str) -> dict[str, Any]:
        details: dict[str, Any] = {}
        endpoints = re.search(
            r"\bfrom\s+(?P<origin>.+?)\s+to\s+(?P<destination>.+?)"
            r"(?=\s+(?:via|i need|i want|do not|don't|show|depart|leave|"
            r"no more than|at most)|[.!?;]|$)",
            message,
            re.IGNORECASE,
        )
        if endpoints:
            details["origin"] = endpoints.group("origin").strip(" ,")
            details["destination"] = endpoints.group("destination").strip(" ,")

        via = re.search(
            r"\bvia\s+(?P<location>.+?)"
            r"(?=\s+(?:i need|i want|do not|don't|show|depart|leave|"
            r"no more than|at most)|[.!?;]|$)",
            message,
            re.IGNORECASE,
        )
        if via:
            details["via_points"] = [via.group("location").strip(" ,")]

        hours = re.search(
            r"(?:no more than|at most|maximum(?: of)?|up to|more than)\s*"
            r"(?P<value>\d+(?:\.\d+)?)\s*(?:driving\s+)?hours?\b",
            message,
            re.IGNORECASE,
        )
        if hours:
            details["max_daily_driving_hours"] = float(hours.group("value"))

        days = re.search(
            r"(?:no more than|at most|maximum(?: of)?|up to|more than)\s*"
            r"(?P<value>\d+)\s*(?:driving\s+)?days?\b",
            message,
            re.IGNORECASE,
        )
        if days:
            details["max_driving_days"] = int(days.group("value"))

        return details

    def _execute_segment_chain(
        self,
        *,
        skill: Any,
        origin: str,
        destination: str,
        stops: list[str],
        travel_date: str,
        start_at: str,
        max_driving_days: int,
        dwell_hours: float,
        side: str,
        via_points: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], str, str] | tuple[None, str, str]:
        """Execute one ordered segment chain and carry arrival clocks forward."""
        specs = build_segment_chain(
            origin=origin,
            destination=destination,
            stops=stops,
            travel_date=travel_date,
            start_at=start_at,
            dwell_hours=dwell_hours,
        )
        completed: list[dict[str, Any]] = []
        next_date = travel_date
        next_start = start_at

        for spec in specs:
            result = skill.execute(
                action="plan",
                origin=spec.origin,
                destination=spec.destination,
                travel_date=next_date,
                start_at=next_start,
                max_driving_days=max_driving_days,
                via_points=list(via_points or []),
            )
            if not result.get("success"):
                return None, next_date, next_start
            plan = result.get("data") or {}
            completed.append({
                "side": side,
                "origin": spec.origin,
                "destination": spec.destination,
                "travel_date": next_date,
                "start_at": next_start,
                "dwell_after_hours": spec.dwell_after_hours,
                "plan": plan,
            })
            next_date, next_start = next_segment_start(
                plan,
                dwell_hours=spec.dwell_after_hours,
                fallback_date=next_date,
                fallback_start_at=next_start,
            )

        return completed, next_date, next_start

    def _handoff_selected_candidate(
        self,
        *,
        skill_registry: Any,
    ) -> OrchestratorResponse | None:
        """Hand a selected candidate to the Road Trip skill as two persisted legs."""
        if skill_registry is None or self._trip is None:
            return None
        skill = skill_registry.get("road_trip_planner")
        if skill is None:
            return None

        selected = self._trip.model_extra.get("road_trip_candidate_selected")
        discovery = self._trip.model_extra.get(DISCOVERY_KEY)
        if not isinstance(selected, dict) or not isinstance(discovery, dict):
            return None
        route_shape = str(
            selected.get("route_shape")
            or self._trip.model_extra.get("road_trip_route_shape_selected")
            or "out-and-back"
        )

        origin = str(discovery.get("origin") or "").strip()
        destination = str(selected.get("destination") or "").strip()
        if not origin or not destination:
            return OrchestratorResponse(
                message="I could not hand off the route because an origin or destination is missing.",
                needs_input=True,
            )

        daily_hours = float(
            self._trip.model_extra.get("max_daily_driving_hours")
            or 8.0
        )
        one_way_hours = float(selected.get("one_way_hours") or 0.0)
        segment_days = max(
            1,
            int(one_way_hours / daily_hours)
            + (1 if one_way_hours % daily_hours > 0.001 else 0),
        )
        travel_date = str(self._trip.start_date or "TBD")
        must_visit = [
            str(name).strip()
            for name in discovery.get("must_visit", [])
            if str(name).strip()
        ]
        dwell_hours = float(self._config.attraction_visit_hours)

        outbound_probe = skill.execute(
            action="plan",
            origin=origin,
            destination=destination,
            travel_date=travel_date,
            max_driving_days=segment_days,
            via_points=must_visit,
        )
        if not outbound_probe.get("success"):
            return OrchestratorResponse(
                message=str(
                    outbound_probe.get("output")
                    or "I could not create the outbound road-trip segment."
                ),
                needs_input=True,
            )

        outbound_attractions = skill.execute(action="suggest_attractions")
        outbound_options = []
        if outbound_attractions.get("success"):
            attraction_data = outbound_attractions.get("data") or {}
            outbound_options = [
                {"name": str(line)}
                for line in (attraction_data.get("lines") or [])
                if str(line).strip()
            ]

        driving_share = float(discovery.get("driving_share") or self._config.driving_share)
        outbound_fit = fit_attractions(
            outbound_options,
            duration_days=int(discovery.get("duration_days") or 1),
            driving_share=driving_share,
            dwell_hours_per_attraction=dwell_hours,
        )

        outbound_stops = [
            *must_visit,
            *[str(item.get("name") or "").strip() for item in outbound_fit.selected],
        ]
        outbound_segments, return_date, return_start = self._execute_segment_chain(
            skill=skill,
            origin=origin,
            destination=destination,
            stops=outbound_stops,
            travel_date=travel_date,
            start_at="08:00",
            max_driving_days=segment_days,
            dwell_hours=dwell_hours,
            side="outbound",
        )
        if outbound_segments is None:
            return OrchestratorResponse(
                message=str(
                    outbound_probe.get("output")
                    or "I could not execute the outbound segment chain."
                ),
                needs_input=True,
            )

        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", return_date):
            try:
                return_date = (
                    datetime.fromisoformat(return_date).date() + timedelta(days=1)
                ).isoformat()
            except ValueError:
                pass
        return_start = "08:00"

        inbound_probe = skill.execute(
            action="plan",
            origin=destination,
            destination=origin,
            travel_date=return_date,
            start_at=return_start,
            max_driving_days=segment_days,
            via_points=list(reversed(must_visit)),
        )
        if not inbound_probe.get("success"):
            return OrchestratorResponse(
                message=str(
                    inbound_probe.get("output")
                    or "I created the outbound leg, but could not create the return leg."
                ),
                needs_input=True,
            )

        inbound_attractions = skill.execute(action="suggest_attractions")
        inbound_options = []
        if inbound_attractions.get("success"):
            attraction_data = inbound_attractions.get("data") or {}
            inbound_options = [
                {"name": str(line)}
                for line in (attraction_data.get("lines") or [])
                if str(line).strip()
            ]

        inbound_fit = fit_attractions(
            inbound_options,
            duration_days=int(discovery.get("duration_days") or 1),
            driving_share=driving_share,
            dwell_hours_per_attraction=dwell_hours,
        )
        return_stops = [
            *list(reversed(must_visit)),
            *[str(item.get("name") or "").strip() for item in inbound_fit.selected],
        ]
        inbound_segments, _, _ = self._execute_segment_chain(
            skill=skill,
            origin=destination,
            destination=origin,
            stops=return_stops,
            travel_date=return_date,
            start_at=return_start,
            max_driving_days=segment_days,
            dwell_hours=dwell_hours,
            side="return",
            via_points=(
                list(
                    (self._trip.model_extra.get("road_trip_route_shape") or {})
                    .get("loop_return_via_points", [])
                )
                if route_shape == "loop"
                else []
            ),
        )
        if inbound_segments is None:
            return OrchestratorResponse(
                message="I created the outbound chain, but could not execute the return segment chain.",
                needs_input=True,
            )

        segments = outbound_segments + inbound_segments
        segments[0]["attractions"] = [
            dict(item) for item in outbound_fit.selected
        ]
        segments[0]["deferred_attractions"] = [
            dict(item) for item in outbound_fit.deferred
        ]
        segments[len(outbound_segments)]["attractions"] = [
            dict(item) for item in inbound_fit.selected
        ]
        segments[len(outbound_segments)]["deferred_attractions"] = [
            dict(item) for item in inbound_fit.deferred
        ]
        for segment in segments:
            segment["route_shape"] = route_shape
        self._trip.model_extra["road_trip_segments"] = segments
        selected_attractions = [
            dict(item)
            for item in (
                outbound_fit.selected + inbound_fit.selected
            )
        ]
        trip_fit = calculate_trip_fit(
            duration_days=int(discovery.get("duration_days") or 1),
            daily_drive_hours=daily_hours,
            driving_share=driving_share,
            segments=segments,
            selected_attractions=selected_attractions,
            dwell_hours_per_attraction=dwell_hours,
        )
        self._trip.model_extra["road_trip_final_fit"] = {
            "duration_days": trip_fit.duration_days,
            "driving_hours": trip_fit.driving_hours,
            "driving_budget_hours": trip_fit.driving_budget_hours,
            "attraction_hours": trip_fit.attraction_hours,
            "attraction_budget_hours": trip_fit.attraction_budget_hours,
            "dwell_hours": trip_fit.dwell_hours,
            "feasible": trip_fit.feasible,
            "details": trip_fit.details,
        }
        self._trip.model_extra["road_trip_attraction_fit"] = {
            "available_hours": outbound_fit.available_hours,
            "dwell_hours_per_attraction": dwell_hours,
            "outbound_selected_count": len(outbound_fit.selected),
            "outbound_deferred_count": len(outbound_fit.deferred),
            "return_selected_count": len(inbound_fit.selected),
            "return_deferred_count": len(inbound_fit.deferred),
            "feasible": outbound_fit.feasible and inbound_fit.feasible,
        }
        self._trip.model_extra["road_trip_handoff_complete"] = True
        self._store.save_trip(self._trip)

        return OrchestratorResponse(
            message=(
                f"Created measured {route_shape} outbound and return segment chains:\n"
                f"1. **Outbound:** {origin} → {destination}\n"
                f"2. **Return:** {destination} → {origin}\n\n"
                f"Attraction fit: {len(outbound_fit.selected) + len(inbound_fit.selected)} "
                f"ranked stops fit within the available attraction time "
                f"({outbound_fit.available_hours:.1f} hours). "
                f"{len(outbound_fit.deferred) + len(inbound_fit.deferred)} are deferred.\n\n"
                f"Final fit: {'fits' if trip_fit.feasible else 'does not fit'} "
                f"{trip_fit.driving_hours:.1f}/{trip_fit.driving_budget_hours:.1f} driving hours "
                f"and {trip_fit.dwell_hours:.1f}/{trip_fit.attraction_budget_hours:.1f} attraction hours."
            ),
            needs_input=False,
        )

    def _is_open_ended_road_trip_discovery(
        self,
        message: str,
        extraction: dict[str, Any],
    ) -> bool:
        text = str(message or "")
        if re.search(
            r"\bfrom\s+.+?\s+to\s+.+",
            text,
            re.I,
        ):
            return False
        lowered = text.casefold()
        trip_type = str(extraction.get("trip_type") or "").casefold()
        transport = str(extraction.get("transport_mode") or "").casefold()
        has_discovery_cue = bool(
            re.search(r"\b(?:out\s+west|drive\s+west|westward|eastward|northward|southward)\b", lowered)
            or re.search(r"\b\d+\s*(?:day|days)\b", lowered)
            or re.search(r"\b(?:drive|road trip)\b", lowered)
        )
        return trip_type == "road_trip" or transport == "drive" or (
            "road trip" in lowered and has_discovery_cue
        )

    def _handle_road_trip_discovery(
        self,
        *,
        llm_call: Callable[..., str],
        now_iso: str,
    ) -> OrchestratorResponse | None:
        """Persist open-ended road-trip intake and return exactly one question."""
        if self._trip is None:
            return None

        state = self._trip.model_extra.get(DISCOVERY_KEY)
        if not isinstance(state, dict):
            return None

        question = next_discovery_question(state)
        if question:
            self._store.save_trip(self._trip)
            return OrchestratorResponse(
                message=question,
                needs_input=True,
            )

        daily_hours = float(
            self._trip.model_extra.get("max_daily_driving_hours")
            or 8.0
        )
        try:
            budget = calculate_distance_budget(
                int(state["duration_days"]),
                daily_hours,
                driving_share=float(state.get("driving_share", self._config.driving_share)),
                average_speed_mph=float(self._config.average_speed_mph),
            )
        except (TypeError, ValueError):
            return OrchestratorResponse(
                message="I could not build the trip distance budget from the values provided.",
                needs_input=True,
            )

        self._trip.model_extra["road_trip_distance_budget"] = {
            "duration_days": budget.duration_days,
            "driving_share": budget.driving_share,
            "daily_drive_hours": budget.daily_drive_hours,
            "average_speed_mph": budget.average_speed_mph,
            "driving_days": round(budget.driving_days, 2),
            "attraction_days": round(budget.attraction_days, 2),
            "driving_hours_each_way": round(budget.driving_hours_each_way, 2),
            "max_one_way_miles": round(budget.max_one_way_miles, 1),
            "shape": budget.shape,
        }
        self._trip.model_extra["road_trip_discovery_complete"] = True
        self._store.save_trip(self._trip)

        must_visit = state.get("must_visit") or []
        must_text = (
            "Must-see stops: " + ", ".join(must_visit) + "."
            if must_visit
            else "No must-see stops were added."
        )
        candidate_routes: list[Any] = []
        candidate_error = ""
        try:
            candidate_routes = build_candidate_routes(
                origin=str(state["origin"]),
                direction=str(state["direction_or_region"]),
                must_visit=[str(name) for name in must_visit],
                budget=budget,
                geocoding_service=self._geocoding(),
                routing_service=self._routing(),
            )
        except Exception as exc:
            logger.warning("Road-trip candidate discovery unavailable: %s", exc)
            candidate_error = " Measured candidate routing is unavailable; no route was claimed."

        if candidate_routes:
            self._trip.model_extra["road_trip_candidates"] = [
                {
                    "label": candidate.label,
                    "origin": candidate.origin,
                    "destination": candidate.destination,
                    "destination_lat": candidate.destination_lat,
                    "destination_lon": candidate.destination_lon,
                    "one_way_miles": candidate.one_way_miles,
                    "round_trip_miles": candidate.round_trip_miles,
                    "one_way_hours": candidate.one_way_hours,
                    "round_trip_hours": candidate.round_trip_hours,
                    "attraction_hours": candidate.attraction_hours,
                    "feasible": candidate.feasible,
                    "provider": candidate.provider,
                    "radius_km": candidate.radius_km,
                    "point_only": candidate.point_only,
                }
                for candidate in candidate_routes
            ]
            self._store.save_trip(self._trip)

        message = (
            f"For a {budget.duration_days}-day out-and-back road trip, "
            f"{budget.driving_share:.0%} of the available time is allocated to "
            f"driving and {1 - budget.driving_share:.0%} to attractions and stops.\n\n"
            f"- Maximum one-way distance: about {budget.max_one_way_miles:.0f} miles\n"
            f"- Driving time each way: about {budget.driving_hours_each_way:.1f} hours\n"
            f"- Driving share: {budget.driving_days:.1f} days\n"
            f"- Attraction/share time: {budget.attraction_days:.1f} days\n"
            f"- {must_text}"
            f"{candidate_error}"
        )
        if candidate_routes:
            message += "\n\n**Measured candidate routes:**"
            for index, candidate in enumerate(candidate_routes, start=1):
                status = "fits the budget" if candidate.feasible else "exceeds the budget"
                region_note = (
                    f" — 50 km inferred region"
                    if candidate.point_only
                    else ""
                )
                message += (
                    f"\n{index}. **{candidate.label}** via {candidate.destination} — "
                    f"{candidate.round_trip_miles:.0f} round-trip miles, "
                    f"{candidate.round_trip_hours:.1f} round-trip driving hours "
                    f"({status}){region_note}."
                )
            feasible_count = sum(1 for candidate in candidate_routes if candidate.feasible)
            if feasible_count:
                message += "\n\nWhich route should I use: 1, 2, or 3?"
            else:
                message += "\n\nNone of these directions fit within the current budget. "
                message += "Would you like more time, fewer stops, or a different direction?"
        return OrchestratorResponse(
            message=message,
            needs_input=True,
        )

    # -- Phase: Itinerary Building ------------------------------------------

    def _handle_itinerary_building(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Research destinations, check for itineraries, look up preferences,
        suggest excursions, and handle itinerary confirmation."""
        actions_taken: list[str] = []
        trip = self._trip

        # 1. Detect what the user wants in this phase
        intent = self._detect_itinerary_intent(message, llm_call)

        # 2. Route based on detected intent
        if intent == "provide_itinerary":
            return self._handle_provide_itinerary(
                message, llm_call, rag_search, skill_registry, now_iso
            )
        elif intent == "search_email":
            return self._handle_email_search(
                message, llm_call, skill_registry, now_iso
            )
        elif intent == "confirm":
            return self._handle_itinerary_confirm(
                message, llm_call, rag_search, skill_registry, now_iso
            )
        elif intent == "research":
            return self._handle_research(
                message, llm_call, rag_search, skill_registry, now_iso
            )
        else:
            # Default: comprehensive itinerary-building flow
            return self._handle_default_itinerary(
                message, llm_call, rag_search, skill_registry, now_iso
            )

    def _detect_itinerary_intent(
        self, message: str, llm_call: Callable[..., str]
    ) -> str:
        """Use LLM to detect what the user wants in the itinerary phase."""
        msg_lower = message.lower().strip()

        # Fast keyword detection before LLM call
        email_keywords = ["email", "check my mail", "inbox", "search email", "look in email"]
        confirm_keywords = ["confirm", "looks good", "that's correct", "yes that's right", "confirmed"]
        itinerary_keywords = ["itinerary", "here's the plan", "cruise line", "booking confirmation",
                              "here's our schedule", " ports of call", "we're booked"]

        for kw in email_keywords:
            if kw in msg_lower:
                return "search_email"
        for kw in confirm_keywords:
            if kw in msg_lower:
                return "confirm"
        for kw in itinerary_keywords:
            if kw in msg_lower:
                return "provide_itinerary"

        # Fall back to LLM for ambiguous messages
        prompt = f"""
The user is planning a trip to {self._trip.destination if self._trip else 'TBD'}.
They are in the itinerary-building phase.

User message: "{message}"

What does the user want to do?
- "provide_itinerary": sharing/pasting itinerary details or booking info
- "search_email": wants to check email for itinerary
- "research": wants to research destinations, excursions, activities
- "ask_question": has a question about the trip
- "confirm": confirming the itinerary is correct
- "other": general chat or unclear

Respond with JSON only: {{"intent": "..."}}
"""
        try:
            response = llm_call(prompt, system="Classify the user's intent. JSON only.")
            import json as _json
            result = _json.loads(response.strip().strip("`").replace("```json", "").replace("```", ""))
            return result.get("intent", "other")
        except Exception:
            return "other"

    def _handle_provide_itinerary(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """User is providing itinerary details (pasted or described)."""
        actions_taken: list[str] = []
        trip = self._trip

        # 1. If it's a cruise, extract ports of call
        ports_prompt = extract_ports_from_itinerary(trip, message)
        ports_response = llm_call(
            ports_prompt,
            system="Extract ports of call from itinerary text. JSON only.",
        )
        ports_data = self._extractor._parse_json(ports_response)
        ports_updates = TripExtractor.parse_ports_response(ports_data)

        # 2. Merge itinerary data into trip
        trip.model_extra["itinerary_raw"] = message
        trip.model_extra["itinerary_source"] = "user_input"
        trip.model_extra["itinerary_confirmed"] = True
        trip.itinerary_raw = message
        trip.itinerary_source = "user_input"
        if ports_updates.get("ports_of_call"):
            trip.ports_of_call = ports_updates["ports_of_call"]
        if ports_updates.get("dates_at_port"):
            trip.model_extra["dates_at_port"] = ports_updates["dates_at_port"]
        if ports_updates.get("port_windows"):
            trip.model_extra["port_windows"] = ports_updates["port_windows"]

        # 3. Now analyze preferences from RAG to suggest excursions
        preferences = self._gather_preferences(rag_search, llm_call)
        if preferences:
            trip.model_extra.update(TripExtractor.parse_preferences_response(preferences))

        # 4. Suggest excursions if we have ports
        excursion_suggestions = []
        if trip.ports_of_call and preferences:
            excursions = self._suggest_excursions_for_trip(
                trip, preferences, rag_search, llm_call
            )
            if excursions:
                excursion_suggestions = excursions
                trip.excursions = excursions
                actions_taken.append(f"Suggested {len(excursions)} excursions")

        # 5. Create todos for next steps
        todo_skill = skill_registry.get("todo_ops") if skill_registry else None
        if todo_skill:
            for todo in self._generate_itinerary_todos():
                try:
                    todo_skill.execute(**todo)
                    actions_taken.append(f"Created todo: {todo.get('title', '')}")
                except Exception as exc:
                    logger.debug("Failed to create todo: %s", exc)

        # 6. Save trip
        self._store.save_trip(trip)

        # 7. Build response
        response_text = self._build_itinerary_response(
            trip, excursion_suggestions, actions_taken
        )
        return OrchestratorResponse(
            message=response_text,
            actions_taken=actions_taken,
            needs_input=True,
        )

    def _handle_email_search(
        self,
        message: str,
        llm_call: Callable[..., str],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Search email for itinerary-related messages."""
        actions_taken: list[str] = []
        trip = self._trip

        email_skill = skill_registry.get("email_ops") if skill_registry else None
        if not email_skill:
            return OrchestratorResponse(
                message=(
                    "I don't have access to email search right now. "
                    "Could you paste the itinerary details instead, or "
                    "try again later?"
                ),
                needs_input=True,
            )

        # Search for itinerary-related emails
        search_terms = [
            f"{trip.destination}" if trip.destination else "",
            "itinerary",
            "booking confirmation",
            "cruise" if trip.trip_type == TripType.CRUISE else "",
            "flight" if trip.transport_mode == "fly" else "",
        ]
        search_query = " ".join(t for t in search_terms if t)

        try:
            result = email_skill.execute(
                action="search",
                criteria="SUBJECT",
                args=[search_query],
                max_messages=5,
            )
        except Exception as exc:
            logger.warning("Email search failed: %s", exc)
            return OrchestratorResponse(
                message=(
                    "I had trouble searching your email. Could you paste "
                    "the itinerary details directly?"
                ),
                needs_input=True,
            )

        if not result.get("success") or not result.get("data"):
            return OrchestratorResponse(
                message=(
                    f"I didn't find any emails matching '{search_query}'. "
                    "Could you paste the itinerary or booking confirmation?"
                ),
                needs_input=True,
            )

        # Use LLM to analyze email results for itinerary data
        email_output = result.get("output", "")
        analysis_prompt = analyze_email_itinerary(trip, email_output)
        analysis_response = llm_call(
            analysis_prompt,
            system="Analyze email results for travel itinerary data. JSON only.",
        )
        analysis_data = self._extractor._parse_json(analysis_response)

        # Parse and merge itinerary data
        itinerary_updates = TripExtractor.parse_itinerary_response(analysis_data)
        if itinerary_updates:
            trip.model_extra.update(itinerary_updates)
            if itinerary_updates.get("itinerary_raw"):
                trip.itinerary_raw = itinerary_updates["itinerary_raw"]
            if itinerary_updates.get("ports_of_call"):
                trip.ports_of_call = itinerary_updates["ports_of_call"]
            actions_taken.append("Extracted itinerary from email")
            self._store.save_trip(trip)

        reservation_candidates = self._extractor.parse_reservation_candidates(
            trip,
            analysis_data,
            source="email",
        )
        captured_reservations = self._capture_reservation_candidates(
            reservation_candidates,
            source="email",
        )
        if captured_reservations:
            actions_taken.append(
                f"Captured {len(captured_reservations)} reservation candidate(s)"
            )

        # Generate response
        if itinerary_updates.get("itinerary_confirmed"):
            summary = analysis_data.get("summary", "Itinerary found in email")
            ports = trip.ports_of_call
            response_parts = [f"**Found itinerary in email!**\n\n{summary}"]
            if ports:
                response_parts.append(f"\n**Ports of call:** {', '.join(ports)}")
            if captured_reservations:
                names = ", ".join(
                    reservation.name or reservation.reservation_type.value
                    for reservation in captured_reservations
                )
                response_parts.append(
                    f"\n**Reservation candidates:** {names}\n"
                    "Are these confirmed, active reservations?"
                )
            response_parts.append(
                "\nDoes this look right? I can start researching excursions "
                "and activities for each port."
            )
            return OrchestratorResponse(
                message="\n".join(response_parts),
                actions_taken=actions_taken,
                needs_input=True,
            )
        else:
            return OrchestratorResponse(
                message=(
                    "I found some emails but couldn't extract a clear itinerary. "
                    "Could you paste the booking confirmation or itinerary details?"
                ),
                actions_taken=actions_taken,
                needs_input=True,
            )

    def _handle_itinerary_confirm(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """User confirms the itinerary is correct — advance to research."""
        actions_taken: list[str] = []
        trip = self._trip

        # Mark itinerary as confirmed
        trip.model_extra["itinerary_confirmed"] = True
        self._store.save_trip(trip)

        # Schedule check-ins if not already done
        scheduled = self.schedule_checkins(now_iso)
        if scheduled:
            actions_taken.append(
                f"Scheduled {len(scheduled)} check-ins: {', '.join(scheduled)}"
            )

        # Gather preferences and suggest excursions
        preferences = self._gather_preferences(rag_search, llm_call)
        excursion_suggestions = []
        if trip.ports_of_call:
            excursion_suggestions = self._suggest_excursions_for_trip(
                trip, preferences or {}, rag_search, llm_call
            )
            if excursion_suggestions:
                trip.excursions = excursion_suggestions
                self._store.save_trip(trip)
                actions_taken.append(f"Suggested {len(excursion_suggestions)} excursions")

        # Create research todos
        todo_skill = skill_registry.get("todo_ops") if skill_registry else None
        if todo_skill:
            for todo in self._generate_research_todos():
                try:
                    todo_skill.execute(**todo)
                    actions_taken.append(f"Created todo: {todo.get('title', '')}")
                except Exception as exc:
                    logger.debug("Failed to create todo: %s", exc)

        response_text = self._build_itinerary_response(
            trip, excursion_suggestions, actions_taken
        )
        return OrchestratorResponse(
            message=response_text,
            actions_taken=actions_taken,
            needs_input=True,
        )

    def _handle_research(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """User wants to research destinations, excursions, etc."""
        if self._is_discovery_request(message):
            return self.discover_excursions(
                message,
                skill_registry=skill_registry,
                llm_call=llm_call,
            )

        context_pieces: list[tuple[str, str]] = []

        # 1. Search RAG for past trip notes
        if self._trip and self._trip.destination:
            try:
                rag_results = rag_search(f"{self._trip.destination} trip notes")
                if rag_results:
                    evidence_text = "\n".join(
                        getattr(r, "content", str(r)) for r in rag_results
                    )
                    context_pieces.append(("Past trip notes", evidence_text))
            except Exception as exc:
                logger.debug("RAG search for past trips failed: %s", exc)

        # 2. Search RAG for preferences
        try:
            pref_results = rag_search("travel preferences likes dislikes")
            if pref_results:
                pref_text = "\n".join(
                    getattr(r, "content", str(r)) for r in pref_results
                )
                context_pieces.append(("Travel preferences", pref_text))
        except Exception as exc:
            logger.debug("RAG search for preferences failed: %s", exc)

        # 3. Use LLM to analyze and suggest
        if context_pieces:
            rag_block = "\n\n---\n\n".join(
                f"### {label}\n{content}" for label, content in context_pieces
            )
            prompt = analyze_rag_context(
                self._trip, "Relevant knowledge base entries", rag_block, message
            )
            analysis = llm_call(
                prompt,
                system="You are a travel research assistant analyzing personal knowledge.",
            )
            return OrchestratorResponse(
                message=analysis,
                needs_input=True,
                context_for_llm=rag_block,
            )

        # 4. No RAG results — generic research prompt
        return OrchestratorResponse(
            message=(
                f"I don't have any past notes about "
                f"**{self._trip.destination}** yet.\n\n"
                "What would you like me to research? I can help with:\n"
                "- Excursions and activities at each port\n"
                "- Restaurants and local cuisine\n"
                "- Weather and packing advice\n"
                "- Visa and health requirements\n"
                "- Local customs and tips"
            ),
            needs_input=True,
        )

    def _handle_default_itinerary(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Default handler when intent is unclear — show status and options."""
        trip = self._trip
        parts = [
            f"Here's where we are with your **{trip.name}**:",
            f"- Destination: {trip.destination}",
            f"- Dates: {trip.start_date} to {trip.end_date}",
        ]
        if trip.ports_of_call:
            parts.append(f"- Ports: {', '.join(trip.ports_of_call)}")
        if trip.itinerary_raw:
            parts.append("- Itinerary: ✓ received")
        else:
            parts.append("- Itinerary: not yet received")

        parts.append("")
        parts.append("What would you like to do next?")
        parts.append("- **Paste your itinerary** or booking confirmation")
        parts.append("- **Check email** for itinerary")
        parts.append("- **Research** destinations and excursions")

        return OrchestratorResponse(
            message="\n".join(parts),
            needs_input=True,
        )

    # -- Itinerary helpers --------------------------------------------------

    def _gather_preferences(
        self,
        rag_search: Callable[..., Any],
        llm_call: Callable[..., str],
    ) -> dict[str, Any] | None:
        """Search RAG for past trips and preferences, analyze with LLM."""
        trip = self._trip
        past_notes = ""
        pref_notes = ""

        # Search for past trip notes
        try:
            # Search for general trip notes
            general_results = rag_search("trip vacation travel notes")
            if general_results:
                past_notes = "\n".join(
                    getattr(r, "content", str(r)) for r in general_results
                )
            # Also search for destination-specific notes
            if trip and trip.destination:
                dest_results = rag_search(f"{trip.destination} visited been to")
                if dest_results:
                    dest_text = "\n".join(
                        getattr(r, "content", str(r)) for r in dest_results
                    )
                    past_notes = f"{past_notes}\n\n---\n\n{dest_text}" if past_notes else dest_text
        except Exception as exc:
            logger.debug("RAG search for past trips failed: %s", exc)

        # Search for preferences
        try:
            pref_results = rag_search("travel preferences likes dislikes enjoy hate")
            if pref_results:
                pref_notes = "\n".join(
                    getattr(r, "content", str(r)) for r in pref_results
                )
        except Exception as exc:
            logger.debug("RAG search for preferences failed: %s", exc)

        if not past_notes and not pref_notes:
            return None

        prompt = analyze_preferences(trip, past_notes, pref_notes)
        response = llm_call(
            prompt,
            system="Analyze travel preferences from past trips. JSON only.",
        )
        return self._extractor._parse_json(response)

    def _suggest_excursions_for_trip(
        self,
        trip: Trip,
        preferences: dict[str, Any],
        rag_search: Callable[..., Any],
        llm_call: Callable[..., str],
    ) -> list[dict[str, Any]]:
        """Suggest excursions based on preferences and past behavior."""
        # Format preferences for prompt
        likes = preferences.get("likes", [])
        dislikes = preferences.get("dislikes", [])
        pref_text = "Likes: " + ", ".join(likes) if likes else "No preferences known"
        if dislikes:
            pref_text += "\nDislikes: " + ", ".join(dislikes)

        # Search for past excursions
        past_excursions = ""
        try:
            results = rag_search("excursions tours activities done visited")
            if results:
                past_excursions = "\n".join(
                    getattr(r, "content", str(r)) for r in results
                )
        except Exception:
            pass

        prompt = suggest_excursions(
            trip, trip.ports_of_call, pref_text, past_excursions
        )
        response = llm_call(
            prompt,
            system="Suggest excursions based on user preferences. JSON only.",
        )
        data = self._extractor._parse_json(response)
        return TripExtractor.parse_excursion_suggestions(data)

    def _generate_itinerary_todos(self) -> list[dict[str, str]]:
        """Generate todos after itinerary is received."""
        trip = self._trip
        if trip is None:
            return []

        todos: list[dict[str, str]] = []

        # Cruise: book excursions for each port
        if trip.trip_type == TripType.CRUISE and trip.ports_of_call:
            for port in trip.ports_of_call:
                decision = self.get_template_port_decision(port, trip)
                if decision and decision.get("action") == "stay_ship":
                    continue
                todos.append({
                    "action": "create",
                    "title": f"Research excursions at {port}",
                    "priority": "medium",
                })

        # Check visa requirements for all ports
        if trip.ports_of_call:
            todos.append({
                "action": "create",
                "title": f"Check visa requirements for: {', '.join(trip.ports_of_call)}",
                "priority": "high",
            })

        # Travel insurance
        todos.append({
            "action": "create",
            "title": "Purchase travel insurance",
            "priority": "medium",
        })

        return todos

    def _generate_research_todos(self) -> list[dict[str, str]]:
        """Generate todos after itinerary confirmation."""
        trip = self._trip
        if trip is None:
            return []

        todos: list[dict[str, str]] = []

        if trip.ports_of_call:
            for port in trip.ports_of_call[:3]:  # Limit to first 3 ports
                todos.append({
                    "action": "create",
                    "title": f"Book excursion at {port}",
                    "priority": "medium",
                })

        return todos

    def _build_itinerary_response(
        self,
        trip: Trip,
        excursion_suggestions: list[dict[str, Any]],
        actions_taken: list[str],
    ) -> str:
        """Build a response after itinerary processing."""
        parts = [f"**{trip.name}** — itinerary updated!"]

        if trip.ports_of_call:
            parts.append(f"\n**Ports of call:** {', '.join(trip.ports_of_call)}")

        if trip.itinerary_raw:
            # Show a preview of the itinerary
            preview = trip.itinerary_raw[:200]
            if len(trip.itinerary_raw) > 200:
                preview += "..."
            parts.append(f"\n**Itinerary:** {preview}")

        if excursion_suggestions:
            parts.append("\n**Excursion suggestions:**")
            for exc in excursion_suggestions[:5]:  # Show top 5
                name = exc.get("name", "Unknown")
                port = exc.get("port", "")
                exc_type = exc.get("type", "")
                priority = exc.get("priority", "")
                why = exc.get("why", "")
                line = f"- **{name}**"
                if port:
                    line += f" ({port})"
                if exc_type:
                    line += f" [{exc_type}]"
                if priority:
                    line += f" — {priority}"
                parts.append(line)
                if why:
                    parts.append(f"  {why}")

        if actions_taken:
            parts.append("\n**Actions taken:**")
            for action in actions_taken:
                parts.append(f"- ✓ {action}")

        parts.append("\nWhat would you like to do next?")
        return "\n".join(parts)

    # -- Phase: Preparation ------------------------------------------------

    def _handle_preparation(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Handle preparation-phase actions: packing, docs, road trip."""
        actions_taken: list[str] = []
        trip = self._trip
        msg_lower = message.lower().strip()

        # ⚠️ An overnight question is answered **before** the keyword dispatch
        # below, and that ordering is load-bearing.
        #
        # The dispatch sends a message to the road-trip handler only when it
        # contains "drive"/"road trip"/"driving"/"route". "Where should I
        # stay?" contains none of them, so it fell through to the default
        # menu and the hotel picker was unreachable — the offer worked, the
        # tests passed, and the feature could not be reached by a user. Every
        # unit test passed because each one called ``_handle_road_trip``
        # directly, bypassing the very dispatch that decides who runs.
        #
        # ``_maybe_handle_stay`` returns ``None`` for anything that is not
        # about sleeping, so running it first cannot steal another intent.
        # A stay question also beats the road-trip branch on purpose: "where
        # should we stay on the drive?" is a hotel question, not a request to
        # re-plan the drive.
        road_trip_skill = (
            skill_registry.get("road_trip_planner") if skill_registry else None
        )
        if road_trip_skill is not None:
            # A rejection-scope question is answered FIRST, before anything
            # else. Its three answers ("today", "this trip", "all trips")
            # contain none of the preparation keywords below, so without this
            # the reply lands on the default menu and the outstanding question
            # is stranded — the traveller is left clicking buttons for a
            # question that can no longer be answered.
            scope_reply = self._maybe_answer_scope(message, road_trip_skill)
            if scope_reply is not None:
                return scope_reply

            meal_reply = self._maybe_handle_meal_venues(message, road_trip_skill)
            if meal_reply is not None:
                return meal_reply

            if (
                self._trip.model_extra.get("road_trip_plan")
                and self._is_overnight_boundary_edit(message)
            ):
                return self._handle_road_trip(
                    message, llm_call, rag_search, skill_registry, now_iso
                )

            stay_reply = self._maybe_handle_stay(message, road_trip_skill, trip)
            if stay_reply is not None:
                return stay_reply

            # Turning a place down. After the stay check, so "no, we won't stay
            # at the Fairfield" is a hotel question rather than a rejection of
            # some venue named in passing.
            reject_reply = self._maybe_handle_rejection(message, road_trip_skill)
            if reject_reply is not None:
                return reject_reply

        # Detect intent within preparation phase
        if any(kw in msg_lower for kw in ["pack", "packing list", "what to bring"]):
            return self._handle_packing_list(
                message, llm_call, rag_search, skill_registry, now_iso
            )
        elif any(kw in msg_lower for kw in ["drive", "road trip", "driving", "route"]):
            return self._handle_road_trip(
                message, llm_call, rag_search, skill_registry, now_iso
            )
        elif any(kw in msg_lower for kw in ["checklist", "what's left", "remaining", "final"]):
            return self._handle_final_checklist(
                message, llm_call, rag_search, skill_registry, now_iso
            )
        elif any(kw in msg_lower for kw in ["document", "passport", "visa", "vaccine"]):
            return self._handle_document_check_phase(
                message, llm_call, rag_search, skill_registry, now_iso
            )
        else:
            # Default: show status and options
            return self._handle_default_preparation(
                message, llm_call, rag_search, skill_registry, now_iso
            )

    def _handle_packing_list(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Generate a tailored packing list based on trip details and RAG."""
        actions_taken: list[str] = []
        trip = self._trip

        # 1. Search RAG for past packing lists
        past_lists = ""
        try:
            results = rag_search("packing list travel")
            if results:
                past_lists = "\n".join(
                    getattr(r, "content", str(r)) for r in results
                )
        except Exception as exc:
            logger.debug("RAG search for packing lists failed: %s", exc)

        # 2. Search RAG for weather info
        weather_info = ""
        try:
            results = rag_search(f"{trip.destination} weather forecast")
            if results:
                weather_info = "\n".join(
                    getattr(r, "content", str(r)) for r in results
                )
        except Exception:
            pass

        # 3. Build activities list from excursions
        activities = ""
        if trip.excursions:
            activities = "\n".join(
                f"- {e.get('name', 'Unknown')} ({e.get('type', '')}) at {e.get('port', trip.destination)}"
                for e in trip.excursions
            )
        if trip.ports_of_call:
            activities += f"\n\nPorts of call: {', '.join(trip.ports_of_call)}"

        # 4. Generate packing list with LLM
        prompt = generate_packing_list(trip, past_lists, weather_info, activities)
        response = llm_call(
            prompt,
            system="Generate a comprehensive packing list. JSON only.",
        )
        packing_data = self._extractor._parse_json(response)

        # 5. Build human-readable packing list
        response_text = self._format_packing_list(packing_data, trip)

        # 6. Save packing list to trip
        if packing_data:
            trip.model_extra["packing_list"] = packing_data
            self._store.save_trip(trip)
            actions_taken.append("Generated packing list")

        return OrchestratorResponse(
            message=response_text,
            actions_taken=actions_taken,
            needs_input=True,
        )

    def _handle_road_trip(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Plan the drive to the cruise port / destination."""
        actions_taken: list[str] = []
        trip = self._trip
        origin = self._resolve_road_trip_origin()
        if not origin:
            return OrchestratorResponse(
                message=(
                    "I don't have a saved home location. What city or address "
                    "should I use as the starting point?"
                ),
                needs_input=True,
            )

        # 1. Check if RoadTripPlanner skill is available
        road_trip_skill = skill_registry.get("road_trip_planner") if skill_registry else None

        if road_trip_skill:
            # Use the composite skill.  Driving-hours and hotel-type are NOT
            # passed: the skill owns those defaults and reads them from
            # ``capabilities_plugins.road_trip_planner`` in
            # config/capabilities_plugins.yaml.  Hardcoding them here
            # silently overrode that configuration.
            # NOTE: the pending-overnight check lives in
            # ``_handle_preparation``, *before* the keyword dispatch, because
            # this handler is only reached for messages containing
            # "drive"/"road trip"/"driving"/"route" — and "where should I
            # stay?" contains none of those. Do not re-add it here; a second
            # call would offer the same night twice.
            #
            # A departure stated in the message ("leave at 9:30") is read here
            # rather than left to the extractor, which is asked for trip
            # fields and not for clock arithmetic. Empty when the message says
            # nothing about the clock, so the configured earliest-on-road
            # still applies.
            from src.plugins.skills.road_trip_planner import stated_start_at

            has_active_plan = bool(trip.model_extra.get("road_trip_plan"))
            is_follow_up = (
                has_active_plan
                and not self._is_direct_road_trip_request(message)
                and callable(getattr(road_trip_skill, "execute_from_query", None))
            )
            if is_follow_up:
                result = road_trip_skill.execute_from_query(message)
            else:
                plan_kwargs: dict[str, Any] = {
                    "action": "plan",
                    "origin": origin,
                    "destination": trip.destination or "TBD",
                    "travel_date": trip.start_date or "TBD",
                    "start_at": stated_start_at(message),
                    "via_points": trip.model_extra.get("via_points", []),
                    "food_preferences": (
                        "family-friendly"
                        if trip.travel_party == TravelParty.FAMILY
                        else ""
                    ),
                }
                max_daily = trip.model_extra.get("max_daily_driving_hours")
                if max_daily is not None:
                    plan_kwargs["max_drive_hours_per_day"] = max_daily
                max_days = trip.model_extra.get("max_driving_days")
                if max_days is not None:
                    plan_kwargs["max_driving_days"] = max_days
                result = road_trip_skill.execute(**plan_kwargs)

            if result.get("success"):
                plan_data = result.get("data") or {}
                request = result.get("needs_choice")
                # The skill may have asked a question *instead of* planning —
                # most likely offering a saved plan it already holds for this
                # route. Its ``data`` is the picker, not an itinerary: storing
                # it would put a question where the plan belongs. A calendar
                # question rides along on a real plan, so ``days`` is what
                # tells the two apart.
                if request and request.get("kind") and "days" not in plan_data:
                    self._pending_choice = dict(request)
                    return OrchestratorResponse(
                        message=str(result.get("output") or ""),
                        actions_taken=actions_taken,
                        needs_input=True,
                        needs_choice=dict(request),
                    )

                trip.model_extra["road_trip_plan"] = plan_data
                trip.model_extra["road_trip_origin"] = origin
                self._store.save_trip(trip)
                actions_taken.append(f"Planned road trip: {origin} → {trip.destination}")

                # Create todos for hotel bookings
                todo_result = (
                    road_trip_skill.execute(action="create_todos")
                    if not is_follow_up else {}
                )
                if todo_result.get("success") and todo_result.get("data"):
                    todo_skill = skill_registry.get("todo_ops") if skill_registry else None
                    if todo_skill:
                        for todo in todo_result["data"]:
                            try:
                                todo_skill.execute(**todo)
                                actions_taken.append(f"Created todo: {todo.get('title', '')}")
                            except Exception:
                                pass

                # The skill may have a question out for the traveller (the
                # calendar Yes/No). It is held here as well as on the skill so
                # the host's picker finds it whichever of the two it asks, and
                # it is cleared by both when answered.
                if request:
                    self._pending_choice = dict(request)

                return OrchestratorResponse(
                    message=result.get("output", "Road trip planned."),
                    actions_taken=actions_taken,
                    needs_input=True,
                    needs_choice=dict(request) if request else None,
                )

            return OrchestratorResponse(
                message=str(result.get("output") or "I could not verify this road-trip plan."),
                actions_taken=actions_taken,
                needs_input=True,
            )

        # 2. Fallback: use LLM directly
        prompt = road_trip_plan(
            origin=origin,
            destination=trip.destination or "TBD",
            travel_date=trip.start_date or "TBD",
            trip_context=trip.to_context_block(),
            preferences=f"Family trip, {trip.trip_type.value if trip.trip_type else 'general'}",
        )
        response = llm_call(
            prompt,
            system="Plan a road trip. JSON only.",
        )
        plan_data = self._extractor._parse_json(response)

        if plan_data:
            trip.model_extra["road_trip_plan"] = plan_data
            self._store.save_trip(trip)
            actions_taken.append("Generated road trip plan")

        response_text = self._format_road_trip_plan(plan_data, trip)
        return OrchestratorResponse(
            message=response_text,
            actions_taken=actions_taken,
            needs_input=True,
        )

    def _resolve_road_trip_origin(self) -> str | None:
        trip = self._trip
        model_extra = trip.model_extra if trip is not None else {}
        origin = (
            model_extra.get("origin")
            or model_extra.get("start_location")
            or model_extra.get("home_city")
        )
        if origin and str(origin).strip().casefold() not in {
            "home", "my home", "home city"
        }:
            return str(origin).strip()

        if self._memory_store is None:
            return None
        try:
            saved = self._memory_store.get("user_location")
        except Exception as exc:
            logger.warning("Could not read saved home location: %s", exc)
            return None

        if isinstance(saved, str):
            return saved.strip() or None
        if isinstance(saved, dict):
            location = str(saved.get("text") or saved.get("city") or "").strip()
            return location or None
        return None

    def _handle_final_checklist(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Generate a final preparation checklist."""
        actions_taken: list[str] = []
        trip = self._trip
        days_until = self._days_until(trip.start_date) if trip.start_date else -1

        # Gather completed and pending items from todos
        completed_items: list[str] = []
        pending_items: list[str] = []
        todo_skill = skill_registry.get("todo_ops") if skill_registry else None
        if todo_skill:
            try:
                result = todo_skill.execute(action="list", status="all")
                if isinstance(result, dict) and "todos" in result:
                    for t in result["todos"]:
                        title = t.get("title", "")
                        status = t.get("status", "open")
                        if status in ("completed", "done"):
                            completed_items.append(title)
                        else:
                            pending_items.append(title)
            except Exception:
                pass

        # Generate checklist with LLM
        prompt = final_preparation_checklist(
            trip, days_until, completed_items, pending_items
        )
        response = llm_call(
            prompt,
            system="Generate a final preparation checklist.",
        )

        dependency = self.evaluate_dependency_items()
        open_items = dependency["blocking"]
        dependency_lines = []
        if open_items:
            for item in open_items:
                dependency_lines.append(
                    f"- **{item['title']}**: {item['description']}"
                )
                if todo_skill:
                    try:
                        todo_skill.execute(
                            action="create",
                            title=item["title"],
                            priority="high" if item["blocking"] else "medium",
                            due_date=item["due_at"] or None,
                        )
                        actions_taken.append(
                            f"Created todo: {item['title']}"
                        )
                    except Exception:
                        pass
        if dependency_lines:
            response = (
                response.rstrip()
                + "\n\n## Blocking dependency items\n"
                + "\n".join(dependency_lines)
            )

        return OrchestratorResponse(
            message=response,
            actions_taken=actions_taken,
            needs_input=True,
        )

    def _handle_document_check_phase(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Check documents from within the preparation phase."""
        doc_summary = self._check_documents(
            self._trip, rag_search, llm_call, skill_registry
        )
        if doc_summary:
            return OrchestratorResponse(
                message=f"**Document Check:**\n\n{doc_summary}",
                needs_input=True,
            )
        return OrchestratorResponse(
            message=(
                "I checked your documents but couldn't find specific concerns. "
                "Make sure your passport is valid for at least 6 months after "
                "your return date, and check visa requirements for each port."
            ),
            needs_input=True,
        )

    def _handle_default_preparation(
        self,
        message: str,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Show preparation status and available options."""
        trip = self._trip
        days_until = self._days_until(trip.start_date) if trip.start_date else None

        parts = [f"**{trip.name}** — preparation phase"]
        if days_until is not None:
            parts.append(f"📅 {days_until} days until trip\n")

        parts.append("What would you like to do?")
        parts.append("- **Packing list** — generate a tailored packing list")
        parts.append("- **Road trip** — plan the drive to the port/airport")
        parts.append("- **Checklist** — see what's left to do")
        parts.append("- **Documents** — check passport, visa, vaccine status")

        if trip.ports_of_call:
            parts.append(f"\n**Ports:** {', '.join(trip.ports_of_call)}")
        if trip.excursions:
            parts.append(f"**Excursions:** {len(trip.excursions)} planned")

        return OrchestratorResponse(
            message="\n".join(parts),
            needs_input=True,
        )

    # -- Packing list formatting -------------------------------------------

    def _format_packing_list(
        self, packing_data: dict[str, Any], trip: Trip
    ) -> str:
        """Format a packing data dict into a readable message."""
        if not packing_data or "categories" not in packing_data:
            return (
                f"I'll help you pack for **{trip.destination}**! "
                "Could you tell me more about what activities you have planned "
                "so I can tailor the list?"
            )

        parts = [f"**Packing List for {trip.name}**\n"]
        total_items = 0

        for cat in packing_data["categories"]:
            cat_name = cat.get("name", "Miscellaneous")
            items = cat.get("items", [])
            if not items:
                continue
            parts.append(f"**{cat_name}:**")
            for item in items:
                name = item.get("item", "?")
                qty = item.get("quantity", 1)
                notes = item.get("notes", "")
                qty_str = f" ×{qty}" if qty > 1 else ""
                note_str = f" ({notes})" if notes else ""
                parts.append(f"  ○ {name}{qty_str}{note_str}")
                total_items += 1
            parts.append("")

        parts.append(f"*{total_items} items total*")

        tips = packing_data.get("general_tips", [])
        if tips:
            parts.append("\n**Tips:**")
            for tip in tips:
                parts.append(f"  💡 {tip}")

        return "\n".join(parts)

    def _format_road_trip_plan(
        self, plan_data: dict[str, Any], trip: Trip
    ) -> str:
        """Format a road trip plan into a readable message."""
        if not plan_data:
            return (
                f"Let me help plan the drive to **{trip.destination}**. "
                "Where will you be starting from?"
            )

        parts = [f"**Road Trip: {plan_data.get('days', [{}])[0].get('start', '?')} → {trip.destination}**\n"]

        total_miles = plan_data.get("total_distance_miles", 0)
        total_hours = plan_data.get("total_driving_hours", 0)
        if total_miles:
            parts.append(f"Total: ~{total_miles} miles, ~{total_hours} hours driving\n")

        for day in plan_data.get("days", []):
            day_num = day.get("day", "?")
            date = day.get("date", "")
            start = day.get("start", "?")
            end = day.get("end", "?")
            hours = day.get("driving_hours", 0)
            parts.append(f"**Day {day_num}** ({date}): {start} → {end} ({hours}h)")
            for stop in day.get("stops", []):
                stop_type = stop.get("type", "")
                name = stop.get("name", "?")
                loc = stop.get("location", "")
                icon = {"hotel": "🏨", "food": "🍽️", "gas": "⛽", "rest": "🅿️", "attraction": "🎯"}.get(stop_type, "📍")
                parts.append(f"  {icon} {name} ({loc})")
            parts.append("")

        hotels = plan_data.get("hotel_suggestions", [])
        if hotels:
            parts.append("**Hotel suggestions:**")
            for h in hotels:
                parts.append(f"  🏨 {h.get('name', '?')} — {h.get('type', '?')} (Night {h.get('night', '?')})")

        return "\n".join(parts)

    # -- Helpers ------------------------------------------------------------

    @staticmethod
    def _mentions_bookings_done(message: str) -> bool:
        """Cheap keyword pre-filter for "bookings are finished".

        Not the decision-maker — it exists to avoid paying for an LLM call on
        messages that obviously are not about bookings finishing.  Real
        classification is :meth:`_classify_bookings_done`, because substring
        matching cannot cope with phrasing like "I've done the bookings",
        which contains neither "done booking" nor "bookings done".

        A false positive here only causes a needless LLM call; a false
        negative is corrected by the LLM.
        """
        msg = message.lower()
        markers = (
            "bookings complete",
            "bookings are complete",
            "booking complete",
            "bookings done",
            "booking done",
            "done booking",
            "bookings",
            "booked",
            "sorted",
            "all set",
        )
        return any(marker in msg for marker in markers)

    def _classify_bookings_done(
        self,
        message: str,
        llm_call: Callable[..., str],
    ) -> bool:
        """Decide via the LLM whether the user has finished booking.

        Falls back to the keyword pre-filter when the LLM is unavailable or
        returns something unparseable, so a provider outage degrades to the
        old substring behaviour instead of wedging the phase machine.
        """
        trip = self._trip
        if trip is None:
            return False

        if not self._mentions_bookings_done(message):
            # Nothing booking-related in the message at all.
            return False

        prompt = classify_bookings_complete(message, trip)
        try:
            # Routed to `synthesis` rather than the default `analysis`:
            # mistral is fast but a malformed JSON answer here falls back to
            # a substring match, and a false YES advances the trip state
            # machine and hides remaining booking work.  `synthesis` holds
            # JSON-only far more reliably.  Tools stay OFF — the profile
            # swap changes only the model, never the tool set.
            #
            # A caller whose llm_call predates the route_name kwarg (tests,
            # scripts) is supported: the TypeError is retried without it so
            # the classification still runs, just on the default profile.
            try:
                response = llm_call(
                    prompt,
                    system=(
                        "Classify whether a trip's bookings are complete. "
                        "Return JSON only."
                    ),
                    route_name="synthesis",
                )
            except TypeError as exc:
                if "route_name" not in str(exc):
                    raise
                logger.debug(
                    "llm_call does not accept route_name; using the default "
                    "orchestrator profile for booking classification"
                )
                response = llm_call(
                    prompt,
                    system=(
                        "Classify whether a trip's bookings are complete. "
                        "Return JSON only."
                    ),
                )
        except Exception as exc:
            logger.warning(
                "Booking-completion classification failed (%s); falling "
                "back to keyword check",
                exc,
            )
            return self._mentions_bookings_done(message)

        parsed = self._extractor._parse_json(response)
        if not isinstance(parsed, dict) or "bookings_complete" not in parsed:
            logger.warning(
                "Booking-completion classification returned no usable "
                "flag; falling back to keyword check"
            )
            return self._mentions_bookings_done(message)

        verdict = bool(parsed["bookings_complete"])
        logger.debug(
            "Booking-completion classification: %s (%s)",
            verdict,
            parsed.get("reason", "no reason given"),
        )
        return verdict

    def mark_bookings_complete(self) -> list[str]:
        """Flag the trip's bookings as done, unlocking PREPARATION.

        Idempotent: marking an already-complete trip is a no-op rather than
        an error, so a repeated phrase does not produce a confusing reply.
        """
        if self._trip is None:
            return []
        dependency = self.evaluate_dependency_items()
        if dependency["blocking"]:
            return [
                "Bookings remain blocked: "
                + ", ".join(
                    item["title"] for item in dependency["blocking"]
                )
            ]
        if self._trip.model_extra.get("bookings_complete"):
            return []
        self._trip.model_extra["bookings_complete"] = True
        # Re-evaluate so the phase reflects the flag immediately rather than
        # waiting for the next _determine_phase() call.
        self._trip.phase = self._determine_phase().value
        actions = ["Marked bookings as complete"]
        # Preparation is where check-ins matter, so schedule them now that
        # the trip can actually progress.
        scheduled = self.schedule_checkins(
            datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
        )
        if scheduled:
            actions.append(
                f"Scheduled {len(scheduled)} check-ins: {', '.join(scheduled)}"
            )
        return actions

    @staticmethod
    def _days_until(date_str: str | None) -> int | None:
        """Return the number of days from now until *date_str*, or None."""
        if not date_str:
            return None
        try:
            # src.clock, not datetime.now: the app-wide clock is what tests
            # freeze, and a direct datetime.now made this helper report real
            # time while every other "now" in the suite reported frozen time.
            from src.clock import now as clock_now

            target = datetime.fromisoformat(date_str)
            now = clock_now()
            # If target is naive, assume UTC
            if target.tzinfo is None:
                target = target.replace(tzinfo=timezone.utc)
            delta = target - now
            return delta.days
        except (ValueError, TypeError):
            return None

    def _determine_phase(self) -> VacationPhase:
        """Infer the current phase from data completeness."""
        if self._trip is None:
            return VacationPhase.INITIAL_PLANNING

        trip = self._trip
        if not trip.start_date or not trip.destination:
            return VacationPhase.INITIAL_PLANNING
        if not trip.model_extra.get("itinerary_confirmed"):
            return VacationPhase.ITINERARY_BUILDING
        if not trip.model_extra.get("bookings_complete"):
            return VacationPhase.BOOKING
        if self._trip_is_post_trip():
            return VacationPhase.POST_TRIP
        if self._trip_is_active():
            return VacationPhase.ACTIVE
        return VacationPhase.PREPARATION

    def _trip_is_active(self) -> bool:
        if self._trip is None or not self._trip.start_date:
            return False
        try:
            from src.clock import now
            current = now()
            start = datetime.fromisoformat(str(self._trip.start_date))
            end_text = str(self._trip.end_date or "").strip()
            end = (
                datetime.fromisoformat(end_text)
                if end_text
                else start
            )
            if start.tzinfo is None:
                start = start.replace(tzinfo=timezone.utc)
            if end.tzinfo is None:
                end = end.replace(tzinfo=timezone.utc)
            end = end + timedelta(days=1)
            return start <= current < end
        except (TypeError, ValueError):
            return False

    def _trip_is_post_trip(self) -> bool:
        if self._trip is None:
            return False
        end_text = str(self._trip.end_date or "").strip()
        if not end_text:
            return False
        try:
            from src.clock import now
            current = now()
            end = datetime.fromisoformat(end_text)
            if end.tzinfo is None:
                end = end.replace(tzinfo=timezone.utc)
            end = end + timedelta(days=1)
            return current >= end
        except (TypeError, ValueError):
            return False

    def _handle_active_trip(
        self,
        message: str,
        skill_registry: Any,
    ) -> OrchestratorResponse:
        trip = self._trip
        if trip is None:
            return OrchestratorResponse(
                message="No active trip is loaded.",
                needs_input=True,
            )
        lowered = str(message or "").casefold()
        update_reply = self._maybe_update_active_reservation(message)
        if update_reply is not None:
            return update_reply
        if re.search(r"\b(?:trip|vacation|we)\s+(?:is\s+)?(?:over|finished|complete|done)\b", lowered):
            trip.status = "post_trip"
            trip.model_extra["post_trip_review_needed"] = True
            trip.phase = VacationPhase.POST_TRIP.value
            self._store.save_trip(trip)
            return OrchestratorResponse(
                message=(
                    "Trip marked as complete. What stood out on the trip — "
                    "favorite experiences, places to revisit, or lessons for next time?"
                ),
                needs_input=True,
            )
        reservations = self._store.list_reservations(trip.trip_id)
        return OrchestratorResponse(
            message=(
                f"**{trip.name}** is currently active.\n\n"
                f"- Destination: {trip.destination or 'Not set'}\n"
                f"- Dates: {trip.start_date or 'Not set'}"
                f"{' → ' + trip.end_date if trip.end_date else ''}\n"
                f"- Reservations: {len(reservations)} recorded\n\n"
                "Tell me about a flight change, reservation update, delay, "
                "or local question."
            ),
            needs_input=True,
        )

    def _handle_post_trip(
        self,
        message: str,
    ) -> OrchestratorResponse:
        trip = self._trip
        if trip is None:
            return OrchestratorResponse(
                message="No post-trip state is loaded.",
                needs_input=True,
            )
        trip.status = "post_trip"
        trip.phase = VacationPhase.POST_TRIP.value
        lowered = str(message or "").casefold()
        if re.search(r"\b(?:lesson|learned|favorite|liked|revisit|review|photo|experience)\b", lowered):
            notes = trip.model_extra.setdefault("post_trip_notes", [])
            if not isinstance(notes, list):
                notes = []
            notes.append(str(message or "").strip())
            trip.model_extra["post_trip_notes"] = notes
            trip.model_extra["post_trip_review_needed"] = False
            trip.model_extra["post_trip_review_complete"] = True
            self._store.save_trip(trip)
            return OrchestratorResponse(
                message=(
                    "Saved the trip review note. "
                    "You can add more, or tell me to archive this trip."
                ),
                needs_input=True,
            )
        if re.search(r"\b(?:archive|close|retire|done with trip)\b", lowered):
            trip.status = "completed"
            trip.model_extra["archived"] = True
            trip.model_extra["post_trip_review_needed"] = False
            self._store.save_trip(trip)
            return OrchestratorResponse(
                message=f"Archived **{trip.name}**. It remains available in trip history.",
                needs_input=False,
            )
        return OrchestratorResponse(
            message=(
                f"**{trip.name}** is in post-trip review.\n\n"
                "Share favorites, lessons, experiences, or photos, "
                "or say 'archive trip' when you're finished."
            ),
            needs_input=True,
        )

    def _maybe_update_active_reservation(
        self,
        message: str,
    ) -> OrchestratorResponse | None:
        """Apply an explicit date/time update to an active flight or hotel."""
        if self._trip is None:
            return None
        text = str(message or "").strip()
        lowered = text.casefold()
        if not re.search(
            r"\b(?:flight|hotel|reservation|booking)\b",
            lowered,
        ) or not re.search(
            r"\b(?:changed|moved|updated|rescheduled|delay|delayed|new time|now departs)\b",
            lowered,
        ):
            return None

        reservations = self._store.list_reservations(self._trip.trip_id)
        candidates = [
            reservation for reservation in reservations
            if reservation.confirmed
            and (
                reservation.reservation_type == ReservationType.FLIGHT
                or reservation.reservation_type == ReservationType.HOTEL
            )
        ]
        if not candidates:
            return OrchestratorResponse(
                message="I found no confirmed flight or hotel reservation to update.",
                needs_input=True,
            )

        date_match = re.search(
            r"\b(\d{4}-\d{2}-\d{2}|"
            r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|"
            r"may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
            r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+\d{1,2})\b",
            text,
            re.I,
        )
        time_match = re.search(
            r"\b(\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)|\d{1,2}:\d{2})\b",
            text,
            re.I,
        )
        if date_match is None and time_match is None:
            return OrchestratorResponse(
                message="What is the new date or time for the reservation?",
                needs_input=True,
            )

        reservation = candidates[0]
        fields: dict[str, Any] = {}
        date_value = ""
        if date_match:
            date_value = date_match.group(1)
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_value):
                fields["start_at"] = date_value
            else:
                fields["start_at"] = date_value
        if time_match:
            if date_value:
                base = date_value
                fields["start_at"] = f"{base} {time_match.group(1)}"
            elif reservation.start_at:
                base = str(reservation.start_at).strip()[:10]
                fields["start_at"] = f"{base} {time_match.group(1)}"
            else:
                fields["start_at"] = time_match.group(1)

        updated = self.update_reservation_and_dependencies(
            reservation.reservation_id,
            fields,
        )
        if updated is None:
            return OrchestratorResponse(
                message="I could not update that reservation.",
                needs_input=True,
            )
        dependency = updated.get("dependency_result") or {}
        blocking = dependency.get("blocking") or []
        if blocking:
            detail = "; ".join(
                str(item.get("title") or "") for item in blocking
            )
            return OrchestratorResponse(
                message=(
                    f"Updated {reservation.reservation_type.value} reservation "
                    f"{reservation.name or reservation.reservation_id}. "
                    f"Dependency review found: {detail or 'open items'}."
                ),
                needs_input=True,
            )
        return OrchestratorResponse(
            message=(
                f"Updated {reservation.reservation_type.value} reservation "
                f"{reservation.name or reservation.reservation_id}. "
                "Dependency review found no blocking items."
            ),
            needs_input=True,
        )

    def _create_initial_artifacts(
        self, skill_registry: Any
    ) -> list[str]:
        """Create calendar event and initial todos once basic info is known."""
        actions: list[str] = []
        trip = self._trip
        if trip is None:
            return actions

        # Create calendar event
        cal_skill = skill_registry.get("calendar_ops") if skill_registry else None
        if cal_skill and trip.start_date:
            end = trip.end_date or trip.start_date
            try:
                cal_skill.execute(
                    action="create",
                    summary=trip.name,
                    start_time=trip.start_date,
                    end_time=end,
                    description=f"Trip to {trip.destination or 'TBD'}",
                )
                actions.append(f"Created calendar event: {trip.name}")
            except Exception as exc:
                logger.warning("Failed to create calendar event: %s", exc)

        # Create initial todos
        todo_skill = skill_registry.get("todo_ops") if skill_registry else None
        if todo_skill:
            for todo in self._generate_initial_todos():
                try:
                    todo_skill.execute(**todo)
                    actions.append(f"Created todo: {todo.get('title', 'untitled')}")
                except Exception as exc:
                    logger.warning("Failed to create todo: %s", exc)

        return actions

    def _generate_initial_todos(self) -> list[dict[str, str]]:
        """Generate standard initial todos based on trip type."""
        trip = self._trip
        if trip is None:
            return []

        todos: list[dict[str, str]] = []

        # Always: check passport
        todos.append({
            "action": "create",
            "title": f"Check passport validity for {trip.destination or 'trip'}",
            "priority": "high",
        })

        # Cruise: check visa/vaccine requirements
        if trip.trip_type == TripType.CRUISE:
            todos.append({
                "action": "create",
                "title": "Check visa and vaccine requirements for cruise ports",
                "priority": "high",
            })

        # Drive: plan route
        if trip.transport_mode == "drive":
            todos.append({
                "action": "create",
                "title": f"Plan driving route to {trip.destination}",
                "priority": "medium",
            })

        # General: travel insurance
        todos.append({
            "action": "create",
            "title": "Review travel insurance options",
            "priority": "medium",
        })

        return todos

    def _build_confirmation(self, actions_taken: list[str]) -> str:
        """Build a confirmation message after initial setup."""
        trip = self._trip
        lines = [
            f"Done! I've set up your trip: **{trip.name}**",
            "",
            f"- Destination: {trip.destination}",
            f"- Dates: {trip.start_date} to {trip.end_date}",
        ]
        if trip.trip_type:
            lines.append(f"- Type: {trip.trip_type.value}")
        if trip.travel_party:
            lines.append(f"- Party: {trip.travel_party.value}")
        if trip.transport_mode:
            lines.append(f"- Transport: {trip.transport_mode}")

        if actions_taken:
            lines.append("")
            lines.append("**Actions taken:**")
            for action in actions_taken:
                lines.append(f"- ✓ {action}")

        lines.append("")
        lines.append(
            "I'll keep tracking this trip. Just let me know when you have "
            "more details — itinerary, bookings, or anything else!"
        )
        return "\n".join(lines)
