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
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from src.plugins.orchestrators.base import (
    OrchestratorPlugin,
    OrchestratorResponse,
    OrchestratorStatus,
)
from src.plugins.orchestrators.vacation.extractor import TripExtractor
from src.plugins.orchestrators.vacation.models import (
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
)
from src.plugins.orchestrators.vacation.store import TripStore

logger = logging.getLogger(__name__)


class VacationPlannerOrchestrator(OrchestratorPlugin):
    """Multi-phase vacation planning orchestrator.

    Parameters
    ----------
    trip_store:
        Persistence layer for trip state and check-ins.
    """

    def __init__(self, trip_store: TripStore) -> None:
        self._store = trip_store
        self._extractor = TripExtractor()
        self._trip: Trip | None = None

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
        # Load active trip if not in memory
        if self._trip is None:
            self._trip = self._store.get_active_trip()

        # Determine current phase
        phase = self._determine_phase()

        # Dispatch to phase handler
        if phase == VacationPhase.INITIAL_PLANNING:
            return self._handle_initial_planning(
                message, llm_call, skill_registry, now_iso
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
    ) -> OrchestratorResponse | None:
        """Scheduled check-in — review trip progress."""
        if self._trip is None:
            self._trip = self._store.get_active_trip()
        if self._trip is None or self._trip.status != "active":
            return None

        # Gather open todos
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

        # Generate progress report
        prompt = generate_trip_progress_report(self._trip, open_todos)
        report = llm_call(prompt, system="You are a travel planning assistant.")

        return OrchestratorResponse(
            message=report,
            needs_input=False,
        )

    # -- Phase: Initial Planning -------------------------------------------

    def _handle_initial_planning(
        self,
        message: str,
        llm_call: Callable[..., str],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Gather basic trip info: destination, dates, type, party."""
        actions_taken: list[str] = []

        # 1. Extract trip details from the user's message
        extraction = self._extractor.extract(message, self._trip, llm_call)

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

        # 3. Determine phase after merge
        self._trip.phase = self._determine_phase().value
        self._store.save_trip(self._trip)

        # 4. Check what's still missing
        missing = get_missing_fields(self._trip)

        # 5. If we have enough for initial setup, create calendar + todos
        if not missing:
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
            response_text = self._build_confirmation(actions_taken)
            return OrchestratorResponse(
                message=response_text,
                actions_taken=actions_taken,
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
        """Research destinations, check for itineraries, look up preferences."""
        actions_taken: list[str] = []
        context_pieces: list[tuple[str, str]] = []

        # 1. Search RAG for past trip notes related to the destination
        if self._trip and self._trip.destination:
            try:
                rag_results = rag_search(
                    f"{self._trip.destination} trip notes"
                )
                if rag_results:
                    evidence_text = "\n".join(
                        getattr(r, "content", str(r)) for r in rag_results
                    )
                    context_pieces.append(("Past trip notes", evidence_text))
            except Exception as exc:
                logger.debug("RAG search for past trips failed: %s", exc)

        # 2. Search RAG for travel preferences
        try:
            pref_results = rag_search("travel preferences likes dislikes")
            if pref_results:
                pref_text = "\n".join(
                    getattr(r, "content", str(r)) for r in pref_results
                )
                context_pieces.append(("Travel preferences", pref_text))
        except Exception as exc:
            logger.debug("RAG search for preferences failed: %s", exc)

        # 3. Use LLM to analyze context and generate suggestions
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
                actions_taken=actions_taken,
                needs_input=True,
                context_for_llm=rag_block,
            )

        # 4. No RAG results — ask what they'd like to research
        return OrchestratorResponse(
            message=(
                f"Great, your trip to **{self._trip.destination}** is set up! "
                "I don't have any past trip notes about this destination yet.\n\n"
                "What would you like to research? For example:\n"
                "- Excursions and activities\n"
                "- Restaurants and dining\n"
                "- Weather and packing advice\n"
                "- Visa and health requirements"
            ),
            needs_input=True,
        )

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
        # MVP: Acknowledge the phase and ask what they need
        return OrchestratorResponse(
            message=(
                f"Your trip to **{self._trip.destination}** is coming up! "
                "I can help with:\n"
                "- Generating a packing list\n"
                "- Planning the drive to the port/airport\n"
                "- Checking passport and visa requirements\n"
                "- Reviewing what's left to do\n\n"
                "What would you like to tackle?"
            ),
            needs_input=True,
        )

    # -- Helpers ------------------------------------------------------------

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
        return VacationPhase.PREPARATION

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
