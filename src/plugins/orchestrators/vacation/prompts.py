"""
Prompt templates for the Vacation Planner orchestrator.

Centralised here so they can be tuned without touching orchestration logic.
"""

from __future__ import annotations

from src.plugins.orchestrators.vacation.models import Trip, VacationPhase


def extract_trip_details(message: str, current_state: str) -> str:
    """Prompt for extracting structured trip data from natural language."""
    return f"""
Analyze this message and extract vacation/trip details.

Message: "{message}"

{"" if not current_state else f"Known trip data so far:\\n{current_state}"}

Extract into this JSON structure (use null for unknown fields):
{{
    "name": "descriptive trip name or null",
    "trip_type": "cruise|flight_resort|road_trip|business|backpacking|other|null",
    "travel_party": "solo|couple|family|friends|business_group|null",
    "destination": "location name or null",
    "start_date": "ISO date (YYYY-MM-DD) or null",
    "end_date": "ISO date (YYYY-MM-DD) or null",
    "duration_days": number or null,
    "transport_mode": "drive|fly|cruise|train|null",
    "additional_info": {{}},
    "inferred_from_context": ["list of clues you used"]
}}

Rules:
- Only extract what is explicitly stated or strongly implied
- "family vacation" → travel_party = "family", infer trip_type from context
- "3 months from now" → calculate the actual date given today is {{today}}
- "drive to cruise port" → transport_mode = "drive" (may change later)
- "cruise" → trip_type = "cruise"
- Return JSON only, no explanation
"""


def generate_followup(
    trip: Trip,
    missing_fields: list[str],
) -> str:
    """Prompt for generating a natural follow-up question."""
    return f"""
We're planning a trip. Here's what we know:
- Name: {trip.name}
- Destination: {trip.destination or 'unknown'}
- Dates: {trip.start_date or 'unknown'} to {trip.end_date or 'unknown'}
- Type: {trip.trip_type.value if trip.trip_type else 'unknown'}
- Party: {trip.travel_party.value if trip.travel_party else 'unknown'}
- Transport: {trip.transport_mode or 'unknown'}

Missing information: {', '.join(missing_fields)}

Generate a friendly, conversational follow-up question to gather the missing info.
Combine multiple questions naturally when several fields are missing.

Example tone: "Sounds exciting! When are you thinking of going, and how long will the trip be?"

Keep it to 1-3 sentences.  Be warm and helpful.
"""


def analyze_rag_context(
    trip: Trip,
    rag_label: str,
    rag_evidence: str,
    user_message: str,
) -> str:
    """Prompt for analyzing RAG results in the context of a trip."""
    return f"""
Trip: {trip.to_context_block()}

{rag_label}:
{rag_evidence}

User message: "{user_message}"

Analyze the above context. Provide:
1. Relevant findings from past trips or personal knowledge
2. Suggestions or recommendations based on what we know
3. Any action items or next steps

Be concise and practical.  Focus on what's actionable.
"""


def generate_trip_progress_report(trip: Trip, open_todos: list[str]) -> str:
    """Prompt for a progress report during a scheduled check-in."""
    todo_list = "\n".join(f"- {t}" for t in open_todos) if open_todos else "None"
    return f"""
Trip planning progress report.

{trip.to_context_block()}

Open action items:
{todo_list}

Generate a concise progress report covering:
1. What's been planned so far
2. What still needs attention
3. Any time-sensitive items approaching

Keep it brief and actionable.
"""


# Phase-specific field requirements
REQUIRED_BY_PHASE: dict[VacationPhase, list[str]] = {
    VacationPhase.INITIAL_PLANNING: ["destination", "start_date"],
    VacationPhase.ITINERARY_BUILDING: [],
    VacationPhase.BOOKING: [],
    VacationPhase.PREPARATION: [],
    VacationPhase.ACTIVE: [],
    VacationPhase.POST_TRIP: [],
}


def get_missing_fields(trip: Trip) -> list[str]:
    """Return a list of required fields that are still ``None`` for the
    current phase."""
    phase = VacationPhase(trip.phase)
    required = REQUIRED_BY_PHASE.get(phase, [])
    missing = []
    for field_name in required:
        val = getattr(trip, field_name, None)
        if val is None:
            missing.append(field_name)
    return missing


# Standard initial todos by trip type
INITIAL_TODO_TEMPLATES: dict[TripType | None, list[dict[str, str]]] = {
    None: [
        {"title": "Check passport validity", "priority": "high"},
    ],
}
