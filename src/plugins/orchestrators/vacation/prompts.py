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


# ---------------------------------------------------------------------------
# Phase 2: Itinerary Building prompts
# ---------------------------------------------------------------------------


def analyze_email_itinerary(
    trip: Trip,
    email_results: str,
) -> str:
    """Prompt for the LLM to analyze email search results for an itinerary."""
    return f"""
We're looking for a travel itinerary in the user's emails.

Trip: {trip.to_context_block()}

Email search results:
{email_results}

Analyze these emails. Determine:
1. Is there an itinerary, booking confirmation, or travel plan in any of these emails?
2. If yes, extract: destination details, dates, ports of call (for cruises),
   flight numbers, hotel names, excursion bookings, booking references.
3. If no itinerary found, say so clearly.

Respond with a JSON object:
{{
    "itinerary_found": true/false,
    "summary": "brief summary of the itinerary if found",
    "ports_of_call": ["port1", "port2"],
    "key_details": {{
        "cruise_line": "name or null",
        "airline": "name or null",
        "hotel": "name or null",
        "booking_reference": "ref or null"
    }},
    "excursions": [{{"name": "...", "date": "...", "port": "..."}}],
    "raw_text": "the full itinerary text extracted from the email"
}}

Return JSON only.
"""


def analyze_preferences(
    trip: Trip,
    past_trip_notes: str,
    preference_notes: str,
) -> str:
    """Prompt for analyzing past trips to extract user preferences."""
    return f"""
We're planning a trip to {trip.destination or 'TBD'}.
Analyze the user's past travel history to extract their preferences.

Past trip notes:
{past_trip_notes or "(none found)"}

Personal preference notes:
{preference_notes or "(none found)"}

Extract the following:
1. **Likes**: What does the user enjoy? (historic sites, beaches, hiking, museums, local food, nightlife, etc.)
2. **Dislikes**: What do they avoid? (crowded places, long tours, certain foods, etc.)
3. **Patterns**: Any recurring themes? (always visits museums, prefers boutique hotels, etc.)
4. **Destination-specific**: For {trip.destination or 'this destination'}, what would they likely enjoy based on their history?

Respond with a JSON object:
{{
    "likes": ["item1", "item2"],
    "dislikes": ["item1", "item2"],
    "patterns": ["pattern1", "pattern2"],
    "destination_suggestions": ["suggestion1", "suggestion2"],
    "reasoning": "brief explanation of how you derived these"
}}

Return JSON only.
"""


def suggest_excursions(
    trip: Trip,
    ports_of_call: list[str],
    preferences: str,
    past_excursions: str,
) -> str:
    """Prompt for suggesting excursions based on preferences and past behavior."""
    ports_str = ", ".join(ports_of_call) if ports_of_call else trip.destination or "TBD"
    return f"""
Suggest excursions for a trip to: {ports_str}

User preferences:
{preferences}

Past excursions they've done (avoid repeating unless they loved them):
{past_excursions or "(none known)"}

Trip type: {trip.trip_type.value if trip.trip_type else 'unknown'}
Travel party: {trip.travel_party.value if trip.travel_party else 'unknown'}

Generate excursion suggestions:
1. Consider the user's preferences (likes historic sites, not beaches, etc.)
2. Avoid suggesting things they've already done unless they specifically enjoyed them
3. Consider the travel party (family-friendly for families, etc.)
4. Consider the trip type (cruise = port excursions, resort = nearby attractions)

Respond with a JSON object:
{{
    "suggestions": [
        {{
            "name": "excursion name",
            "port": "port/location",
            "type": "historic|nature|adventure|cultural|culinary|other",
            "why": "why this fits their preferences",
            "duration": "half-day|full-day|flexible",
            "priority": "must-do|recommended|optional"
        }}
    ],
    "general_tips": ["tip1", "tip2"]
}}

Return JSON only.
"""


def extract_ports_from_itinerary(trip: Trip, itinerary_text: str) -> str:
    """Prompt for extracting ports of call from itinerary text."""
    return f"""
Extract the ports of call or stops from this cruise/itinerary.

Trip: {trip.to_context_block()}

Itinerary text:
{itinerary_text}

Respond with a JSON object:
{{
    "ports_of_call": ["port1", "port2", "port3"],
    "dates_at_port": {{"port1": "date or null", "port2": "date or null"}},
    "is_confirmed": true/false
}}

Return JSON only.
"""


def confirm_itinerary(trip: Trip, itinerary_summary: str) -> str:
    """Prompt for generating an itinerary confirmation message."""
    return f"""
Generate a friendly confirmation message for this itinerary.

Trip: {trip.to_context_block()}

Itinerary details:
{itinerary_summary}

Write a brief, enthusiastic confirmation that:
1. Summarizes the key details
2. Lists the ports/stops
3. Mentions what comes next in planning

Keep it to 3-5 sentences.
"""


# User message intent detection for itinerary phase
ITINERARY_INTENT_PROMPT = f"""
The user is in the itinerary-building phase of trip planning.
Determine what the user wants to do with this message.

Trip destination: {{{{destination}}}}
Current state: {{{{phase_state}}}}

User message: "{{{{message}}}}"

Classify the user's intent:
- "provide_itinerary": user is sharing or pasting an itinerary
- "search_email": user wants to check email for itinerary
- "research": user wants to research destinations/excursions
- "ask_question": user has a question about the trip
- "confirm": user confirms the itinerary is correct
- "other": something else

Respond with JSON only:
{{"intent": "classify_value", "extracted_data": "any data extracted from the message"}}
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


# ---------------------------------------------------------------------------
# Phase 3: Scheduled Check-Ins & Document Checks
# ---------------------------------------------------------------------------


def check_in_analysis(
    trip: Trip,
    open_todos: list[str],
    rag_evidence: str,
    days_until_trip: int,
    checkin_purpose: str,
) -> str:
    """Prompt for the scheduled check-in analysis.

    The VP uses this to generate a progress report and identify what
    needs attention.
    """
    todo_list = "\n".join(f"- {t}" for t in open_todos) if open_todos else "None"
    return f"""
You are a travel planning assistant conducting a scheduled check-in.

{trip.to_context_block()}

Days until trip: {days_until_trip}
Check-in purpose: {checkin_purpose}

Open action items:
{todo_list}

Personal knowledge base entries:
{rag_evidence or "(none found)"}

Based on the above, provide a concise check-in report:
1. **Progress summary** — What's been planned, what's confirmed
2. **Items needing attention** — What's overdue or approaching deadline
3. **Document readiness** — Passport, visas, vaccines status (flag any risks)
4. **Suggested next actions** — What should the user do before the next check-in
5. **Anything new from the knowledge base** — Recent trip-related notes or updates

Be brief and actionable.  Focus on what matters NOW given the time until trip.
If something is urgent (passport expiring, visa required, vaccine deadline), highlight it.
"""


def document_check_analysis(
    trip: Trip,
    rag_evidence: str,
) -> str:
    """Prompt for analyzing document readiness (passport, visa, vaccines)."""
    return f"""
Analyze the document requirements for this trip.

{trip.to_context_block()}

Relevant knowledge base entries:
{rag_evidence or "(none found)"}

Determine:
1. **Passport**: Does the user need a valid passport? Any known expiry concerns?
2. **Visas**: Which ports/countries require visas for this trip?
3. **Vaccines**: Any required or recommended vaccinations for the destinations?
4. **Travel insurance**: Is travel insurance recommended/required?
5. **Other documents**: Driver's license (for road trips), cruise documents, etc.

For each item, respond with:
- Required: yes/no/unknown
- Status: "ready" / "needs_action" / "unknown"
- Action needed: specific step the user should take
- Deadline: if applicable

Respond with a JSON object:
{{
    "passport": {{"required": true, "status": "unknown", "action": "...", "deadline": "..."}},
    "visas": {{"required": true, "status": "unknown", "action": "...", "deadline": "...", "countries": [...]}},
    "vaccines": {{"required": true, "status": "unknown", "action": "...", "deadline": "...", "names": [...]}},
    "insurance": {{"required": true, "status": "unknown", "action": "...", "deadline": "..."}},
    "other": [{{"document": "...", "required": true, "status": "unknown", "action": "..."}}],
    "summary": "brief overall assessment"
}}

Return JSON only.
"""


def generate_document_todos(trip: Trip, document_analysis: str) -> str:
    """Prompt for generating specific document-check todos."""
    return f"""
Based on the document analysis below, generate specific, actionable todos.

Trip: {trip.to_context_block()}

Document analysis:
{document_analysis}

Create a todo for each item that needs action.  For each todo:
- title: specific action (e.g. "Renew passport - expires 2027-03-15")
- priority: high (if deadline < 30 days), medium (30-60 days), low (> 60 days)
- due_date: ISO date if known, null otherwise

Respond with a JSON array of todos:
[
    {{"title": "...", "priority": "high|medium|low", "due_date": "YYYY-MM-DD or null"}}
]

Only include items that need action.  Skip items already marked "ready".
Return JSON only.
"""


def check_in_reminder_message(
    trip: Trip,
    days_until_trip: int,
    pending_items: list[str],
) -> str:
    """Prompt for generating a check-in reminder message to the user."""
    items = "\n".join(f"- {item}" for item in pending_items) if pending_items else "Everything looks on track!"
    return f"""
Generate a friendly check-in reminder for the user.

{trip.to_context_block()}

Days until trip: {days_until_trip}

Pending items:
{items}

Write a brief, encouraging check-in message (2-4 sentences):
1. Acknowledge the countdown
2. Highlight the most important pending item
3. Offer to help with the next step

Be warm and supportive, not nagging.
"""
