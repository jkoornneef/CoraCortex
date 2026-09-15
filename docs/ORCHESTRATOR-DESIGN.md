# Orchestrator & Composite Plugin Design

> **Status:** Phases 1–4 implemented and tested (1084 tests passing).
> Phase 5 is planned but not yet started.
> Last updated: 2026-09-15.

This document defines the architecture for **Orchestrator Plugins** and
**Composite Skills** — the third plugin family in CoraCortex, extending
the system beyond single-turn tool-calling into long-running, multi-phase,
stateful workflows.

For the existing plugin types, see [PLUGIN-GUIDE.md](PLUGIN-GUIDE.md).
For the skill system foundation, see the
[Skill Plugin Architecture](../notes/skill-plugin-architecture.md).

---

## 1. Problem Statement

The existing skill system handles single-turn interactions well:

```
User: "What do I have tomorrow?"
 → ActionClassifier → calendar_ops.get_context() → LLM synthesis → Answer
```

But it cannot handle workflows that:

1. **Span multiple conversations** — "I'm planning a cruise in 4 months"
   requires state that persists across sessions.
2. **Have distinct phases** — Initial planning → research → booking →
   preparation → execution → post-trip. Each phase has different needs.
3. **Coordinate multiple skills over time** — Not a single LLM turn with
   multiple tool calls, but weeks of coordinated actions across calendar,
   todos, email, web search, and RAG.
4. **Require the orchestrator to drive, not the LLM** — The LLM should
   handle language understanding and research, but the orchestrator must
   ensure nothing is dropped (passport checks, vaccine requirements,
   packing lists).
5. **Spawn sub-workflows** — A vacation orchestrator that itself spawns a
   road-trip planner for the drive to the cruise port.

The `VacationPlanner` scenario illustrates all five:

```
Month 0:  User says "planning a family cruise in 3 months"
          → VP extracts trip type, timeframe, travel party
          → VP creates calendar event + initial todos
          → VP asks follow-up questions (dates, destination, transport)

Month 1:  VP checks: has itinerary been ingested?
          → Searches RAG for previous trips to same ports
          → Cross-references preferences (likes historic sites, not beaches)
          → Suggests excursions based on past behavior
          → Creates excursion booking todos

Month 2:  VP spawns RoadTripComposite for drive to cruise port
          → Searches RAG for packing lists
          → Generates packing list tailored to ports + activities + weather
          → Creates final preparation calendar events
```

---

## 2. Design Principles

| Principle | Meaning |
|-----------|---------|
| **Orchestrators own the conversation** | When an orchestrator is active, it drives the interaction — not the LLM. The LLM is a tool the orchestrator calls. |
| **State machines, not magic** | Each orchestrator has explicit phases with clear transitions. No implicit "the LLM figures it out." |
| **LLM as bridge, not authority** | The LLM handles natural language understanding, research, and generation. The orchestrator handles state, sequencing, and accountability. |
| **Nothing dropped** | The orchestrator creates calendar events, todos, and reminders to ensure critical items (passport, vaccines, packing) are never forgotten. |
| **Internal store is truth** | Trip/Workflow state lives in SQLite. The LLM can suggest, but the orchestrator persists. |
| **Composable** | Orchestrators can spawn composite skills. Composite skills can call atomic skills. Each layer has clear responsibilities. |
| **Progressive complexity** | Start with minimal phases. Add richness (email checks, web research, sub-workflows) only when the base pattern is proven. |
| **User decides, VP coordinates, LLM assists** | The user has real-world answers. The VP knows what needs doing. The LLM bridges language and research. |

---

## 3. Plugin Family Overview

CoraCortex now has **three** plugin families:

| Plugin Type | Base Class | Purpose | State | Lifetime |
|-------------|-----------|---------|-------|----------|
| **Document Plugin** | `DocumentPlugin` | Ingest sources → RAG | Stateless | Background job |
| **Skill Plugin** | `SkillPlugin` | LLM-callable actions | Stateless | Single turn |
| **Orchestrator Plugin** | `OrchestratorPlugin` | Multi-phase workflows | **Stateful** | **Multi-session** |

```mermaid
graph TD
    subgraph "Plugin Families"
        DP[DocumentPlugin] -->|ingests into| RAG[(RAG / ChromaDB)]
        SP[SkillPlugin] -->|called by| LLM[LLM Tool Loop]
        OP[OrchestratorPlugin] -->|calls| SP
        OP -->|calls| LLM
        OP -->|queries| RAG
        OP -->|persists state in| DB[(SQLite)]
    end

    subgraph "Registries"
        PR[PluginRegistry] --> DP
        SR[SkillRegistry] --> SP
        OR[OrchestratorRegistry] --> OP
    end

    AR[AppRegistry] --> PR
    AR --> SR
    AR --> OR
```

---

## 4. OrchestratorPlugin Base Class

### 4.1 The ABC

```python
# src/plugins/orchestrators/base.py

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class OrchestratorStatus(str, Enum):
    """Lifecycle status of an orchestrator instance."""
    ACTIVE = "active"          # Currently in progress
    PAUSED = "paused"          # Waiting for a scheduled check-in or user input
    COMPLETED = "completed"    # Finished successfully
    CANCELLED = "cancelled"    # User cancelled


@dataclass(frozen=True)
class OrchestratorResponse:
    """What an orchestrator returns after handling a message."""
    message: str                        # Response text for the user
    actions_taken: list[str] = field(default_factory=list)
    #   e.g. ["Created calendar event: Cruise Jan 15-29",
    #         "Created todo: Check passport expiry"]
    needs_input: bool = False           # True if orchestrator is waiting for user reply
    context_for_llm: str = ""           # Optional context the orchestrator wants the
    #   synthesis LLM to incorporate (e.g., RAG results,
    #   web search findings)
    
    # Note: Not frozen — allows mutation during response construction.


class OrchestratorPlugin(ABC):
    """Base class for stateful, multi-phase workflow orchestrators.

    Unlike SkillPlugin (single-turn, stateless), orchestrators:
    - Persist state across conversation sessions
    - Drive multi-phase workflows with explicit state machines
    - Call the LLM, RAG, and atomic skills as tools
    - Own the conversation when active
    """

    # ── IDENTITY ──

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier, e.g. 'vacation_planner'."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description for the ActionClassifier."""

    # ── STATE ──

    @property
    @abstractmethod
    def phase(self) -> str:
        """Current workflow phase name, e.g. 'initial_planning'.
        Used for status display and action classification."""

    @property
    @abstractmethod
    def status(self) -> OrchestratorStatus:
        """Current lifecycle status."""

    @abstractmethod
    def get_context(self) -> list[dict[str, Any]] | None:
        """Return current orchestrator state as context for the LLM.
        Unlike SkillPlugin.get_context(query), this is called whenever
        the orchestrator is active, to give the LLM awareness of the
        current workflow state.

        Returns a list of context dicts with 'content' and 'source' keys,
        or None if no context is relevant.
        """

    # ── EXECUTION ──

    @abstractmethod
    async def handle_message(
        self,
        message: str,
        history: list[dict[str, str]],
        *,
        llm_call,           # Callable: (prompt, system, model?) -> str
        rag_search,         # Callable: (query, top_k?) -> list[Evidence]
        skill_registry,     # SkillRegistry — for calling atomic skills
        now_iso: str,       # Current datetime ISO string
    ) -> OrchestratorResponse:
        """Handle a user message within this orchestrator's workflow.

        This is the main entry point. The orchestrator:
        1. Determines the current phase from persisted state
        2. Decides what to do next (ask question, execute action, etc.)
        3. Uses llm_call/rag_search/skill_registry as tools
        4. Persists any state changes
        5. Returns an OrchestratorResponse

        Args:
            message: The user's current message
            history: Full conversation history [{role, content}]
            llm_call: Function to call the LLM for NL understanding/generation
            rag_search: Function to search RAG/wiki
            skill_registry: Access to atomic skills (calendar_ops, todo_ops, etc.)
            now_iso: Current datetime in ISO format
        """

    @abstractmethod
    async def check_in(self, *, llm_call, rag_search, skill_registry, now_iso: str) -> OrchestratorResponse | None:
        """Scheduled check-in. Called by the scheduler when a check-in
        timer fires (e.g., "1 month before trip").

        Returns an OrchestratorResponse if there's something to tell the
        user, or None if no action is needed.

        Override this to implement time-based workflow progression.
        """

    # ── LIFECYCLE ──

    def can_handle(self, message: str, history: list[dict[str, str]]) -> bool:
        """Optional: quick check if this orchestrator should handle the message.
        Default returns True if status is ACTIVE. Override for smarter routing."""
        return self.status == OrchestratorStatus.ACTIVE

    def suspend(self) -> None:
        """Suspend the orchestrator (e.g., user wants to talk about something else).
        The orchestrator remains registered and can be resumed."""
        pass

    def resume(self) -> None:
        """Resume a suspended orchestrator."""
        pass
```

> **Implementation note:** The actual `OrchestratorResponse` is not frozen
> (mutable dataclass) to allow building responses incrementally. The
> `resume()` method is implemented in the registry's `activate()` rather
> than the base class, keeping the ABC minimal.

### 4.2 Why a New ABC Instead of Extending SkillPlugin?

| Concern | SkillPlugin | OrchestratorPlugin |
|---------|------------|-------------------|
| **Lifetime** | Single `execute()` call | Weeks/months of `handle_message()` calls |
| **State** | Stateless (relies on stores) | Stateful (owns workflow phase machine) |
| **Who drives?** | LLM decides when to call | Orchestrator decides when to ask LLM |
| **Returns** | `dict` (tool result) | `OrchestratorResponse` (message + actions + context) |
| **Registration** | Exposes `SkillSchema` for LLM tool-calling | Registers for intent-based routing, not LLM tool-calling |
| **Composition** | Standalone | Can call skills, LLM, RAG as tools |

An orchestrator is not a "big skill." It is a **workflow controller** that
uses skills, the LLM, and RAG as resources. Making this distinction explicit
at the type level prevents confusion about who is driving.

### 4.3 Orchestrator vs Composite vs Atomic

```
┌──────────────────────────────────────────────────────────────┐
│                    Orchestrator                               │
│  (VacationPlanner, ProjectPlanner, LifeAdmin)                │
│                                                              │
│  Owns: state machine, phase transitions, scheduling          │
│  Calls: LLM for NL understanding, RAG for knowledge,         │
│         Composite/Atomic skills for actions                   │
│                                                              │
│  ┌────────────────────────────────────────────────────────┐  │
│  │              Composite Skills                          │  │
│  │  (RoadTripPlanner, CruisePlanner, PackingPlanner)      │  │
│  │                                                        │  │
│  │  Owns: sub-workflow logic                              │  │
│  │  Calls: Atomic skills for actions                      │  │
│  │  Registered: in SkillRegistry (LLM can call directly)  │  │
│  │                                                        │  │
│  │  ┌──────────────────────────────────────────────────┐  │  │
│  │  │           Atomic Skills                          │  │  │
│  │  │  (calendar_ops, todo_ops, web_search, email_ops) │  │  │
│  │  │                                                  │  │  │
│  │  │  Single-turn, stateless, registered as LLM tools │  │  │
│  │  └──────────────────────────────────────────────────┘  │  │
│  └────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
```

**Atomic skills** are LLM tools — single-turn, stateless.
**Composite skills** are also LLM tools — they expose an OpenAI function
schema and the LLM can call them. Internally they coordinate multiple
atomic skills.
**Orchestrators** are NOT LLM tools — they are workflow controllers that
intercept conversation flow when their domain is detected.

---

## 5. Pipeline Integration

### 5.1 Current Pipeline (No Orchestrator)

```mermaid
graph TD
    A[User Message] --> B[ActionClassifier]
    B --> C{Intent + Skills}
    C --> D[Context Providers]
    D --> E[RAG / Web Search]
    E --> F{Skills Relevant?}
    F -->|Yes| G[LLM with Tools]
    F -->|No| H[LLM Synthesis]
    G --> I[Response]
    H --> I
```

### 5.2 Pipeline with Orchestrator

```mermaid
graph TD
    A[User Message] --> B{Active Orchestrator?}
    B -->|Yes| C[Orchestrator.handle_message]
    B -->|No| D[ActionClassifier]
    D --> E{Intent + Skills}
    E --> F[Context Providers]
    F --> G[RAG / Web Search]
    G --> H{Skills Relevant?}
    H -->|Yes| I[LLM with Tools]
    H -->|No| J[LLM Synthesis]
    I --> K[Response]
    J --> K
    C --> L{OrchestratorResponse}
    L --> K

    subgraph "Orchestrator Internals"
        C --> C1[Determine Phase]
        C1 --> C2[Use LLM for NL Understanding]
        C2 --> C3[Call Atomic Skills]
        C3 --> C4[Query RAG]
        C4 --> C5[Persist State]
        C5 --> C6[Build Response]
    end
```

### 5.3 Integration Point

The orchestrator check happens **before** the ActionClassifier in the
main `_answer()` pipeline:

```python
# In src/main.py — _answer() pseudocode

async def _answer(message: str, history: list[dict], ...) -> str:

    # ── NEW: Check for active orchestrator ──
    active_orchestrator = orchestrator_registry.get_active()
    if active_orchestrator and active_orchestrator.can_handle(message, history):
        response = await active_orchestrator.handle_message(
            message, history,
            llm_call=llm_call,
            rag_search=rag_search,
            skill_registry=registry.skill_registry,
            now_iso=now_iso(),
        )
        return response.message

    # ── Existing pipeline ──
    action_plan = action_classifier.classify(message, capabilities)
    # ... rest of existing flow
```

### 5.4 Orchestrator Activation

An orchestrator becomes active when:

1. **User triggers it** — "I'm planning a vacation" → ActionClassifier
   detects vacation intent → `OrchestratorRegistry.activate("vacation_planner")`
2. **Scheduled check-in fires** — Scheduler calls `orchestrator.check_in()`
3. **Another orchestrator spawns it** — VP spawns RoadTripComposite

```python
class OrchestratorRegistry:
    """Manages orchestrator lifecycle and activation."""

    def __init__(self):
        self._orchestrators: dict[str, OrchestratorPlugin] = {}
        self._active_name: str | None = None

    # Registration
    def register(self, orch: OrchestratorPlugin) -> None: ...
    def unregister(self, name: str) -> OrchestratorPlugin | None: ...

    # Lookup
    def get(self, name: str) -> OrchestratorPlugin | None: ...
    def has(self, name: str) -> bool: ...
    def list_all(self) -> list[OrchestratorPlugin]: ...
    @property
    def names(self) -> list[str]: ...  # sorted

    # Activation (only one active at a time)
    def get_active(self) -> OrchestratorPlugin | None: ...
    def activate(self, name: str) -> OrchestratorPlugin | None: ...
    def deactivate(self) -> OrchestratorPlugin | None: ...

    # Pythonic protocol
    def __len__(self) -> int: ...
    def __contains__(self, name: str) -> bool: ...
```

> `activate()` deactivates any currently active orchestrator first and
> returns the newly activated one (or None if not found). Self-heals if
> the active orchestrator is removed.

### 5.5 ActionClassifier Integration

The ActionClassifier needs awareness of orchestrators so it can suggest
activation. Add orchestrator descriptions to the classification prompt:

```python
# ActionClassifier prompt addition:
orchestrator_descriptions = "\n".join(
    f"- {o.name}: {o.description}" for o in registry.list_all()
)

system_prompt = f"""
...
Available orchestrators (activate for multi-step workflows):
{orchestrator_descriptions}

If the user's request matches an orchestrator's domain, return:
  "activate_orchestrator": "<orchestrator_name>"
in your response.
"""
```

---

## 6. State Machine Pattern

### 6.1 Phase Definitions

Every orchestrator defines its phases as an enum. Phases are **not** global
— each orchestrator has its own phase vocabulary.

```python
class VacationPhase(str, Enum):
    INITIAL_PLANNING = "initial_planning"
    # Gathering basic info: dates, destination, transport, travel party

    ITINERARY_BUILDING = "itinerary_building"
    # Researching destinations, ports, excursions

    BOOKING = "booking"
    # Booking flights, hotels, excursions

    PREPARATION = "preparation"
    # Packing, documents, vaccines, logistics

    ACTIVE = "active"
    # Trip is underway

    POST_TRIP = "post_trip"
    # Reviews, photo organization, lessons learned
```

### 6.2 Phase Transitions

Phases are driven by **data completeness**, not rigid rules:

```python
def _determine_phase(self, trip: Trip) -> VacationPhase:
    """Determine phase based on what data we have."""
    if not trip.start_date or not trip.destination:
        return VacationPhase.INITIAL_PLANNING
    if not trip.model_extra.get("itinerary_confirmed"):
        return VacationPhase.ITINERARY_BUILDING
    if not trip.model_extra.get("bookings_complete"):
        return VacationPhase.BOOKING
    if self._days_until(trip.start_date) > 0:
        return VacationPhase.PREPARATION
    if self._days_until(trip.end_date) >= 0:
        return VacationPhase.ACTIVE
    return VacationPhase.POST_TRIP
```

This means the orchestrator doesn't need explicit "advance to next phase"
logic — it infers the phase from the data it has. The LLM helps fill in
the data; the orchestrator checks completeness.

### 6.3 Phase → Action Mapping

Each phase has a set of **actions the orchestrator considers**:

```python
PHASE_ACTIONS = {
    VacationPhase.INITIAL_PLANNING: [
        "extract_trip_details",     # Use LLM to parse user's natural language
        "ask_followup_questions",   # Missing dates? destination? transport?
        "create_calendar_event",    # Placeholder event once dates known
        "create_initial_todos",     # Passport check, research, etc.
    ],
    VacationPhase.ITINERARY_BUILDING: [
        "check_email_itinerary",    # Has an itinerary been emailed/ingested?
        "search_rag_past_trips",    # Look for previous trip notes
        "search_rag_preferences",   # What does the user like/dislike?
        "web_search_destinations",  # Research ports, excursions, weather
        "suggest_excursions",       # Based on past behavior
    ],
    VacationPhase.PREPARATION: [
        "generate_packing_list",    # Based on ports, activities, weather
        "spawn_road_trip",          # Drive to cruise port
        "check_documents",          # Passport, visas, vaccine records
        "create_final_todos",       # Last-minute items
    ],
}
```

The orchestrator uses the LLM to **decide which actions to take** within
the current phase, rather than executing all of them blindly:

```python
# Orchestrator asks the LLM to plan actions for this turn:
prompt = f"""
The user said: "{message}"
Current trip state: {trip.to_context()}
Current phase: {phase.value}
Available actions for this phase: {PHASE_ACTIONS[phase]}

Which actions should we take now? Respond with a JSON list.
Consider: what information do we have? What's missing? What's urgent?
"""
action_plan = llm_call(prompt, system="You are a vacation planning coordinator.")
```

---

## 7. The VacationPlanner Orchestrator

### 7.1 High-Level Architecture

```mermaid
graph TD
    subgraph "VacationPlannerOrchestrator"
        VP[handle_message] --> PD[Phase Determiner]
        PD --> PL[Phase Logic]

        PL --> IP[Initial Planning]
        PL --> IB[Itinerary Building]
        PL --> BK[Booking]
        PL --> PR[Preparation]

        IP --> EX[LLM: Extract Details]
        IP --> AQ[LLM: Generate Questions]
        IP --> CC[calendar_ops: Create Event]
        IP --> CT[todo_ops: Create Todos]

        IB --> EI[email_ops: Check Itinerary]
        IB --> RR[RAG: Past Trips]
        IB --> RP[RAG: Preferences]
        IB --> WS[web_search: Research]
        IB --> SE[LLM: Suggest Excursions]

        PR --> PL2[Generate Packing List]
        PR --> SR[Spawn Road Trip Composite]
        PR --> CD[Check Documents]
    end

    subgraph "Resources"
        LLM[LLM]
        RAG[RAG / Wiki]
        CAL[CalendarStore]
        TODO[TodoStore]
        EMAIL[EmailOps]
        WEB[WebSearch]
    end

    EX --> LLM
    AQ --> LLM
    RR --> RAG
    RP --> RAG
    WS --> WEB
    CC --> CAL
    CT --> TODO
    EI --> EMAIL
```

### 7.2 Data Model

```python
# src/plugins/orchestrators/vacation/models.py

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TripType(str, Enum):
    CRUISE = "cruise"
    FLIGHT_RESORT = "flight_resort"
    ROAD_TRIP = "road_trip"
    BUSINESS = "business"
    BACKPACKING = "backpacking"
    OTHER = "other"


class TravelParty(str, Enum):
    SOLO = "solo"
    COUPLE = "couple"
    FAMILY = "family"
    FRIENDS = "friends"
    BUSINESS_GROUP = "business_group"


@dataclass
class Trip:
    """Core trip entity. Stored in SQLite."""
    trip_id: str
    name: str                           # "Family Cruise Jan 2027"

    # ── Basic Info (Phase: INITIAL_PLANNING) ──
    trip_type: TripType | None = None
    travel_party: TravelParty | None = None
    destination: str | None = None      # "Caribbean" or "Aruba, Cozumel"
    start_date: str | None = None       # ISO date
    end_date: str | None = None         # ISO date
    transport_mode: str | None = None   # "drive", "fly", "cruise"

    # ── Itinerary (Phase: ITINERARY_BUILDING) ──
    itinerary_source: str | None = None # "email", "manual", "web"
    itinerary_raw: str | None = None    # Raw text from email/document
    ports_of_call: list[str] = field(default_factory=list)
    excursions: list[dict[str, Any]] = field(default_factory=list)

    # ── Logistics (Phase: BOOKING / PREPARATION) ──
    bookings: list[dict[str, Any]] = field(default_factory=list)
    packing_list_doc: str | None = None # Path to generated packing list
    road_trip_id: str | None = None     # Link to spawned RoadTripComposite

    # ── Metadata ──
    phase: str = "initial_planning"
    status: str = "active"              # OrchestratorStatus value
    created_at: str = ""
    updated_at: str = ""

    # ── Extensible ──
    model_extra: dict[str, Any] = field(default_factory=dict)
    # For future fields without schema changes:
    #   cruise_line, cabin_number, booking_reference,
    #   vaccine_requirements, visa_requirements, etc.


@dataclass
class TripCheckIn:
    """A scheduled check-in for a trip."""
    checkin_id: str
    trip_id: str
    scheduled_at: str                   # ISO datetime
    purpose: str                        # "1_month_review", "2_month_review"
    completed: bool = False
    notes: str = ""
```

### 7.3 TripStore

```python
# src/plugins/orchestrators/vacation/store.py

import sqlite3
import json
from pathlib import Path
from .models import Trip, TripCheckIn


class TripStore:
    """SQLite persistence for trip orchestrator state."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS trips (
                    trip_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    data JSON NOT NULL,
                    phase TEXT NOT NULL DEFAULT 'initial_planning',
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS trip_checkins (
                    checkin_id TEXT PRIMARY KEY,
                    trip_id TEXT NOT NULL,
                    scheduled_at TEXT NOT NULL,
                    purpose TEXT NOT NULL,
                    completed INTEGER DEFAULT 0,
                    notes TEXT DEFAULT '',
                    FOREIGN KEY (trip_id) REFERENCES trips(trip_id)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_trips_status
                ON trips(status)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_checkins_scheduled
                ON trip_checkins(scheduled_at, completed)
            """)

    def save_trip(self, trip: Trip) -> None:
        """Insert or update a trip."""
        now = self._now_iso()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO trips
                    (trip_id, name, data, phase, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                trip.trip_id,
                trip.name,
                json.dumps(self._trip_to_dict(trip)),
                trip.phase,
                trip.status,
                trip.created_at or now,
                now,
            ))

    def get_active_trip(self) -> Trip | None:
        """Get the currently active trip, if any."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT data FROM trips WHERE status = 'active' ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
            if row:
                return self._dict_to_trip(json.loads(row[0]))
        return None

    def get_trip(self, trip_id: str) -> Trip | None: ...
    def list_trips(self, status: str | None = None) -> list[Trip]: ...

    def save_checkin(self, checkin: TripCheckIn) -> None: ...
    def get_pending_checkins(self, before: str) -> list[TripCheckIn]: ...
    def mark_checkin_complete(self, checkin_id: str, notes: str = "") -> None: ...
```

### 7.4 The Orchestrator Itself

The `VacationPlannerOrchestrator` is fully implemented with **33 methods**
across 4 phases.  Here is the method inventory:

```
VacationPlannerOrchestrator
├── OrchestratorPlugin interface
│   ├── name, description, phase, status  (properties)
│   ├── get_context()                      → trip summary for LLM
│   ├── handle_message()                   → main entry, dispatches to phase
│   ├── check_in()                         → scheduled review with RAG + docs
│   └── can_handle()                       → default (ACTIVE check)
│
├── Phase: Initial Planning
│   └── _handle_initial_planning()          → extract, merge, calendar+todos
│
├── Phase: Itinerary Building
│   ├── _handle_itinerary_building()        → intent router
│   ├── _detect_itinerary_intent()          → keyword + LLM classification
│   ├── _handle_provide_itinerary()         → paste itinerary → extract ports
│   ├── _handle_email_search()              → email_ops → LLM analysis
│   ├── _handle_itinerary_confirm()         → confirm + suggest excursions
│   ├── _handle_research()                  → RAG past trips + preferences
│   └── _handle_default_itinerary()         → show status + options
│
├── Phase: Preparation
│   ├── _handle_preparation()               → intent router
│   ├── _handle_packing_list()              → RAG + LLM packing list
│   ├── _handle_road_trip()                 → spawn RoadTripPlanner skill
│   ├── _handle_final_checklist()           → comprehensive checklist
│   ├── _handle_document_check_phase()      → passport/visa/vaccine
│   └── _handle_default_preparation()       → show options
│
├── Check-In System
│   ├── schedule_checkins()                 → create TripCheckIn records
│   └── _check_documents()                  → doc analysis + todo creation
│
├── Helpers
│   ├── _determine_phase()                  → data-completeness routing
│   ├── _days_until()                       → date calculation
│   ├── _create_initial_artifacts()         → calendar + todo creation
│   ├── _generate_initial_todos()           → trip-type-specific todos
│   ├── _generate_itinerary_todos()         → post-itinerary todos
│   ├── _generate_research_todos()          → post-confirm todos
│   ├── _gather_preferences()               → RAG + LLM preference analysis
│   ├── _suggest_excursions_for_trip()      → RAG + LLM excursion engine
│   ├── _build_itinerary_response()         → formatted itinerary output
│   ├── _format_packing_list()              → formatted packing output
│   └── _build_confirmation()               → confirmation message
```

See `src/plugins/orchestrators/vacation/planner.py` for the full
implementation (~1200 lines).  The docstrings and prompt templates in
`prompts.py` provide the detailed specification for each phase.

### 7.5 TripExtractor (LLM-Assisted Data Extraction)

The `TripExtractor` provides LLM-assisted extraction and parsing:

```python
class TripExtractor:
    # Core extraction
    extract(message, trip, llm_call) → dict         # Parse NL into trip fields
    generate_followup(trip, missing, llm_call) → str # Natural follow-up question
    merge_into_trip(trip, extraction) → Trip         # Merge extracted data
    _parse_json(text) → dict                         # Robust JSON extraction

    # Phase 2 parsing
    parse_itinerary_response(response) → dict        # Email itinerary → model_extra
    parse_preferences_response(response) → dict      # Likes/dislikes → model_extra
    parse_excursion_suggestions(response) → list     # LLM suggestions → Trip.excursions
    parse_ports_response(response) → dict            # Ports → Trip.ports_of_call
```

> **API change from design:** `extract()` takes `(message, trip, llm_call)`
> instead of `(message, history, llm_call)`.  The trip state is more useful
> than raw conversation history for context-aware extraction.

---

## 8. Composite Skill Pattern

### 8.1 When to Use Composite vs Orchestrator

| Criterion | Composite Skill | Orchestrator |
|-----------|----------------|-------------|
| **Lifetime** | Single LLM tool call | Multi-session |
| **State** | Stateless or short-lived | Persistent SQLite |
| **Who calls it?** | The LLM (via tool-calling) | The pipeline (via intent match) |
| **Example** | `RoadTripPlanner` | `VacationPlanner` |

A composite skill like `RoadTripPlanner` can be called **by the orchestrator**
or **directly by the LLM** for a standalone road trip question.

### 8.2 Composite Skill Example: RoadTripPlanner

The `RoadTripPlannerSkill` is fully implemented with 4 actions:

```python
# src/plugins/skills/road_trip_planner.py

class RoadTripPlannerSkill(SkillPlugin):
    name = "road_trip_planner"
    description = "Plan a road trip with route, rest stops, gas stations, ..."

    def __init__(self, llm_call=None):  # LLM optional — has fallback
        ...

    # Actions: plan, add_stop, get_plan, create_todos
    # Features: LLM-based planning with simple fallback,
    #           hotel booking todos, stop management
    # Extra params: return_date, avoid_highways, scenic_route, pet_friendly
```

> **API change from design:** Constructor takes `llm_call` instead of
> three skill references.  The LLM handles planning directly; atomic
> skills are called by the VP orchestrator when it invokes this composite.

### 8.3 How the VP Spawns a Composite

```python
# Inside VacationPlannerOrchestrator._handle_preparation():

if self._trip.transport_mode == "drive":
    road_trip_skill = skill_registry.get("road_trip_planner")
    if road_trip_skill:
        result = road_trip_skill.execute(
            action="plan",
            origin=self._trip.model_extra.get("home_city", "Home"),
            destination=self._trip.destination,
            travel_date=self._trip.start_date,
            preferences={
                "max_drive_hours": 6,
                "hotel_type": "mid-range",
                "food_preferences": "family-friendly",
            },
        )
        actions_taken.append(f"Planned road trip: {result['summary']}")
        self._trip.road_trip_id = result.get("plan_id")
```

---

## 9. Scheduled Check-Ins

### 9.1 How Check-Ins Work

When the orchestrator creates a trip, it also schedules future check-ins:

```python
def _schedule_checkins(self, trip: Trip, now_iso: str) -> None:
    """Schedule check-in timers based on trip dates."""
    start = datetime.fromisoformat(trip.start_date)
    now = datetime.fromisoformat(now_iso)

    # 1 month before: review progress
    one_month = start - timedelta(days=30)
    if one_month > now:
        self._store.save_checkin(TripCheckIn(
            checkin_id=str(uuid.uuid4()),
            trip_id=trip.trip_id,
            scheduled_at=one_month.isoformat(),
            purpose="one_month_review",
        ))

    # 2 weeks before: final prep
    two_weeks = start - timedelta(days=14)
    if two_weeks > now:
        self._store.save_checkin(TripCheckIn(
            checkin_id=str(uuid.uuid4()),
            trip_id=trip.trip_id,
            scheduled_at=two_weeks.isoformat(),
            purpose="final_preparation",
        ))
```

### 9.2 Scheduler Integration

The existing `TaskScheduler` (APScheduler-based) fires check-ins:

```python
# In src/scheduler/service.py — add orchestrator check-in job type:

async def _run_orchestrator_checkin(self, orchestrator_name: str, checkin_id: str):
    """Fire an orchestrator check-in."""
    orch = self.orchestrator_registry.get(orchestrator_name)
    if orch:
        response = await orch.check_in(
            llm_call=self.llm_call,
            rag_search=self.rag_search,
            skill_registry=self.skill_registry,
            now_iso=now_iso(),
        )
        if response and response.message:
            # Deliver check-in message to user via active channel
            await self.deliver_to_user(response.message)
```

### 9.3 Check-In Flow (1 Month Before Trip)

```
Scheduler fires "one_month_review" check-in
  → VP.check_in() called
  → VP searches RAG: has itinerary been ingested?
  → VP searches RAG: what do we know about the destinations?
  → VP checks: what todos are still open?
  → VP uses LLM to generate a progress report
  → VP creates new todos for items that need attention
  → VP returns OrchestratorResponse with summary
  → Response delivered to user via channel
```

---

## 10. LLM Interaction Patterns

### 10.1 The Three-Way Partnership

```
┌─────────────────────────────────────────────────────────┐
│                                                         │
│   ┌──────────┐    decisions    ┌──────────────────┐    │
│   │          │ ──────────────→ │                  │    │
│   │   User   │                 │  Orchestrator    │    │
│   │          │ ←────────────── │  (VP)            │    │
│   └──────────┘    questions    │                  │    │
│        │          & status     │  - State machine │    │
│        │                      │  - Phase logic   │    │
│     real-world                 │  - Accountability│    │
│     answers                    └────────┬─────────┘    │
│        │                                │              │
│        │                                │ calls        │
│        ▼                                ▼              │
│   ┌──────────────────────────────────────────────┐    │
│   │                    LLM                        │    │
│   │                                                │    │
│   │  - Natural language understanding              │    │
│   │  - Research (via web search tool)              │    │
│   │  - Data extraction from free text              │    │
│   │  - Analysis and suggestions                    │    │
│   │  - Response generation                         │    │
│   │                                                │    │
│   │  NOT responsible for:                          │    │
│   │  - Ensuring nothing is dropped                 │    │
│   │  - Tracking workflow state                     │    │
│   │  - Scheduling future actions                   │    │
│   └──────────────────────────────────────────────┘    │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

### 10.2 LLM Call Patterns Within the Orchestrator

| Pattern | When | Example |
|---------|------|---------|
| **Extraction** | Parse user's natural language into structured data | "We're going on a cruise in 3 months" → `{trip_type: cruise, timeframe: 3mo}` |
| **Analysis** | Analyze RAG/web results and generate insights | "Based on past trips, user prefers historic sites over beaches" |
| **Generation** | Create natural language responses or documents | Generate follow-up questions, packing lists, progress reports |
| **Research** | Use web search results to answer questions | "What vaccines are needed for Caribbean cruise ports?" |
| **Classification** | Determine intent within the orchestrator | Is this message adding new trip info, asking a question, or requesting changes? |

### 10.3 Prompt Templates

The orchestrator uses structured prompt templates, not free-form prompts:

```python
class Prompts:
    EXTRACT_TRIP = """
    Analyze this message and extract vacation/trip details.
    Message: "{message}"
    Known data: {current_state}
    Extract JSON with these fields: {fields}
    Use null for unknown. Return JSON only.
    """

    ANALYZE_CONTEXT = """
    Trip: {trip_summary}
    RAG results: {rag_evidence}
    User message: "{message}"

    Analyze the context and provide:
    1. Relevant findings from past trips
    2. Suggestions based on preferences
    3. Actionable next steps
    """

    GENERATE_FOLLOWUP = """
    Trip planning progress: {progress}
    Missing information: {missing}
    Generate a friendly follow-up question.
    """
```

---

## 11. File Structure

```
src/plugins/orchestrators/
├── __init__.py
├── base.py                          # OrchestratorPlugin ABC, OrchestratorResponse, OrchestratorStatus
├── registry.py                      # OrchestratorRegistry
│
└── vacation/
    ├── __init__.py
    ├── planner.py                   # VacationPlannerOrchestrator (~1200 lines, 33 methods)
    ├── models.py                    # Trip, TripCheckIn, TripType, TravelParty, VacationPhase
    ├── store.py                     # TripStore (SQLite — trips + checkins tables)
    ├── extractor.py                 # TripExtractor (LLM-assisted extraction + Phase 2 parsers)
    └── prompts.py                   # 16 prompt templates + helpers

src/plugins/skills/
├── ...existing...
└── road_trip_planner.py             # RoadTripPlannerSkill (composite — plan, stop, todos)

tests/
├── test_orchestrators.py            # 16 tests (ABC, Response, Registry)
└── test_vacation_planner.py         # 75 tests (models, store, extractors, prompts, Phase 1–4 integration)
```

> **Total: 1084 tests passing** (91 orchestrator + 993 existing)

---

## 12. Implementation Phases

### Phase 1: Foundation (MVP) ✅ Complete

**Goal:** Prove the orchestrator pattern works end-to-end across sessions.

- [x] `OrchestratorPlugin` ABC in `src/plugins/orchestrators/base.py`
- [x] `OrchestratorRegistry` in `src/plugins/orchestrators/registry.py`
- [x] Trip data model (`Trip`, `TripType`, `TravelParty`) in `vacation/models.py`
- [x] `TripStore` with SQLite persistence in `vacation/store.py`
- [x] `TripExtractor` with LLM-assisted extraction in `vacation/extractor.py`
- [x] `VacationPlannerOrchestrator` with `initial_planning` phase in `vacation/planner.py`
- [x] Pipeline integration in `src/main.py` (orchestrator check before ActionClassifier)
- [x] ActionClassifier integration (recognize vacation intent, suggest activation)
- [x] Unit tests for TripStore, TripExtractor, and VacationPlanner phases

**Exit criteria:** User says "I'm planning a trip in 3 months" → VP activates → extracts details → asks follow-ups → creates calendar event + todos → state persists → next message continues where left off.

### Phase 2: Itinerary & RAG Integration ✅ Complete

**Goal:** VP can find and process itineraries, cross-reference past trips.

- [x] Email itinerary search (via email_ops skill)
- [x] RAG search for past trip notes and preferences
- [x] LLM analysis of RAG results (likes/dislikes extraction)
- [x] Excursion suggestions based on past behavior
- [x] Itinerary confirmation and port-of-call extraction
- [x] Intent detection (keyword + LLM fallback) for itinerary phase
- [x] 5 sub-handlers: provide_itinerary, search_email, confirm, research, default

### Phase 3: Scheduled Check-Ins & Document Checks ✅ Complete

**Goal:** VP proactively checks in and ensures nothing is dropped.

- [x] Check-in scheduling (60, 30, 14, 7 days before trip)
- [x] Scheduler integration via `run_orchestrator_checkins()` in main.py
- [x] Passport/visa/vaccine reminder todos
- [x] Document check prompts (does the user have their passport?)
- [x] Progress reports via check-in messages with RAG search
- [x] Enhanced `check_in()` — 100+ lines with RAG, docs, LLM analysis

### Phase 4: Preparation & Sub-Workflows ✅ Complete

**Goal:** VP handles final preparation and spawns sub-workflows.

- [x] Packing list generation (RAG for past lists + LLM for customization)
- [x] RoadTripPlanner composite skill (plan, add_stop, get_plan, create_todos)
- [x] VP spawning RoadTripPlanner for drive-to-port
- [x] Final preparation checklist (comprehensive, timeline-aware)
- [x] Document check within preparation phase

### Phase 5: Rich Features 🔲 Planned

**Goal:** Extend VP with booking, active trip, and post-trip features.

- [ ] **Booking tracking** — Record flight/hotel/excursion confirmations, link to calendar
- [ ] **Active trip mode** — Real-time updates during the trip (port arrivals, excursion reminders)
- [ ] **Post-trip review** — Capture lessons learned, rate excursions, photo organization
- [ ] **Multi-trip management** — Support parallel trips (e.g., planning next trip while on current)
- [ ] **External integrations** — Viator API for excursion booking, cruise line APIs
- [ ] **Medication orchestrator** — Separate orchestrator for medication tracking during travel
- [ ] **Web search integration** — Live weather, port conditions, local events
- [ ] **Sharing** — Export trip plan to Google Docs / OneDrive for travel companions
- [ ] **Budget tracking** — Track spending against trip budget
- [ ] **Offline mode** — Cached packing lists and itineraries for when connectivity is poor

---

## 13. Testing Strategy

**Current:** 91 orchestrator tests + 993 existing = **1084 total tests passing**

### Test Inventory

| Test File | Tests | Coverage |
|-----------|-------|----------|
| `test_orchestrators.py` | 16 | ABC, Response, Registry (register, activate, deactivate, replace, etc.) |
| `test_vacation_planner.py` | 75 | Trip model, TripStore, CheckIns, Extractor, Phase 1–4 integration, all prompts |

### Unit Tests

| Component | Test Focus | Count |
|-----------|-----------|-------|
| `OrchestratorPlugin` ABC | Cannot instantiate, stub implements interface, can_handle, handle_message | 4 |
| `OrchestratorResponse` | Defaults, full construction | 2 |
| `OrchestratorRegistry` | Register, get, list, activate, deactivate, replace, unregister, contains | 10 |
| `Trip` model | Defaults, roundtrip serialization, context_block, minimal | 4 |
| `TripStore` | CRUD, active lookup, list, delete, update | 7 |
| `TripCheckInStore` | Save, pending, mark complete | 3 |
| `TripExtractor` | Merge, preserve existing, invalid enum, JSON parsing (clean, fences, invalid) | 6 |
| `GetMissingFields` | Missing destination, missing dates, complete | 3 |
| Itinerary Parsing | Email itinerary found/not-found, preferences, excursions, ports | 7 |
| Phase 2 Integration | Provide itinerary, email search, confirm, intent detection | 5 |
| Phase 2 Prompts | Email, preferences, excursions, ports, confirm | 5 |
| `_days_until` | Future, past, None, invalid | 4 |
| Check-in Scheduling | Creates records, no duplicate, no dates | 3 |
| Enhanced Check-in | Returns report, no trip, near/far document check, marks complete | 5 |
| Phase 3 Prompts | Check-in analysis, document check, document todos, reminder | 4 |
| `RoadTripPlanner` | Basic plan, missing args, with LLM, add_stop, get_plan, create_todos, schema | 9 |
| Phase 4 Integration | Packing list, road trip, checklist, document check, default options | 5 |
| Phase 4 Prompts | Packing list, road trip, final checklist | 3 |

### Integration Test Scenarios

| Scenario | What It Proves | Tested? |
|----------|---------------|---------|
| Full initial planning flow | User message → extraction → calendar/todo creation → response | ✅ |
| State persistence | Create trip → close session → reopen → trip still active | ✅ |
| Phase transition | Dates + destination → phase changes from initial_planning to itinerary_building | ✅ |
| Orchestrator → skill delegation | VP calls calendar_ops and todo_ops correctly | ✅ |
| Itinerary from email | email_ops search → LLM analysis → port extraction → save | ✅ |
| Itinerary confirmation | Confirm → preferences → excursion suggestions | ✅ |
| Check-in scheduling | Schedule at 60/30/14/7 days, no duplicates | ✅ |
| Check-in with RAG | RAG search → LLM analysis → document check → todos | ✅ |
| Road trip spawning | VP → RoadTripPlannerSkill → plan + hotel todos | ✅ |
| Packing list generation | RAG past lists + LLM → categorized list | ✅ |

### Manual Test Scenarios

1. **Happy path:** "I'm planning a family cruise in 3 months" → full initial planning
2. **Sparse info:** "Thinking about a trip" → VP asks for details
3. **Rich info:** "Family cruise to Caribbean, Jan 15-29, flying from NYC" → immediate setup
4. **Resume:** Close browser, come back, say "any updates on my trip?" → VP resumes
5. **Off-topic during planning:** "What's the weather?" → VP suspends, normal pipeline answers
6. **Email itinerary:** "Check my email for the cruise booking" → email search → itinerary extraction
7. **Packing list:** "Generate a packing list" → categorized list based on trip details
8. **Road trip:** "Plan the drive to the cruise port" → route with stops and hotels

---

## 14. Open Questions

| Question | Status | Current Thinking |
|----------|--------|-----------------|
| **Multiple active orchestrators?** | Decided | One at a time. A "medication planner" would need its own activation model. |
| **Orchestrator timeout?** | Decided | No auto-deactivation. Manual deactivation only. |
| **Orchestrator vs channel?** | Decided | Yes — `run_orchestrator_checkins()` in main.py enables proactive messaging via channels. |
| **Shared state between orchestrators?** | Decided | VP-owned state. RoadTripPlanner is stateless (composite skill, not orchestrator). |
| **LLM model routing?** | Decided | Fast model for extraction/classification, strong model for analysis. Uses `_orchestrator_llm_call()` with analysis route. |
| **Undo / rollback?** | Deferred | Not in MVP. Users can delete via todo_ops. Could add in Phase 5. |
| **Booking tracking?** | Phase 5 | How to track flight/hotel confirmations? Options: manual entry, email parsing, API integration. |
| **Active trip mode?** | Phase 5 | How to handle real-time updates during the trip? Options: separate phase, different activation model. |
| **Multi-trip management?** | Phase 5 | How to handle planning next trip while on current one? Options: trip priority, switch active trip. |
