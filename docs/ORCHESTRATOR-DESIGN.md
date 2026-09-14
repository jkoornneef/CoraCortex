# Orchestrator & Composite Plugin Design

This document defines the architecture for **Orchestrator Plugins** and
**Composite Skills** — the third plugin family in CoraCorchestra, extending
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
        self._active: str | None = None  # name of active orchestrator

    def register(self, orch: OrchestratorPlugin) -> None: ...
    def get_active(self) -> OrchestratorPlugin | None: ...
    def activate(self, name: str) -> None: ...
    def deactivate(self) -> None: ...
    def list_all(self) -> list[OrchestratorPlugin]: ...
```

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

```python
# src/plugins/orchestrators/vacation/planner.py

from ..base import OrchestratorPlugin, OrchestratorResponse, OrchestratorStatus
from .models import Trip, TripType, TravelParty, VacationPhase, TripCheckIn
from .store import TripStore
from .extractor import TripExtractor
import uuid


class VacationPlannerOrchestrator(OrchestratorPlugin):
    """Multi-phase vacation planning orchestrator.

    Phases:
        initial_planning  → gather basic trip info
        itinerary_building → research, email check, RAG lookup
        booking           → track bookings (future)
        preparation       → packing, docs, road trip
        active            → trip underway (future)
        post_trip         → review, lessons (future)
    """

    def __init__(self, trip_store: TripStore):
        self._store = trip_store
        self._extractor = TripExtractor()
        self._trip: Trip | None = None

    @property
    def name(self) -> str:
        return "vacation_planner"

    @property
    def description(self) -> str:
        return (
            "Long-running vacation/trip planning. Handles research, booking "
            "tracking, document checks, packing lists, and road trip coordination. "
            "Activate when user mentions planning a trip, vacation, cruise, or travel."
        )

    @property
    def phase(self) -> str:
        if self._trip:
            return self._trip.phase
        return "uninitialized"

    @property
    def status(self) -> OrchestratorStatus:
        if self._trip:
            return OrchestratorStatus(self._trip.status)
        return OrchestratorStatus.ACTIVE

    def get_context(self) -> list[dict[str, str]] | None:
        if not self._trip:
            return None
        return [{
            "source": "vacation_planner",
            "content": (
                f"Active trip: {self._trip.name}\n"
                f"Phase: {self._trip.phase}\n"
                f"Destination: {self._trip.destination or 'TBD'}\n"
                f"Dates: {self._trip.start_date or 'TBD'} to {self._trip.end_date or 'TBD'}\n"
                f"Type: {self._trip.trip_type or 'TBD'}\n"
                f"Party: {self._trip.travel_party or 'TBD'}\n"
            ),
        }]

    async def handle_message(
        self, message, history, *, llm_call, rag_search, skill_registry, now_iso
    ) -> OrchestratorResponse:
        # Load or create trip
        if not self._trip:
            self._trip = self._store.get_active_trip()

        phase = self._determine_phase()

        if phase == VacationPhase.INITIAL_PLANNING:
            return await self._handle_initial_planning(
                message, history, llm_call, rag_search, skill_registry, now_iso
            )
        elif phase == VacationPhase.ITINERARY_BUILDING:
            return await self._handle_itinerary_building(
                message, history, llm_call, rag_search, skill_registry, now_iso
            )
        elif phase == VacationPhase.PREPARATION:
            return await self._handle_preparation(
                message, history, llm_call, rag_search, skill_registry, now_iso
            )
        else:
            return OrchestratorResponse(
                message=f"Trip is in '{phase.value}' phase. What would you like to do?",
            )

    # ── Phase: Initial Planning ──

    async def _handle_initial_planning(
        self, message, history, llm_call, rag_search, skill_registry, now_iso
    ) -> OrchestratorResponse:
        # 1. Use LLM to extract trip details from natural language
        extraction = self._extractor.extract(message, history, llm_call)

        # 2. Merge extracted data into trip
        if not self._trip:
            self._trip = Trip(
                trip_id=str(uuid.uuid4()),
                name=extraction.get("name", "Planned Trip"),
                created_at=now_iso,
                updated_at=now_iso,
            )
        self._merge_extraction(self._trip, extraction)
        self._store.save_trip(self._trip)

        # 3. Determine what's still missing
        missing = self._get_missing_fields(self._trip)

        # 4. If we have enough for initial setup, create calendar + todos
        actions_taken = []
        if self._trip.start_date and self._trip.destination:
            cal_skill = skill_registry.get("calendar_ops")
            if cal_skill:
                cal_skill.execute(
                    action="create",
                    summary=self._trip.name,
                    start_time=self._trip.start_date,
                    end_time=self._trip.end_date or self._trip.start_date,
                )
                actions_taken.append(f"Created calendar event: {self._trip.name}")

            todo_skill = skill_registry.get("todo_ops")
            if todo_skill:
                for todo in self._generate_initial_todos(self._trip, now_iso):
                    todo_skill.execute(**todo)
                    actions_taken.append(f"Created todo: {todo['title']}")

        # 5. Generate response — ask for missing info or confirm setup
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
            return OrchestratorResponse(
                message=(
                    f"Great! I've set up your trip: {self._trip.name}.\n"
                    f"Destination: {self._trip.destination}\n"
                    f"Dates: {self._trip.start_date} to {self._trip.end_date}\n\n"
                    + "\n".join(f"✓ {a}" for a in actions_taken)
                    + "\n\nI'll keep tracking this trip. Just let me know when "
                    "you have more details (itinerary, bookings, etc.)!"
                ),
                actions_taken=actions_taken,
            )

    # ── Phase: Itinerary Building ──

    async def _handle_itinerary_building(
        self, message, history, llm_call, rag_search, skill_registry, now_iso
    ) -> OrchestratorResponse:
        actions_taken = []
        context_pieces = []

        # 1. Check if itinerary is in email
        email_skill = skill_registry.get("email_ops")
        if email_skill and not self._trip.itinerary_raw:
            email_result = email_skill.execute(
                action="search", query=f"{self._trip.destination} itinerary"
            )
            # Use LLM to determine if any email contains an itinerary
            # ... (LLM analyzes email results)

        # 2. Search RAG for past trip notes
        rag_results = rag_search(f"{self._trip.destination} trip notes")
        if rag_results:
            context_pieces.append(("past_trips", rag_results))

        # 3. Search RAG for preferences
        pref_results = rag_search("travel preferences likes dislikes")
        if pref_results:
            context_pieces.append(("preferences", pref_results))

        # 4. Use LLM to analyze and suggest
        analysis_prompt = self._build_analysis_prompt(
            self._trip, context_pieces, message
        )
        analysis = llm_call(analysis_prompt, system="You are a travel research assistant.")

        return OrchestratorResponse(
            message=analysis,
            actions_taken=actions_taken,
            needs_input=True,
            context_for_llm="\n\n".join(
                f"[{src}]\n{content}" for src, content in context_pieces
            ),
        )

    # ── Helpers ──

    def _determine_phase(self) -> VacationPhase:
        if not self._trip:
            return VacationPhase.INITIAL_PLANNING
        # Data-completeness-driven phase determination
        if not self._trip.start_date or not self._trip.destination:
            return VacationPhase.INITIAL_PLANNING
        if not self._trip.model_extra.get("itinerary_confirmed"):
            return VacationPhase.ITINERARY_BUILDING
        if not self._trip.model_extra.get("bookings_complete"):
            return VacationPhase.BOOKING
        return VacationPhase.PREPARATION

    def _generate_initial_todos(self, trip: Trip, now_iso: str) -> list[dict]:
        """Generate standard initial todos based on trip type."""
        todos = []
        # Always: check passport
        todos.append({
            "action": "create",
            "title": f"Check passport validity for {trip.destination}",
            "priority": "high",
        })
        # Cruise-specific: check visa/vaccine requirements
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
        return todos

    async def check_in(self, *, llm_call, rag_search, skill_registry, now_iso):
        """Scheduled check-in — e.g., 1 month before trip."""
        # ... check for updates, search RAG, suggest next steps
        pass
```

### 7.5 TripExtractor (LLM-Assisted Data Extraction)

```python
# src/plugins/orchestrators/vacation/extractor.py

class TripExtractor:
    """Uses the LLM to extract structured trip data from natural language."""

    def extract(self, message: str, history: list[dict], llm_call) -> dict:
        """Extract trip details from user message + conversation history."""

        prompt = f"""
Analyze this message and extract vacation/trip details.

Message: "{message}"

Recent conversation:
{self._format_history(history[-6:])}

Extract into this JSON structure (use null for unknown fields):
{{
    "name": "descriptive trip name",
    "trip_type": "cruise|flight_resort|road_trip|business|backpacking|other|null",
    "travel_party": "solo|couple|family|friends|business_group|null",
    "destination": "location name or null",
    "start_date": "ISO date or null",
    "end_date": "ISO date or null",
    "duration_days": number or null,
    "transport_mode": "drive|fly|cruise|train|null",
    "inferred_from_context": ["list of clues you used"]
}}

Rules:
- Only extract what is explicitly stated or strongly implied
- "family vacation" → travel_party=family, trip_type inferred from context
- "3 months from now" → calculate the actual date
- "drive to cruise port" → transport_mode includes "drive" (may change later)
"""

        response = llm_call(
            prompt,
            system="Extract structured trip data. Respond with JSON only."
        )
        return self._parse_json(response)

    def generate_followup(self, trip: Trip, missing: list[str], llm_call) -> str:
        """Generate a natural follow-up question for missing info."""

        prompt = f"""
We're planning a trip. Here's what we know:
- Destination: {trip.destination or 'unknown'}
- Dates: {trip.start_date or 'unknown'} to {trip.end_date or 'unknown'}
- Type: {trip.trip_type or 'unknown'}
- Party: {trip.travel_party or 'unknown'}
- Transport: {trip.transport_mode or 'unknown'}

Missing: {', '.join(missing)}

Generate a friendly, conversational follow-up question to get the missing info.
Combine multiple questions naturally if several fields are missing.
Example: "Sounds exciting! When are you thinking of going, and how long will the trip be?"
"""

        return llm_call(
            prompt,
            system="Generate a natural, friendly follow-up question."
        )
```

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

```python
# src/plugins/skills/road_trip_planner.py

class RoadTripPlannerSkill(SkillPlugin):
    """Plan a road trip with stops, rest breaks, and hotels.

    This is a composite skill — it coordinates multiple atomic skills
    (calendar, todo, web search) in a single LLM tool call.
    """

    name = "road_trip_planner"
    description = "Plan a road trip with route, stops, hotels, and timing"

    def __init__(self, calendar_skill, todo_skill, web_search_skill):
        self._calendar = calendar_skill
        self._todos = todo_skill
        self._web = web_search_skill

    def get_tool_schema(self) -> SkillSchema:
        return SkillSchema(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["plan", "add_stop", "get_plan"],
                    },
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "travel_date": {"type": "string"},
                    "preferences": {
                        "type": "object",
                        "properties": {
                            "max_drive_hours": {"type": "number"},
                            "hotel_type": {"type": "string"},
                            "food_preferences": {"type": "string"},
                        },
                    },
                },
                "required": ["action"],
            },
        )

    def execute(self, action: str, **kwargs) -> dict:
        if action == "plan":
            return self._plan_trip(**kwargs)
        elif action == "add_stop":
            return self._add_stop(**kwargs)
        elif action == "get_plan":
            return self._get_plan(**kwargs)

    def _plan_trip(self, origin, destination, travel_date, preferences=None) -> dict:
        # 1. Use web search to find distance / driving time
        # 2. Calculate stops based on max_drive_hours
        # 3. Search for hotels at stop locations
        # 4. Create todos for booking hotels
        # 5. Create calendar events for travel days
        # 6. Return the plan
        ...
```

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
    ├── planner.py                   # VacationPlannerOrchestrator
    ├── models.py                    # Trip, TripCheckIn, TripType, TravelParty, VacationPhase
    ├── store.py                     # TripStore (SQLite)
    ├── extractor.py                 # TripExtractor (LLM-assisted extraction)
    └── prompts.py                   # Prompt templates

src/plugins/skills/
├── ...existing...
└── road_trip_planner.py             # RoadTripPlannerSkill (composite, future)
```

---

## 12. Implementation Phases

### Phase 1: Foundation (MVP)

**Goal:** Prove the orchestrator pattern works end-to-end across sessions.

- [ ] `OrchestratorPlugin` ABC in `src/plugins/orchestrators/base.py`
- [ ] `OrchestratorRegistry` in `src/plugins/orchestrators/registry.py`
- [ ] Trip data model (`Trip`, `TripType`, `TravelParty`) in `vacation/models.py`
- [ ] `TripStore` with SQLite persistence in `vacation/store.py`
- [ ] `TripExtractor` with LLM-assisted extraction in `vacation/extractor.py`
- [ ] `VacationPlannerOrchestrator` with `initial_planning` phase in `vacation/planner.py`
- [ ] Pipeline integration in `src/main.py` (orchestrator check before ActionClassifier)
- [ ] ActionClassifier integration (recognize vacation intent, suggest activation)
- [ ] Unit tests for TripStore, TripExtractor, and VacationPlanner phases

**Exit criteria:** User says "I'm planning a trip in 3 months" → VP activates → extracts details → asks follow-ups → creates calendar event + todos → state persists → next message continues where left off.

### Phase 2: Itinerary & RAG Integration

**Goal:** VP can find and process itineraries, cross-reference past trips.

- [ ] Email itinerary search (via email_ops skill)
- [ ] RAG search for past trip notes and preferences
- [ ] LLM analysis of RAG results (likes/dislikes extraction)
- [ ] Excursion suggestions based on past behavior
- [ ] Itinerary confirmation and port-of-call extraction

### Phase 3: Scheduled Check-Ins & Document Checks

**Goal:** VP proactively checks in and ensures nothing is dropped.

- [ ] Check-in scheduling (1 month, 2 weeks before trip)
- [ ] Scheduler integration for orchestrator check-in jobs
- [ ] Passport/visa/vaccine reminder todos
- [ ] Document check prompts (does the user have their passport?)
- [ ] Progress reports via check-in messages

### Phase 4: Preparation & Sub-Workflows

**Goal:** VP handles final preparation and spawns sub-workflows.

- [ ] Packing list generation (RAG for past lists + LLM for customization)
- [ ] RoadTripPlanner composite skill
- [ ] VP spawning RoadTripPlanner for drive-to-port
- [ ] Final preparation checklist

### Phase 5: Rich Features (Future)

- [ ] Booking tracking integration
- [ ] Active trip support (real-time updates during trip)
- [ ] Post-trip review and lessons learned
- [ ] Multi-trip management (parallel trips)
- [ ] External booking integration (Viator, cruise line APIs)
- [ ] Medication orchestrator integration

---

## 13. Testing Strategy

### Unit Tests

| Component | Test Focus |
|-----------|-----------|
| `TripStore` | CRUD, active trip lookup, check-in scheduling |
| `TripExtractor` | JSON parsing, null handling, date calculation |
| `VacationPlanner` | Phase determination, initial todo generation, state transitions |
| `OrchestratorRegistry` | Activation, deactivation, singleton enforcement |

### Integration Tests

| Scenario | What It Proves |
|----------|---------------|
| Full initial planning flow | User message → extraction → calendar/todo creation → response |
| State persistence | Create trip → close session → reopen → trip still active |
| Phase transition | Add dates + destination → phase changes from initial_planning to itinerary_building |
| Orchestrator → skill delegation | VP calls calendar_ops and todo_ops correctly |

### Manual Test Scenarios

1. **Happy path:** "I'm planning a family cruise in 3 months" → full initial planning
2. **Sparse info:** "Thinking about a trip" → VP asks for details
3. **Rich info:** "Family cruise to Caribbean, Jan 15-29, flying from NYC" → immediate setup
4. **Resume:** Close browser, come back, say "any updates on my trip?" → VP resumes
5. **Off-topic during planning:** "What's the weather?" → VP suspends, normal pipeline answers

---

## 14. Open Questions

These are intentionally left unresolved for now. They will be answered as
we gain real usage data from Phase 1–2.

| Question | Current Thinking |
|----------|-----------------|
| **Multiple active orchestrators?** | Start with one at a time. A "medication planner" would need its own activation model. |
| **Orchestrator timeout?** | Should an inactive orchestrator auto-deactivate? Start with manual deactivation only. |
| **Orchestrator vs channel?** | Should the VP be able to proactively message the user (e.g., check-in alerts)? Yes, via the channel adapter. |
| **Shared state between orchestrators?** | VP spawning a road trip — does the road trip composite get its own state or share VP state? Start with VP-owned state. |
| **LLM model routing?** | Should orchestrators use the fast model for extraction and strong model for analysis? Yes — route via existing model router. |
| **Undo / rollback?** | If VP creates a todo that's wrong, can the user undo it? Not in MVP — they can delete via todo_ops. |
