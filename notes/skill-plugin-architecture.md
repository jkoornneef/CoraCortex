# Architecture Design: Skill Plugin System & Action Routing

## 1. Purpose

This document defines the architecture for **action-oriented skill plugins** and the **action routing pipeline** that enables CoraCortex to go beyond question-answering into task execution, planning, and multi-step workflow orchestration.

It works alongside the existing design document (`design doc.md`) and extends **Category 4 (Skills)** of the plugin model from simple tool-calling into a rich, composable skill ecosystem.



---

## 2. Problem Statement

The current pipeline handles "I have a question" queries well:

```
User → QueryAnalyzer → RAG/Web search → ResponseGenerator → Answer
```

But it cannot handle:

1. **Action requests**: "I have a haircut tomorrow at 2pm" → should create a calendar event
2. **Context-aware answers**: "What do I have tomorrow?" → should search calendar + todos, not just documents
3. **Implicit actions**: "I need to get a haircut soon" → should create a todo with appropriate priority/due date
4. **Multi-step planning**: "I'm planning a 14-day cruise in 4 months" → should initiate a planning workflow that creates todos, searches personal knowledge, and progressively fills in details
5. **Cross-skill orchestration**: A vacation planner that coordinates calendar, todos, web search, and personal knowledge retrieval

The system needs a way for the LLM to **decide** which skills to invoke, **execute** them, and **synthesize** the results into a coherent response.

---

## 3. Design Principles

| Principle | Meaning |
|-----------|---------|
| **Skills are tools, not handlers** | Skills expose OpenAI-compatible function schemas. The LLM decides when and how to call them. |
| **Context providers are read-only skills** | A skill can optionally supply context (evidence) for question-answering without side effects. |
| **Classification before invocation** | A lightweight LLM call classifies intent first. Full tool schemas are only sent when actions are needed. |
| **Skills compose, not chain** | Multiple skills can be invoked in a single LLM turn. The LLM orchestrates the order. |
| **Internal store is source of truth** | Calendar and todo data lives in local SQLite. External providers (Google, Todoist) are sync adapters, not authoritative. |
| **Progressive disclosure** | Simple queries get fast answers. Complex planning workflows get multi-step orchestration. |

---

## 4. Architecture Overview

### 4.1 The Skill-Aware Pipeline

```mermaid
graph TD
    A[User Message] --> B[ActionClassifier]
    B --> C{Intent Type}
    C -->|Question| D[Context Providers]
    C -->|Action| E[Collect Skill Schemas]
    C -->|Both| D
    C -->|Both| E
    D --> F[RAG / Web Search]
    E --> G[Tool-Aware Synthesis LLM]
    F --> G
    G -->|Tool Calls| H[Execute Skills]
    H -->|Results| G
    G -->|Final Answer| I[Response]
    H -->|Side Effects| J[(SQLite Store)]
    J --> K[REST API / Web UI]
```

### 4.2 Pipeline Stages

| Stage | Component | Purpose |
|-------|-----------|---------|
| **1. Classify** | `ActionClassifier` | Lightweight LLM call: is this a question, action, or both? Which skills are relevant? |
| **2. Context** | `SkillPlugin.get_context()` | Context providers supply read-only evidence (calendar events, open todos, etc.) |
| **3. Search** | `RAGSearch` + `WebSearchSkill` | Existing search infrastructure for documents and web |
| **4. Synthesize** | `ResponseGenerator` (tool-aware) | LLM receives evidence + skill schemas, decides which tools to call |
| **5. Execute** | `SkillPlugin.execute()` | Skills perform actions (create event, add todo, etc.) |
| **6. Respond** | Final LLM turn | Synthesizes tool results + evidence into a coherent answer |

---

## 5. Skill Plugin Architecture

### 5.1 Skill Plugin Base Class

All skills implement the `SkillPlugin` interface:

```python
class SkillPlugin(ABC):
    """Base class for all skill/action plugins."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier (e.g., 'calendar_ops', 'todo_ops')."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description for LLM context."""

    @abstractmethod
    def get_tool_schema(self) -> SkillSchema:
        """OpenAI function-calling schema for this skill."""

    @abstractmethod
    def execute(self, **kwargs) -> dict:
        """Execute a skill action. Returns result dict."""

    def get_context(self, query: str) -> list[Evidence] | None:
        """Optional: provide read-only context for a query.
        Returns Evidence list or None if not applicable."""
        return None

    def get_capabilities(self) -> SkillCapability:
        """Describe what this skill can do."""
        return SkillCapability(skill_name=self.name)
```

### 5.2 Skill Schema (OpenAI Function Format)

Each skill declares its capabilities as an OpenAI-compatible tool schema:

```python
@dataclass(frozen=True)
class SkillSchema:
    name: str                          # "calendar_ops"
    description: str                   # "Manage calendar events..."
    parameters: dict                   # JSON Schema for function arguments
```

Example for `CalendarOpsSkill`:

```json
{
    "type": "function",
    "function": {
        "name": "calendar_ops",
        "description": "List, search, create, update, or delete calendar events.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "search", "create", "update", "delete"],
                    "description": "The operation to perform"
                },
                "summary": {
                    "type": "string",
                    "description": "Event title (for create/update)"
                },
                "start_time": {
                    "type": "string",
                    "description": "ISO datetime (for create/update)"
                },
                "end_time": {
                    "type": "string",
                    "description": "ISO datetime (for create/update)"
                },
                "query": {
                    "type": "string",
                    "description": "Search keyword (for search/list)"
                },
                "date_range": {
                    "type": "string",
                    "description": "Date range filter: 'today', 'week', 'month', or ISO dates"
                }
            },
            "required": ["action"]
        }
    }
}
```

### 5.3 Skill Capability Metadata

```python
@dataclass(frozen=True)
class SkillCapability:
    skill_name: str
    provides_context: bool = False     # Can answer "what is X?" queries
    has_side_effects: bool = False     # Creates/modifies/deletes data
    context_description: str = ""      # "Upcoming calendar events and todos"
```

This metadata helps the `ActionClassifier` decide which skills to include without loading full schemas.

### 5.4 Skill Registry

```python
class SkillRegistry:
    """Manages skill discovery, schema collection, and capability queries."""

    def __init__(self):
        self._skills: dict[str, SkillPlugin] = {}

    def register(self, skill: SkillPlugin) -> None: ...
    def get(self, name: str) -> SkillPlugin | None: ...
    def all_schemas(self) -> list[SkillSchema]: ...
    def context_providers(self) -> list[SkillPlugin]: ...
    def skills_with_side_effects(self) -> list[SkillPlugin]: ...
    def get_handlers(self) -> dict[str, Callable]: ...
```

The registry replaces the current `skills: dict[str, Any]` in `AppRegistry`.

---

## 6. Action Classification

### 6.1 The ActionClassifier

A lightweight LLM call that classifies user intent before the synthesis stage:

```python
class ActionClassifier:
    """Classify user intent into question/action/both + relevant skills."""

    def classify(self, query: str, available_skills: list[SkillSchema]) -> ActionPlan:
        """LLM call to classify intent and identify relevant skills."""

@dataclass(frozen=True)
class ActionPlan:
    intent: IntentType                  # QUESTION | ACTION | BOTH
    search_type: str                    # "document_search" | "web_search" | "hybrid" | "none"
    relevant_skills: tuple[str, ...]    # skill names to invoke
    context_sources: tuple[str, ...]    # context providers to query
    reasoning: str
    keywords_to_search: tuple[str, ...] = ()
```

### 6.2 Classification Prompt

The classifier receives:
- The user query
- Available skill names + descriptions (NOT full schemas — saves tokens)
- Current date/time context

And returns a structured `ActionPlan`:

```
User Query: "I have a haircut tomorrow at 2pm"

Available skills:
- calendar_ops: Manage calendar events (list, search, create, update, delete)
- todo_ops: Manage tasks and to-dos (list, search, create, update, delete, complete)
- email_ops: Read, search, send, reply, move, copy, or delete emails
- web_search: Search the web for current events, facts, or local information

Response:
{
    "intent": "action",
    "search_type": "none",
    "relevant_skills": ["calendar_ops"],
    "context_sources": [],
    "reasoning": "User wants to create a calendar event for a haircut appointment",
    "keywords_to_search": []
}
```

### 6.3 Why Two-Phase?

| Approach | Pros | Cons |
|----------|------|------|
| **All-tools always** | Simple | Sends all skill schemas every query (token waste) |
| **Keyword pre-filter** | Fast | Brittle, misses novel phrasings |
| **Two-phase classify → route** | Efficient, flexible | Extra LLM call (but fast/cheap model) |

The two-phase approach uses a **fast, cheap model** for classification (existing `analysis` route), then only sends relevant skill schemas to the **synthesis model**. This keeps token costs low while maintaining flexibility.

---

## 7. Context Provider Pattern

### 7.1 How Context Providers Work

Skills that implement `get_context()` can supply read-only evidence for question-answering:

```python
class CalendarOpsSkill(SkillPlugin):
    def get_context(self, query: str) -> list[Evidence] | None:
        """Return upcoming calendar events as evidence."""
        # Parse query for date references
        # Query calendar store
        # Return as Evidence objects with stable IDs for citation
        return [
            Evidence(
                evidence_id="cal:2024-01-16:haircut",
                content="Haircut appointment at 2:00 PM",
                source_path="calendar",
                evidence_type=EvidenceType.SKILL,
            )
        ]
```

### 7.2 Context in the Synthesis Prompt

Context providers feed into the same evidence pipeline as RAG results:

```
User Query: "What do I have tomorrow?"

Evidence from calendar:
[cal:2024-01-16:haircut] Haircut appointment at 2:00 PM
[cal:2024-01-16:meeting] Team standup at 10:00 AM

Evidence from todos:
[todo:abc123] Buy groceries (due: 2024-01-16, priority: medium)
[todo:def456] Call dentist (due: 2024-01-16, priority: high)

Based on the above, answer the user's question...
```

---

## 8. Tool-Aware Synthesis

### 8.1 The Synthesis LLM with Tools

When actions are needed, the synthesis LLM receives:
1. **Evidence** from context providers + RAG/web search
2. **Tool schemas** from relevant skills
3. **Instruction** to use tools when appropriate

The LLM can then:
- Answer the question using evidence
- Call a skill to perform an action
- Do both in a single turn

### 8.2 Multi-Iteration Tool Calling

The existing `ChatAgent.run()` already supports multi-iteration tool calling (up to `MAX_TOOL_ITERATIONS`). This means the LLM can:

1. Call `calendar_ops(action="list", date_range="tomorrow")` to check the schedule
2. Then call `todo_ops(action="create", title="Get haircut", due_date="2024-01-16")` to add a todo
3. Then synthesize a final answer incorporating both results

### 8.3 Handler Wrapping

Skills are wrapped into handler functions that the `ChatAgent` tool loop can call:

```python
def _wrap_skill(skill: SkillPlugin) -> Callable:
    def handler(args: dict) -> dict:
        return skill.execute(**args)
    return handler

handlers = {
    "calendar_ops": _wrap_skill(calendar_skill),
    "todo_ops": _wrap_skill(todo_skill),
}
```

---

## 9. Calendar & Todo Data Models

### 9.1 TodoItem

```python
class TodoPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"

class TodoStatus(str, Enum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    CANCELLED = "cancelled"

@dataclass
class TodoItem:
    todo_id: str
    title: str
    description: str = ""
    priority: TodoPriority = TodoPriority.MEDIUM
    status: TodoStatus = TodoStatus.OPEN
    due_date: str | None = None           # ISO datetime or date string
    due_date_all_day: bool = True
    tags: tuple[str, ...] = ()
    created_at: str = ""
    updated_at: str = ""
    completed_at: str | None = None
    external_id: str | None = None        # For sync with external providers
    external_source: str | None = None    # "todoist", "ms_todo", "internal"
```

### 9.2 CalendarEvent

```python
@dataclass
class CalendarEvent:
    event_id: str
    summary: str
    description: str = ""
    location: str = ""
    start_time: str = ""                  # ISO datetime
    end_time: str = ""                    # ISO datetime
    all_day: bool = False
    recurrence: str | None = None         # RFC 5545 RRULE
    calendar_id: str = "default"
    tags: tuple[str, ...] = ()
    created_at: str = ""
    updated_at: str = ""
    external_id: str | None = None
    external_source: str | None = None    # "google", "outlook", "internal"
```

### 9.3 Database Schema

```sql
CREATE TABLE IF NOT EXISTS todos (
    todo_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT DEFAULT '',
    priority TEXT DEFAULT 'medium',
    status TEXT DEFAULT 'open',
    due_date TEXT,
    due_date_all_day INTEGER DEFAULT 1,
    tags TEXT DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    external_id TEXT,
    external_source TEXT
);

CREATE TABLE IF NOT EXISTS calendar_events (
    event_id TEXT PRIMARY KEY,
    summary TEXT NOT NULL,
    description TEXT DEFAULT '',
    location TEXT DEFAULT '',
    start_time TEXT NOT NULL,
    end_time TEXT NOT NULL,
    all_day INTEGER DEFAULT 0,
    recurrence TEXT,
    calendar_id TEXT DEFAULT 'default',
    tags TEXT DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    external_id TEXT,
    external_source TEXT
);

CREATE INDEX IF NOT EXISTS idx_todos_due ON todos(due_date);
CREATE INDEX IF NOT EXISTS idx_todos_status ON todos(status);
CREATE INDEX IF NOT EXISTS idx_events_start ON calendar_events(start_time);
CREATE INDEX IF NOT EXISTS idx_events_calendar ON calendar_events(calendar_id);
```

---

## 10. Skill Implementations

### 10.1 CalendarOpsSkill

| Property | Value |
|----------|-------|
| **Name** | `calendar_ops` |
| **Actions** | `list`, `search`, `create`, `update`, `delete` |
| **Context Provider** | Returns upcoming events as Evidence |
| **Store** | `CalendarStore` (SQLite) |

**Example tool calls:**
- `calendar_ops(action="list", date_range="tomorrow")` → list tomorrow's events
- `calendar_ops(action="create", summary="Haircut", start_time="2024-01-16T14:00", end_time="2024-01-16T15:00")` → create event
- `calendar_ops(action="search", query="dentist")` → search past/future events

### 10.2 TodoOpsSkill

| Property | Value |
|----------|-------|
| **Name** | `todo_ops` |
| **Actions** | `list`, `search`, `create`, `update`, `delete`, `complete` |
| **Context Provider** | Returns open todos as Evidence |
| **Store** | `TodoStore` (SQLite) |

**Example tool calls:**
- `todo_ops(action="list", status="open", due_before="2024-01-20")` → list upcoming todos
- `todo_ops(action="create", title="Get haircut", priority="medium", due_date="2024-01-20")` → create todo
- `todo_ops(action="complete", todo_id="abc123")` → mark complete

### 10.3 Existing Skills (Unchanged)

| Skill | Pattern |
|-------|---------|
| `web_search` | Already registered, continues as-is |
| `email_ops` | Already registered, continues as-is |
| `control_lights` | Already defined, continues as-is |

These existing skills adopt the `SkillPlugin` interface over time but continue to work via the current duck-typed pattern during migration.

---

## 11. Concrete User Flows

### 11.1 Simple Action: "I have a haircut tomorrow at 2pm"

```mermaid
sequenceDiagram
    participant U as User
    participant AC as ActionClassifier
    participant SG as Skill Schema Gen
    participant LLM as Synthesis LLM
    participant CS as CalendarSkill
    participant DB as SQLite

    U->>AC: "I have a haircut tomorrow at 2pm"
    AC->>AC: Classify → ACTION, skills=[calendar_ops]
    AC->>SG: Collect schema for calendar_ops
    SG->>LLM: Evidence=[] + tools=[calendar_ops schema]
    LLM->>CS: calendar_ops(action="create", summary="Haircut", start="2026-09-12T14:00")
    CS->>DB: INSERT INTO calendar_events
    CS->>LLM: {"success": true, "event_id": "cal_001"}
    LLM->>U: "Done! I've added 'Haircut' to your calendar for tomorrow at 2:00 PM."
```

### 11.2 Context-Aware Question: "What do I have tomorrow?"

```mermaid
sequenceDiagram
    participant U as User
    participant AC as ActionClassifier
    participant CP as Context Providers
    participant RS as RAG Search
    participant LLM as Synthesis LLM

    U->>AC: "What do I have tomorrow?"
    AC->>AC: Classify → QUESTION, context=[calendar_ops, todo_ops]
    AC->>CP: calendar_ops.get_context("tomorrow")
    CP-->>AC: [Evidence: Haircut at 2pm, Team standup at 10am]
    AC->>CP: todo_ops.get_context("tomorrow")
    CP-->>AC: [Evidence: Buy groceries, Call dentist]
    AC->>RS: Search documents for "tomorrow"
    RS-->>AC: [Evidence: relevant notes]
    AC->>LLM: All evidence + query
    LLM->>U: "Tomorrow you have: Team standup at 10am, Haircut at 2pm. You also need to buy groceries and call the dentist."
```

### 11.3 Multi-Skill Orchestration: "Help me plan my Aruba trip"

```mermaid
sequenceDiagram
    participant U as User
    participant AC as ActionClassifier
    participant LLM as Synthesis LLM
    participant CS as CalendarSkill
    participant TS as TodoSkill
    participant WS as WebSearch
    participant RAG as RAG Search
    participant DB as SQLite

    U->>AC: "Help me plan my Aruba trip for October"
    AC->>AC: Classify → BOTH, skills=[calendar_ops, todo_ops, web_search], context=[calendar_ops, todo_ops]
    AC->>LLM: Evidence + tools=[calendar_ops, todo_ops, web_search]

    Note over LLM,DB: LLM orchestrates multi-step planning

    LLM->>RAG: Search personal knowledge for "Aruba"
    RAG-->>LLM: [Evidence: Previous Aruba visit notes, packing list]

    LLM->>CS: calendar_ops(action="list", date_range="october")
    CS-->>LLM: [No existing October events]

    LLM->>TS: todo_ops(action="search", query="passport")
    TS-->>LLM: [Passport expires 2027 — OK]

    LLM->>WS: web_search(query="Aruba travel requirements October 2026")
    WS-->>LLM: [Visa info, weather, flight prices]

    LLM->>CS: calendar_ops(action="create", summary="Aruba Trip Start", start="2026-10-15")
    CS->>DB: INSERT event

    LLM->>TS: todo_ops(action="create", title="Book flights to Aruba", priority="high", due_date="2026-09-20")
    TS->>DB: INSERT todo

    LLM->>TS: todo_ops(action="create", title="Book hotel in Aruba", priority="high", due_date="2026-09-25")
    TS->>DB: INSERT todo

    LLM->>TS: todo_ops(action="create", title="Check travel insurance", priority="medium", due_date="2026-10-01")
    TS->>DB: INSERT todo

    LLM->>U: Comprehensive trip plan with calendar event, todos, and contextual advice
```

### 11.4 Advanced Flow: "I'm planning a 14-day cruise in 4 months"

This is an **advanced, future capability** that demonstrates the direction the architecture supports. The "Vacation Planner" is a **composite skill** that orchestrates multiple base skills.

```mermaid
sequenceDiagram
    participant U as User
    participant AC as ActionClassifier
    participant LLM as Synthesis LLM
    participant VP as VacationPlanner
    participant CS as CalendarSkill
    participant TS as TodoSkill
    participant WS as WebSearch
    participant RAG as RAG Search
    participant DB as SQLite

    U->>AC: "I'm planning a 14-day cruise in 4 months"
    AC->>AC: Classify → ACTION, skills=[vacation_planner]
    AC->>LLM: tools=[vacation_planner schema]

    LLM->>VP: vacation_planner(action="initiate", trip_type="cruise", duration=14, timeframe="4 months")
    VP->>RAG: Search for previous cruise experience
    RAG-->>VP: [Evidence: Previous cruise notes, preferences]
    VP->>WS: Research cruise options
    WS-->>VP: [Cruise destinations, prices, reviews]
    VP->>CS: calendar_ops(action="create", summary="Cruise Trip", start="2027-01-15", end="2027-01-29")
    CS->>DB: INSERT event

    Note over VP,DB: Vacation Planner creates dependency chain

    VP->>TS: todo_ops(action="create", title="Research cruise lines", priority="high", due_date="2026-09-25")
    VP->>TS: todo_ops(action="create", title="Book cruise cabin", priority="high", due_date="2026-10-15")
    VP->>TS: todo_ops(action="create", title="Check passport expiry", priority="high", due_date="2026-10-01")
    VP->>TS: todo_ops(action="create", title="Get travel vaccines", priority="medium", due_date="2026-11-01")
    VP->>TS: todo_ops(action="create", title="Book airport transfers", priority="medium", due_date="2026-12-15")
    VP->>TS: todo_ops(action="create", title="Pack luggage", priority="high", due_date="2027-01-13")

    VP->>U: "I've set up your 14-day cruise for January 15-29. I've created 6 todos with deadlines leading up to the trip. Key dates: Book cruise by Oct 15, check passport by Oct 1, get vaccines by Nov 1."

    Note over U,DB: Later conversation...

    U->>AC: "On the cruise I want to visit Aruba"
    AC->>AC: Classify → BOTH, skills=[vacation_planner, calendar_ops], context=[calendar_ops]
    AC->>LLM: Evidence + tools=[vacation_planner, calendar_ops]

    LLM->>VP: vacation_planner(action="add_destination", destination="Aruba")
    VP->>RAG: Search personal knowledge for "Aruba"
    RAG-->>VP: [Evidence: Previous Aruba visit — liked Arikok National Park, didn't like Eagle Beach crowds]
    VP->>WS: Search "Aruba cruise port excursions"
    WS-->>VP: [Shore excursion options, port info]

    VP->>TS: todo_ops(action="create", title="Book Aruba shore excursion", priority="medium", due_date="2026-12-01")
    VP->>TS: todo_ops(action="create", title="Research Arikok National Park hiking", priority="low", due_date="2026-12-15")

    VP->>U: "I've added Aruba as a stop. Based on your previous visit, you enjoyed Arikok National Park — I found some hiking excursions from the cruise port. You might want to skip Eagle Beach since you found it too crowded. I've added todos for booking excursions."
```

**Key architectural points demonstrated:**
- The Vacation Planner skill **composes** base skills (calendar, todo, web search, RAG)
- It maintains **state** (trip details, destination list, dependency chain)
- It **cross-references** personal knowledge (previous Aruba visit)
- It creates **progressive todos** (book early, prepare closer to date)
- It converts todos to calendar events as deadlines approach (future: "Book cruise" todo becomes a calendar reminder when 2 weeks out)

---

## 12. Future Architecture: Composite & Orchestrator Skills

### 12.1 Skill Types

The architecture supports three levels of skill complexity:

| Type | Description | Examples |
|------|-------------|----------|
| **Atomic Skill** | Single-purpose, one tool schema | `calendar_ops`, `todo_ops`, `email_ops`, `web_search` |
| **Composite Skill** | Orchestrates multiple atomic skills, may have its own state | `vacation_planner`, `medication_planner`, `trip_planner` |
| **Orchestrator Skill** | Manages long-running workflows with dependencies | `project_planner`, `life_admin_workflow` |

### 12.2 Composite Skill Pattern

A composite skill like `VacationPlanner` would:

1. **Register its own tool schema** with the SkillRegistry
2. **Internally reference** atomic skills (calendar, todo, web search, RAG)
3. **Maintain state** (trip details, destinations, progress) in its own SQLite tables
4. **Create dependency chains** (book flights → then book hotel → then pack)
5. **Progressively promote** todos to calendar events as dates approach

```python
class VacationPlannerSkill(SkillPlugin):
    name = "vacation_planner"
    
    def __init__(self, calendar_skill, todo_skill, web_search, rag_search):
        self.calendar = calendar_skill
        self.todos = todo_skill
        self.web = web_search
        self.rag = rag_search

    def execute(self, action, **kwargs):
        if action == "initiate":
            return self._initiate_trip(**kwargs)
        elif action == "add_destination":
            return self._add_destination(**kwargs)
        # ...
```

### 12.3 Workflow Engine (Future)

For complex multi-step workflows with dependencies:

```python
@dataclass
class WorkflowStep:
    step_id: str
    skill_name: str
    action: str
    parameters: dict
    depends_on: tuple[str, ...]   # step_ids that must complete first
    trigger: str | None           # "deadline:2weeks_before" | "manual"
    status: StepStatus = StepStatus.PENDING

@dataclass
class Workflow:
    workflow_id: str
    name: str
    steps: list[WorkflowStep]
    trigger_event: str | None     # calendar event that activates this workflow
    created_at: str
```

This enables patterns like:
- "When a trip is 2 weeks away, promote 'book hotel' todo to a calendar event"
- "When medication supply runs low, create a refill todo and reminder"
- "When passport expires in 12 months, initiate renewal workflow"

---

## 13. REST API Design

### 13.1 Todo Endpoints

```
GET    /api/todos              — List todos (filters: status, priority, due_before, due_after, tags)
POST   /api/todos              — Create todo
GET    /api/todos/:id          — Get todo by ID
PUT    /api/todos/:id          — Update todo
DELETE /api/todos/:id          — Delete todo
POST   /api/todos/:id/complete — Mark todo as complete
```

### 13.2 Calendar Endpoints

```
GET    /api/calendar           — List events (filters: start, end, calendar_id)
POST   /api/calendar           — Create event
GET    /api/calendar/:id       — Get event by ID
PUT    /api/calendar/:id       — Update event
DELETE /api/calendar/:id       — Delete event
GET    /api/calendar/today     — Today's events
GET    /api/calendar/week      — This week's events
GET    /api/calendar/month     — This month's events
```

### 13.3 Dashboard Endpoint

```
GET    /api/dashboard          — Combined view:
                                  - Today's events
                                  - Upcoming events (next 7 days)
                                  - Open todos (sorted by due date)
                                  - Overdue items
```

---

## 14. Web UI Design

### 14.1 Tri-Fold View (from `calendar-todo-system.md`)

The web UI presents three time horizons:

| View | Content | Data Sources |
|------|---------|-------------|
| **Today** | Events happening today + todos due today | calendar_ops + todo_ops |
| **Short Term** | Next 30 days of events + open todos | calendar_ops + todo_ops |
| **Planning Runway** | Future goals with dependency chains | vacation_planner + workflow engine |

### 14.2 Implementation

Minimal HTML/JS SPA served alongside the existing Gradio web chat:
- `web/calendar-todo.html` — standalone page with tabs/views
- REST API calls to `/api/todos` and `/api/calendar`
- WebSocket or polling for real-time updates

---

## 15. External Provider Sync (Future)

### 15.1 Architecture

External providers (Google Calendar, Todoist, MS To-Do) are **sync adapters**, not authoritative:

```mermaid
graph LR
    A[Internal SQLite] <-->|Sync| B[Google Calendar Adapter]
    A <-->|Sync| C[Todoist Adapter]
    A <-->|Sync| D[MS To-Do Adapter]
    A <-->|Sync| E[Apple Reminders Adapter]
```

### 15.2 Sync Strategy

- **Pull on startup** + periodic sync (configurable interval)
- **Push on change** (webhook or polling)
- **Conflict resolution**: Internal store wins (user explicitly chose CoraCortex)
- **External ID tracking**: Each internal item maps to external provider IDs

### 15.3 Provider Plugin Pattern

Each external provider implements a `SyncAdapter`:

```python
class SyncAdapter(ABC):
    @abstractmethod
    def pull_events(self, since: datetime) -> list[CalendarEvent]: ...
    
    @abstractmethod
    def push_event(self, event: CalendarEvent) -> str: ...  # returns external_id
    
    @abstractmethod
    def pull_todos(self, since: datetime) -> list[TodoItem]: ...
    
    @abstractmethod
    def push_todo(self, todo: TodoItem) -> str: ...
```

---

## 16. Implementation Phases

### Phase 1: Foundation (Current)
- [ ] `SkillPlugin` ABC + `SkillRegistry`
- [ ] `TodoItem` + `CalendarEvent` contracts in `contracts.py`
- [ ] `TodoStore` + `CalendarStore` (SQLite CRUD)
- [ ] Database schema additions

### Phase 2: Pipeline Integration
- [ ] `ActionClassifier` (replaces/enhances `QueryAnalyzer`)
- [ ] `RoutedModel.generate_with_tools()` method
- [ ] `ResponseGenerator` tool-aware synthesis path
- [ ] Wire `SkillRegistry` into `AppRegistry`

### Phase 3: Calendar & Todo Skills
- [ ] `CalendarOpsSkill` with context provider
- [ ] `TodoOpsSkill` with context provider
- [ ] Wire into `main.py` pipeline

### Phase 4: API & UI
- [ ] REST API endpoints for todos and calendar
- [ ] Web SPA with tri-fold view
- [ ] Dashboard endpoint

### Phase 5: Advanced Skills (Future)
- [ ] `VacationPlannerSkill` (composite)
- [ ] `MedicationPlannerSkill` (composite)
- [ ] Workflow engine for dependency chains
- [ ] Todo-to-calendar promotion logic

### Phase 6: External Sync (Future)
- [ ] `SyncAdapter` ABC
- [ ] Google Calendar adapter
- [ ] Todoist adapter
- [ ] MS To-Do adapter
- [ ] OAuth flow management

---

## 17. Relationship to Existing Architecture

| Existing Component | How It Relates |
|-------------------|----------------|
| `QueryAnalyzer` | Enhanced → `ActionClassifier` (adds skill routing) |
| `ResponseGenerator` | Enhanced → adds tool-aware synthesis path |
| `RoutedModel` | Enhanced → adds `generate_with_tools()` |
| `AppRegistry.skills` | Replaced → `SkillRegistry` instance |
| `ChatAgent.run()` | Already supports tools — no changes needed |
| `ToolCall` / `ToolResult` | Already defined in contracts — reused |
| `Evidence` | Extended → skills can produce Evidence via context providers |
| `TaskStore` / `TaskScheduler` | Unaffected → continues for background system tasks |
| `DocumentDB` | Extended → new tables for todos and calendar events |

---

## 18. Design Decisions Record

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Action routing | Two-phase (classify → route) | Efficient token usage, flexible |
| Write confirmation | None for MVP | Matches existing skill pattern, fast iteration |
| Storage | SQLite | Consistent with existing patterns, supports rich queries |
| Web UI | REST API + SPA | Clean separation, independent of Gradio |
| Skill interface | ABC with tool schemas | LLM-native, OpenAI-compatible |
| External sync | Adapters, not authoritative | User controls data in CoraCortex |
| Composite skills | Internal composition, not inheritance | Skills compose via dependency injection |

---

## 19. Open Questions

1. **Skill prompt injection**: Should skills inject context fragments into the system prompt? E.g., "Current date: 2026-09-11. You have access to the user's calendar with 3 upcoming events."
2. **Multi-turn skill flows**: Should skills explicitly support multi-turn conversations, or rely on conversation history?
3. **Skill priority**: When multiple skills could handle a query, should there be explicit precedence rules beyond LLM judgment?
4. **Workflow persistence**: Should long-running workflows (vacation planning) persist across conversation sessions?
5. **Todo → Calendar promotion**: What's the right lead time? Should it be configurable per-todo?
