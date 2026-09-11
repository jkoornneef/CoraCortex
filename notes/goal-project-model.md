# Goal & Project Model — Design Document

**Status:** Design locked — ready for implementation  
**Created:** 2026-09-11  
**Related:** `calendar-todo-system.md`, `skill-plugin-architecture.md`

---

## 1. Why Goals Exist

Calendar events are fixed points in time. Todos are discrete actions. But life runs on **projects** — multi-step processes with dependent tasks, soft deadlines, and a clear definition of "done."

Without a goal layer, the system is just a glorified planner. With it, the system becomes a **life operating system** — it understands that "Trip to Japan in October" means you need to research visas *now*, book flights *next month*, and pack *the week before*.

The goal model sits **above** calendar and todos. It groups related work, tracks progress, and feeds the tri-fold dashboard view that makes the system genuinely useful.

---

## 2. Data Model

### 2.1 Goal

A goal represents a desired outcome with a target timeframe.

```python
class GoalStatus(str, Enum):
    ACTIVE = "active"
    COMPLETED = "completed"
    CANCELLED = "cancelled"

@dataclass
class Goal:
    goal_id: str
    title: str                              # "Trip to Japan"
    description: str = ""
    target_date: str = ""                   # When does this goal resolve? ISO date
    status: GoalStatus = GoalStatus.ACTIVE
    tags: tuple[str, ...] = ()              # ["travel", "health"]
    created_at: str = ""
    updated_at: str = ""

    @property
    def progress(self) -> float:
        """0.0 to 1.0 based on completed steps."""
        # Computed from GoalSteps — not stored directly
        ...

    @property
    def days_until_target(self) -> int | None:
        """Days until target_date, or None if no target."""
        ...
```

### 2.2 GoalStep

A step is one action within a goal. Steps can be sequential or parallel.

```python
class StepStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    SKIPPED = "skipped"

@dataclass
class GoalStep:
    step_id: str
    goal_id: str                            # FK → Goal
    title: str                              # "Research visa requirements"
    description: str = ""
    due_date: str = ""                      # Soft deadline within the goal
    status: StepStatus = StepStatus.PENDING
    sort_order: int = 0                     # Display ordering
    linked_todo_id: str | None = None       # Bridge to TodoItem
    linked_event_id: str | None = None      # Bridge to CalendarEvent
    created_at: str = ""
    updated_at: str = ""
```

### 2.3 Relationships

```
Goal (1) ──── (N) GoalStep
                 │
                 ├── linked_todo_id ──→ TodoItem.todo_id (optional)
                 └── linked_event_id ──→ CalendarEvent.event_id (optional)
```

Key design decisions:
- **Steps link to todos/events but aren't required to.** A step like "Research visa requirements" is a standalone action. A step like "Book flight for Oct 15" can link to a calendar event.
- **Progress is computed, not stored.** `Goal.progress` counts completed steps / total steps. This avoids sync issues.
- **Steps have sort_order, not dependencies.** The full dependency engine (Step B can't start until Step A finishes) is Phase 2. For now, steps are ordered but not gated.

---

## 3. The Tri-Fold Dashboard

The dashboard is a single view that answers: "What should I focus on right now?"

### 3.1 Section A: TODAY

> Events/Tasks that must happen in the next 24 hours.

| Source | What shows |
|--------|-----------|
| Calendar | Events starting today |
| Todos | Tasks due today or overdue |
| Goals | Steps due today (pulled from GoalStep.due_date) |

This section is urgent-first. Overdue items appear at the top with a visual warning.

### 3.2 Section B: SHORT TERM (Next 30 Days)

> Workflow steps due soon, or low-hanging fruit.

| Source | What shows |
|--------|-----------|
| Calendar | Events in the next 30 days |
| Todos | Tasks due in the next 30 days |
| Goals | Steps due in the next 30 days, grouped by parent goal |

This section answers: "What's coming up that I should prepare for?"

### 3.3 Section C: PLANNING RUNWAY

> The sequence of steps needed for large future goals. This is the proactive, strategic view.

| Source | What shows |
|--------|-----------|
| Goals | All active goals, each showing its step checklist with progress |

This section answers: "What big things am I working toward, and where am I?"

Example:

```
✈️ Trip to Japan (Oct 2025)                    ████████░░ 60%
  ✅ Research visa requirements
  ✅ Check passport expiry
  ○  Book flights                    due: 2025-09-15
  ○  Book hotel                      due: 2025-09-20
  ○  Get travel insurance            due: 2025-10-01
  ○  Pack luggage                    due: 2025-10-12

🏥 Passport Renewal                               ██░░░░░░░░ 20%
  ✅ Check current expiry date
  ○  Research application center
  ○  Gather supporting documents
  ○  Book appointment               due: 2025-11-01
```

---

## 4. How Goals Connect to the Existing System

### 4.1 Goals + Calendar

- A goal's **target_date** can appear as a milestone event on the calendar.
- Individual steps can link to calendar events via `linked_event_id`.
- The dashboard pulls today's/this week's goal steps into the calendar view.

### 4.2 Goals + Todos

- A goal step can optionally bridge to a todo via `linked_todo_id`.
- When a linked todo is completed, the step status auto-updates.
- Standalone steps (no linked todo) are managed within the goal itself.

### 4.3 Goals + Chat

- "I'm planning a trip to Japan" → LLM creates a Goal with suggested steps.
- "What do I need to do for Japan?" → LLM queries the goal and its steps.
- "Mark the visa research as done" → LLM updates the step status.

### 4.4 Goals + Email (Future)

- A trip confirmation email arrives → system creates a Goal from a template.
- "Flight booked" email → system checks off "Book flights" step.

---

## 5. Storage

SQLite tables in the same database as todos and calendar:

```sql
CREATE TABLE goals (
    goal_id       TEXT PRIMARY KEY,
    title         TEXT NOT NULL,
    description   TEXT DEFAULT '',
    target_date   TEXT,
    status        TEXT DEFAULT 'active',
    tags          TEXT DEFAULT '[]',
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);

CREATE TABLE goal_steps (
    step_id        TEXT PRIMARY KEY,
    goal_id        TEXT NOT NULL,
    title          TEXT NOT NULL,
    description    TEXT DEFAULT '',
    due_date       TEXT,
    status         TEXT DEFAULT 'pending',
    sort_order     INTEGER DEFAULT 0,
    linked_todo_id TEXT,
    linked_event_id TEXT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    FOREIGN KEY (goal_id) REFERENCES goals(goal_id)
);

CREATE INDEX idx_goal_steps_goal ON goal_steps(goal_id);
CREATE INDEX idx_goal_steps_due ON goal_steps(due_date);
CREATE INDEX idx_goals_status ON goals(status);
CREATE INDEX idx_goals_target ON goals(target_date);
```

---

## 6. Skill Integration

### 6.1 GoalOpsSkill

A new skill plugin for goal management:

| Action | Description |
|--------|------------|
| `list` | List active goals with progress |
| `get` | Get a goal with all its steps |
| `create` | Create a new goal |
| `update` | Update goal title/description/target_date/status |
| `delete` | Delete a goal and its steps |
| `add_step` | Add a step to a goal |
| `update_step` | Update step status/title/due_date |
| `complete_step` | Mark a step as completed |

Context provider: Active goals with upcoming steps → Evidence for the synthesis LLM.

### 6.2 Integration with ActionClassifier

When the user says "Help me plan a trip to Japan", the classifier routes to `goal_ops` and `calendar_ops` together. The LLM creates the goal, suggests steps, and optionally creates calendar events for key milestones.

---

## 7. Implementation Phases

### Phase 1: Data Model + Store (Current)

- [ ] `Goal` + `GoalStep` contracts in `src/core/contracts.py`
- [ ] `GoalStore` — SQLite CRUD + progress computation
- [ ] Database migration for `goals` and `goal_steps` tables
- [ ] Unit tests

### Phase 2: Dashboard Tab

- [ ] Tri-fold Dashboard tab in Gradio UI
- [ ] TODAY section (calendar events + todos + goal steps due today)
- [ ] SHORT TERM section (30-day view with goal steps grouped by goal)
- [ ] PLANNING RUNWAY section (active goals with step checklists + progress bars)
- [ ] Refresh button to reload all sections

### Phase 3: GoalOpsSkill

- [ ] `GoalOpsSkill` — full CRUD + step management
- [ ] Context provider for upcoming goal steps
- [ ] Wire into `AppRegistry` and `main.py`
- [ ] Integration with `ActionClassifier`

### Phase 4: Goal CRUD Tab

- [ ] Goals management tab in Gradio (create/edit/delete goals and steps)
- [ ] Link steps to existing todos or calendar events

### Phase 5: Templates + Triggers (Future)

- [ ] Goal templates (Trip, Health, Home, etc.)
- [ ] Email-triggered goal creation
- [ ] Automatic step scheduling based on target_date
- [ ] Dependency gating (Step B waits for Step A)

---

## 8. API Endpoints (Future)

```
GET    /api/goals              — List goals with progress
POST   /api/goals              — Create goal
GET    /api/goals/:id          — Get goal with steps
PUT    /api/goals/:id          — Update goal
DELETE /api/goals/:id          — Delete goal

POST   /api/goals/:id/steps    — Add step to goal
PUT    /api/goals/:id/steps/:step_id — Update step
DELETE /api/goals/:id/steps/:step_id — Delete step

GET    /api/dashboard          — Tri-fold view data
```

---

## 9. UI Wireframe

```
┌─────────────────────────────────────────────────────────┐
│  Dashboard  │  Calendar  │  Tasks  │  Goals  │  Chat    │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ── TODAY ────────────────────────────────────────────  │
│  🔴 Overdue: Renew driver's license (3 days late)     │
│  📅 10:00  Team standup                               │
│  📋 Buy groceries                     due today        │
│  📋 Call dentist                      due today        │
│  🎯 [Japan] Research visa requirements  due today     │
│                                                         │
│  ── NEXT 30 DAYS ────────────────────────────────────  │
│  📅 Sep 20  Dentist appointment                       │
│  📅 Oct 1   Japan trip                                │
│  📋 Book flights                      due Sep 15      │
│  📋 Book hotel                        due Sep 20      │
│  🎯 [Japan] Get travel insurance       due Oct 1      │
│  🎯 [Passport] Book appointment        due Nov 1      │
│                                                         │
│  ── PLANNING RUNWAY ────────────────────────────────  │
│  ✈️  Trip to Japan (Oct 2025)            ████░░ 60%   │
│     ✅ Research visa requirements                      │
│     ✅ Check passport expiry                           │
│     ○  Book flights                     due Sep 15    │
│     ○  Book hotel                       due Sep 20    │
│     ○  Pack luggage                     due Oct 12    │
│                                                         │
│  🏃 Passport Renewal                       ██░░░ 20%   │
│     ✅ Check current expiry                            │
│     ○  Research application center                    │
│     ○  Gather documents                                │
│     ○  Book appointment                 due Nov 1     │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

## 10. Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Steps link to todos/events | Optional | Not all steps need a calendar slot or standalone todo |
| Progress is computed | Not stored | Avoids sync drift when steps are completed |
| Steps have sort_order, not dependencies | Phase 1 simplicity | Full dependency gating is Phase 5 |
| Goals live in same SQLite DB | Consistency | Same pattern as todos and calendar |
| Dashboard is a separate tab | Coexists with CRUD tabs | Management (Calendar/Tasks/Goals) vs. intelligence (Dashboard) |
| Goal templates are Phase 5 | Avoid premature abstraction | Learn from real usage before templating |
