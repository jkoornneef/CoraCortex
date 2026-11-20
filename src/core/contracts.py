"""
Stable contracts for CoraCortex subsystems.

Every module should import its data shapes from here rather than defining
ad-hoc dicts or private dataclasses.  This keeps the public API surface
consistent and makes refactoring safe — changing a field name here will
surface at every call-site via type checkers and tests.

Contracts are deliberately *plain dataclasses* (not Pydantic or attrs) so the
project stays dependency-free beyond what it already needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Documents & chunks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DocumentMeta:
    """Metadata describing a source document before chunking."""
    file_path: str
    file_name: str
    source_type: str          # "onenote", "markdown", "pdf", "html", …
    plugin_id: str | None = None
    file_size_bytes: int = 0
    file_hash: str = ""
    language: str = "en"
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            object.__setattr__(self, "created_at", datetime.now(timezone.utc).isoformat())


@dataclass(frozen=True)
class DocumentChunk:
    """A single embeddable chunk derived from a source document."""
    chunk_id: str             # stable, unique id (e.g. ``<hash>:<index>``)
    document_path: str
    content: str
    index: int = 0            # position within the document
    source_type: str = ""
    plugin_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Evidence (search results fed to the LLM)
# ---------------------------------------------------------------------------

class EvidenceType(str, Enum):
    RAG = "rag"
    WIKI = "wiki"
    WEB = "web"
    SKILL = "skill"


@dataclass(frozen=True)
class Evidence:
    """A single piece of evidence returned by a search or skill.

    The ``evidence_id`` must be a stable, human-readable marker that the LLM
    can cite (e.g. ``[7:2]`` or ``[wiki:travel:aruba]``).
    """
    evidence_id: str
    content: str
    source_path: str = ""
    source_title: str = ""
    evidence_type: EvidenceType = EvidenceType.RAG
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Tool / skill calling
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolCall:
    """A structured request from the LLM to invoke a skill/tool."""
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = ""


@dataclass(frozen=True)
class ToolResult:
    """The outcome of executing a :class:`ToolCall`."""
    call_id: str = ""
    name: str = ""
    output: str = ""
    success: bool = True
    error: str = ""


# ---------------------------------------------------------------------------
# Wiki
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WikiFact:
    """A sourced conclusion stored in the wiki."""
    slug: str
    title: str
    page_type: str
    content: str
    sources: tuple[str, ...] = ()
    confidence: float = 0.0
    tags: tuple[str, ...] = ()
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        if not self.created_at:
            object.__setattr__(self, "created_at", now)
        if not self.updated_at:
            object.__setattr__(self, "updated_at", now)


# ---------------------------------------------------------------------------
# Task results
# ---------------------------------------------------------------------------

class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class TaskResult:
    """Outcome of a single task execution."""
    task_id: str
    status: TaskStatus
    output: Any = None
    error: str = ""
    error_type: str = ""
    duration_seconds: float = 0.0
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            object.__setattr__(self, "timestamp", datetime.now(timezone.utc).isoformat())


# ---------------------------------------------------------------------------
# Conversation
# ---------------------------------------------------------------------------

class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


@dataclass(frozen=True)
class ChatMessage:
    """A single message in a conversation."""
    role: MessageRole
    content: str
    channel: str = ""
    message_id: int | None = None
    external_id: str | None = None
    created_at: str = ""


# ---------------------------------------------------------------------------
# Channel adapter (interface for Phase 9+ adapters)
# ---------------------------------------------------------------------------

class ChannelRequest:
    """Inbound request from any channel (web, email, slack, …).

    Channels normalise their transport-specific payloads into this shape
    before handing off to :class:`ConversationService`.
    """

    def __init__(
        self,
        *,
        profile_id: str,
        channel: str,
        channel_conversation_id: str,
        content: str,
        external_message_id: str | None = None,
    ) -> None:
        self.profile_id = profile_id
        self.channel = channel
        self.channel_conversation_id = channel_conversation_id
        self.content = content
        self.external_message_id = external_message_id


# ---------------------------------------------------------------------------
# Action classification
# ---------------------------------------------------------------------------

class IntentType(str, Enum):
    """High-level intent classification for user queries."""
    GREETING = "greeting"    # Casual greeting or social check-in
    QUESTION = "question"    # User wants information
    ACTION = "action"        # User wants to perform a task
    BOTH = "both"            # Question with an implicit or explicit action
    STATEMENT = "statement"  # User shares a personal fact/preference (no search)


@dataclass(frozen=True)
class ActionPlan:
    """Result of the action classification stage.

    Determines which skills to invoke, which context providers to query,
    and whether to perform a RAG/web search.
    """
    intent: IntentType
    search_type: str                     # "document_search" | "web_search" | "hybrid" | "none"
    relevant_skills: tuple[str, ...] = ()    # skill names to pass as tools
    context_sources: tuple[str, ...] = ()    # context providers to query
    suggest_web_search: bool = False      # True when web could enhance the answer
    reasoning: str = ""
    keywords_to_search: tuple[str, ...] = ()
    activate_orchestrator: str | None = None  # orchestrator name to activate
    suggest_expert: str | None = None        # registered Expert name; UI-only suggestion
    action_params: dict[str, Any] | None = None  # Tier 1: extracted params from classifier
    utility: dict[str, Any] | None = None  # {"tool", "args"} for a code-answered clock/unit/currency lookup

    def __post_init__(self) -> None:
        if not isinstance(self.intent, IntentType):
            object.__setattr__(self, "intent", IntentType(self.intent))
        if self.search_type not in {"document_search", "web_search", "hybrid", "none"}:
            raise ValueError(f"Unsupported search type: {self.search_type}")


# ---------------------------------------------------------------------------
# Skill plugin contracts
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SkillSchema:
    """OpenAI-compatible function-calling schema for a skill.

    The ``parameters`` dict must follow the JSON Schema format expected by
    the OpenAI ``tools`` parameter.
    """
    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_openai_tool(self) -> dict[str, Any]:
        """Return the OpenAI ``tools`` entry for this skill."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class SkillCapability:
    """Metadata describing what a skill can do.

    Used by the :class:`ActionClassifier` to decide which skills are
    relevant without loading full tool schemas.
    """
    skill_name: str
    provides_context: bool = False   # Can answer "what is X?" queries
    has_side_effects: bool = False   # Creates/modifies/deletes data
    context_description: str = ""    # e.g. "Upcoming calendar events"


@dataclass(frozen=True)
class ActionCatalogEntry:
    """One action a skill dispatches, declared with its *intent*.

    The tool schema's ``action`` enum says which names exist; this says what
    each name *means* — in prose, plus the phrasings a user actually types.
    The sticky-mode extraction prompt is built from these entries, so a
    follow-up like *"find a hotel near Scranton"* maps to ``suggest_stay``
    because the catalog says so, not because a keyword list happened to grow
    the right word.

    ``followup_eligible`` replaces hand-maintained follow-up allowlists: an
    action a follow-up may legitimately request is declared here, and the
    clamp keeps extracted actions inside that set.  Ineligible actions are
    also filtered *out* of the follow-up extraction prompt, so the model is
    never offered a name the clamp would discard.
    """
    name: str
    description: str
    #: Example user phrasings that should map to this action.  Shown to the
    #: extraction model; keep them short and varied, not exhaustive.
    examples: tuple[str, ...] = ()
    followup_eligible: bool = False


# ---------------------------------------------------------------------------
# Calendar & todo data models
# ---------------------------------------------------------------------------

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
    """A user-facing actionable task.

    Unlike :class:`TaskResult` (which tracks background system task
    execution), this represents a personal to-do item that may be
    created via natural language, surfaced in the dashboard, and
    synced with external providers like Todoist or Microsoft To-Do.
    """
    todo_id: str
    title: str
    description: str = ""
    priority: TodoPriority = TodoPriority.MEDIUM
    status: TodoStatus = TodoStatus.OPEN
    due_date: str | None = None          # ISO datetime or date string
    due_date_all_day: bool = True
    tags: tuple[str, ...] = ()
    created_at: str = ""
    updated_at: str = ""
    completed_at: str | None = None
    external_id: str | None = None       # Sync with external providers
    external_source: str | None = None   # "todoist", "ms_todo", "internal"
    scope: str = "user"                   # "user" = for the person (syncs);
                                          # "system" = the app's own item (never syncs)
    target_list: str | None = None       # Provider task list name (e.g. "Shopping")

    def __post_init__(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        if not self.created_at:
            object.__setattr__(self, "created_at", now)
        if not self.updated_at:
            object.__setattr__(self, "updated_at", now)

    @property
    def is_overdue(self) -> bool:
        """Return True if the todo has a due date that has passed."""
        if not self.due_date or self.status in (TodoStatus.COMPLETED, TodoStatus.CANCELLED):
            return False
        try:
            due = datetime.fromisoformat(self.due_date)
            # If the parsed datetime is naive (no tzinfo), treat it as UTC
            if due.tzinfo is None:
                due = due.replace(tzinfo=timezone.utc)
            return due < datetime.now(timezone.utc)
        except (ValueError, TypeError):
            return False


class CalendarEventStatus(str, Enum):
    CONFIRMED = "confirmed"
    TENTATIVE = "tentative"
    CANCELLED = "cancelled"


@dataclass
class CalendarEvent:
    """A calendar event with start/end times.

    Supports all-day events, recurrence (RFC 5545 RRULE), and
    external provider sync via ``external_id`` / ``external_source``.
    """
    event_id: str
    summary: str
    description: str = ""
    location: str = ""
    start_time: str = ""                 # ISO datetime
    end_time: str = ""                   # ISO datetime
    all_day: bool = False
    recurrence: str | None = None        # RFC 5545 RRULE string
    status: CalendarEventStatus = CalendarEventStatus.CONFIRMED
    calendar_id: str = "default"
    tags: tuple[str, ...] = ()
    created_at: str = ""
    updated_at: str = ""
    external_id: str | None = None
    external_source: str | None = None   # "google", "outlook", "internal"
    timezone: str = "UTC"                  # IANA tz name (e.g. "America/Los_Angeles")
    scope: str = "user"                    # "user" = for the person (syncs);
                                           # "system" = app-internal trigger (never syncs)
    action: str | None = None              # JSON action payload for scope="system"
    fired_at: str | None = None            # set once a system event has run (then hidden)

    def __post_init__(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        if not self.created_at:
            object.__setattr__(self, "created_at", now)
        if not self.updated_at:
            object.__setattr__(self, "updated_at", now)

    @property
    def is_all_day(self) -> bool:
        """Return True if this is an all-day event."""
        return self.all_day

    @property
    def date_string(self) -> str:
        """Return just the date portion of start_time."""
        if self.start_time:
            try:
                return self.start_time[:10]  # YYYY-MM-DD
            except (IndexError, TypeError):
                pass
        return ""


# ---------------------------------------------------------------------------
# Goal & project data models
# ---------------------------------------------------------------------------

class GoalStatus(str, Enum):
    ACTIVE = "active"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class StepStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    SKIPPED = "skipped"


@dataclass
class GoalStep:
    """A single step within a goal.

    Steps represent discrete actions that contribute toward a goal's
    completion.  They can optionally link to existing TodoItems or
    CalendarEvents via ``linked_todo_id`` / ``linked_event_id``.
    """
    step_id: str
    goal_id: str
    title: str
    description: str = ""
    due_date: str | None = None
    status: StepStatus = StepStatus.PENDING
    sort_order: int = 0
    linked_todo_id: str | None = None
    linked_event_id: str | None = None
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        if not self.created_at:
            object.__setattr__(self, "created_at", now)
        if not self.updated_at:
            object.__setattr__(self, "updated_at", now)
        if not isinstance(self.status, StepStatus):
            object.__setattr__(self, "status", StepStatus(self.status))


@dataclass
class Goal:
    """A multi-step objective with a target date and child steps.

    Goals sit above Calendar and Todo in the information hierarchy.
    They group related work, track progress via steps, and feed
    the tri-fold dashboard view.
    """
    goal_id: str
    title: str
    description: str = ""
    target_date: str | None = None       # ISO date — when does this resolve?
    status: GoalStatus = GoalStatus.ACTIVE
    tags: tuple[str, ...] = ()
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        if not self.created_at:
            object.__setattr__(self, "created_at", now)
        if not self.updated_at:
            object.__setattr__(self, "updated_at", now)
        if not isinstance(self.status, GoalStatus):
            object.__setattr__(self, "status", GoalStatus(self.status))

    @property
    def days_until_target(self) -> int | None:
        """Days until target_date, or None if no target set."""
        if not self.target_date:
            return None
        try:
            target = datetime.fromisoformat(self.target_date)
            if target.tzinfo is None:
                target = target.replace(tzinfo=timezone.utc)
            delta = target - datetime.now(timezone.utc)
            return delta.days
        except (ValueError, TypeError):
            return None
