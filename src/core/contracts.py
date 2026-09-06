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
