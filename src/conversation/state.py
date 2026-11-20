"""Per-conversation state: durable identity + ephemeral turn data.

This module exists because of a structural blocker.  ``ConversationService``
used to call its responder through::

    Responder = Callable[[str, list[dict[str, str]]], str]

— two positional arguments and nothing else.  A responder therefore had no
way to receive, let alone return, per-conversation state.  That is why
``SkillSession`` and ``TimeState`` were built, fully tested, and never
constructed anywhere in production: there was no channel to hand them
through.

Two objects, deliberately different in lifetime:

``Conversation``
    Durable and owned by :class:`~src.conversation.service.ConversationService`,
    one per conversation.  Holds identity, the active ``SkillSession`` and
    the ``TimeState``.  Lives as long as the conversation.

``TurnContext``
    Assembled per request and discarded afterwards.  Carries only what is
    true of *this* turn — the resolved route, tool set, history window.
    A subagent receives one of these rather than a whole ``Conversation``:
    handing over the durable object would reintroduce the weight problem
    that motivated splitting them in the first place.

Neither is a module-level singleton.  Two conversations running
concurrently would otherwise share an active skill and a last-turn
timestamp, and the ``[now: ...]`` header would report the other
conversation's gap.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from src.llm.time_awareness import TimeState
from src.skills.session import SkillSession


@dataclass
class PluginMode:
    """A plugin that owns the next turn.

    Observed live 2026-10-04.  With a Baltimore->Raleigh plan on screen the
    user typed::

        can we change that to max 6.5 hours driving per day

    and the log showed::

        ActionPlan: intent=question search=document_search skills=() ctx=()

    ``skills=()`` -- ``road_trip_planner`` was never selected, so the whole
    plugin path was bypassed and the message fell through to classifier ->
    RAG -> synthesis.  :class:`~src.query.action_classifier.ActionClassifier`
    sees **one message**: *"change that to 6.5 hours"* names no destination, no
    city and no trip keyword, so there is nothing for a stateless classifier to
    match.  This is the same defect as parameter extraction, one layer up: **a
    single message never contains its referent.**

    So a plugin that has just handled a turn records itself here, and the next
    message goes straight to it.

    **What makes this safe is the veto, not the stickiness.**  A sticky mode on
    its own converts every mis-route into a sustained one.  A plugin decides
    whether a message is its own (:meth:`~src.plugins.skills.base.SkillPlugin.owns_message`
    before the work, and a ``not_mine`` result after it); when it declines, the
    mode is cleared and the message is re-dispatched through the normal
    pipeline.  Uncertainty always resolves toward reclassification, so this can
    never route worse than having no mode at all.

    **There is deliberately no expiry.**  The plugin asks *"Would you like the
    Marriott for the night?"* and records a pending choice; the user goes away
    45 minutes, books the room online, returns and says **"Yes."**  With a
    timeout that short, *"Yes"* would reach a classifier that has no idea what it
    means.  Rejection is the escape hatch, and a plugin's own pending choice is
    what answers a late reply.  A timer would break the very case it is meant to
    protect.
    """

    kind: str = "skill"           # "skill" | "orchestrator"
    name: str = ""                # the plugin's registry name
    reason: str = ""              # why it was set — logs and the UI badge
    entered_turn: int = 0         # for logs; not used for freshness

    def cleared_reason(self) -> str:
        """One-line description for the 'mode dropped' log line."""
        return f"{self.kind}:{self.name} ({self.reason})" if self.reason \
            else f"{self.kind}:{self.name}"


CORA_WORKSPACE_ID = "gradio-cora"
CALENDAR_WORKSPACE_ID = "gradio-calendar"
LEGACY_GRADIO_WORKSPACE_ID = "gradio-main"
EXPERT_WORKSPACE_PREFIX = "gradio-expert:"


def expert_workspace_id(orchestrator_name: str) -> str:
    """Build a deterministic conversation suffix for one Expert domain."""
    name = str(orchestrator_name or "").strip()
    if not name:
        raise ValueError("orchestrator_name cannot be empty")
    return f"{EXPERT_WORKSPACE_PREFIX}{name}"


def parse_workspace_identity(channel_conversation_id: str) -> tuple[str, str | None]:
    """Return (workspace_type, workspace_target) from a channel ID."""
    suffix = str(channel_conversation_id or "")
    if suffix.startswith(EXPERT_WORKSPACE_PREFIX):
        target = suffix[len(EXPERT_WORKSPACE_PREFIX):].strip()
        return ("expert", target or None)
    if suffix in {CORA_WORKSPACE_ID, LEGACY_GRADIO_WORKSPACE_ID, "main"}:
        return ("cora", None)
    if suffix == CALENDAR_WORKSPACE_ID:
        return ("calendar", None)
    return ("other", None)


@dataclass
class Conversation:
    """Durable per-conversation state.

    Attributes
    ----------
    conversation_id:
        ``"{profile_id}:{channel}:{channel_conversation_id}"`` — the same
        identity the store uses, so state and persistence cannot disagree
        about which conversation this is.
    profile_id, channel, channel_conversation_id:
        The parts of that identity, kept for logging and routing.
    skill_session:
        Which SKILL.md document is active and for how many more turns.
        Pass it as ``LLMPermissionRequest.skill_session`` so a follow-up
        turn can skip the routing phase.
    time_state:
        When this conversation last spoke, so the ``[now: ...]`` header can
        report an honest elapsed value instead of fabricating one.
    plugin_mode:
        The plugin that handled the previous turn, if any.  The next message
        is offered to it before the action classifier runs, because the
        classifier cannot resolve a referent the message does not contain.
        See :class:`PluginMode`.
    """

    conversation_id: str
    profile_id: str = ""
    channel: str = ""
    channel_conversation_id: str = ""
    started_at: str | None = None
    workspace_type: str = ""
    workspace_target: str | None = None
    skill_session: SkillSession = field(default_factory=SkillSession)
    time_state: TimeState = field(default_factory=TimeState)
    plugin_mode: PluginMode | None = None
    suggest_expert: str | None = None
    expert_active_name: str | None = None

    def enter_expert(self, name: str) -> None:
        """Mark this Expert workspace as active."""
        name = str(name or "").strip()
        if name and self.workspace_type == "expert" and self.workspace_target == name:
            self.expert_active_name = name

    def exit_expert(self, name: str | None = None) -> None:
        """Clear only this Expert workspace's active session."""
        name = str(name or "").strip() or None
        if name is not None and self.workspace_target != name:
            return
        self.expert_active_name = None

    #: The subject-change question awaiting an answer, if any.
    #:
    #: ⚠️ Added 2026-10-04.  Plugin Mode resolves ambiguity by *silently*
    #: releasing the message, and a user who typed "can I see details" got a
    #: synthesised reply about document search with no signal that the trip had
    #: been dropped.  Holding the question here is what makes it visible.
    #: ``None`` means "not asking", which is the normal state and the one the
    #: fast path checks first.
    #:
    #: Deliberately on the conversation, not the assistant: the question is
    #: about *this* conversation's plugin, so it must not be a process-wide
    #: singleton (see the note on ``publish_mode`` below for why that mirror
    #: exists and why it must not be routed on).
    plugin_mode_question: dict | None = None

    def __post_init__(self) -> None:
        if not self.workspace_type:
            self.workspace_type, inferred_target = parse_workspace_identity(
                self.channel_conversation_id
            )
            if self.workspace_target is None:
                self.workspace_target = inferred_target

    @property
    def label(self) -> str:
        """Short identifier for logs."""
        return self.conversation_id or "(unidentified)"


@dataclass
class TurnContext:
    """Ephemeral per-turn data — assembled, used, discarded.

    This is what a subagent should receive.  It is intentionally *not* a
    ``Conversation``: it carries no active-skill state and no clock,
    because a side task neither continues the caller's skill nor shares
    its timeline.
    """

    conversation_id: str | None = None
    route_name: str | None = None
    tools: list[str] = field(default_factory=list)
    history: list[dict[str, str]] = field(default_factory=list)
    turn_no: int | None = None


class ConversationRegistry:
    """Holds one :class:`Conversation` per conversation id.

    Thread-safe: channels (web, email, a scheduler tick) can turn messages
    in concurrently, and two turns of the same conversation must not each
    build a fresh ``SkillSession`` — that would silently defeat the TTL.

    Entries are created on first use and kept for the process lifetime.
    That is a deliberate trade: the alternative is evicting state a
    conversation may still be relying on.  A conversation's *transcript*
    lives in SQLite and is unbounded; this is a small in-memory index
    into it, not a second copy of the history.
    """

    def __init__(self, skill_docs_config: Any = None) -> None:
        self._lock = threading.Lock()
        self._conversations: dict[str, Conversation] = {}
        # Held so SkillSession TTLs come from app.yaml rather than the
        # DEFAULT_TTL constant.
        self._skill_docs_config = skill_docs_config

    def get_or_create(
        self,
        conversation_id: str,
        *,
        profile_id: str = "",
        channel: str = "",
        channel_conversation_id: str = "",
        started_at: str | None = None,
    ) -> Conversation:
        """Return the state for *conversation_id*, creating it if needed."""
        with self._lock:
            existing = self._conversations.get(conversation_id)
            if existing is not None:
                return existing
            conversation = Conversation(
                conversation_id=conversation_id,
                profile_id=profile_id,
                channel=channel,
                channel_conversation_id=channel_conversation_id,
                started_at=started_at,
                # Honour skill_docs.session_ttl instead of the constant.
                skill_session=SkillSession.from_config(self._skill_docs_config),
            )
            self._conversations[conversation_id] = conversation
            return conversation

    def get(self, conversation_id: str) -> Conversation | None:
        with self._lock:
            return self._conversations.get(conversation_id)

    def clear(self, conversation_id: str) -> None:
        """Forget a conversation's in-memory state (tests, explicit reset)."""
        with self._lock:
            self._conversations.pop(conversation_id, None)

    def clear_all(self) -> None:
        with self._lock:
            self._conversations.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._conversations)


# ---------------------------------------------------------------------------
# Most-recent plugin mode — for the UI badge only
# ---------------------------------------------------------------------------

# The badge is repainted by a ``gr.Timer`` that has no handle on the
# ``Conversation``, so it cannot read ``Conversation.plugin_mode``.  This
# mirror holds the most recently set mode and is resolved by a monotonic
# counter.
#
# ⚠️ It is a *mirror for display*, not routing state.  Routing always reads
# the per-conversation field; this exists only so a single-user local UI can
# show what mode is active.  It copies ``ProgressTracker``'s pattern,
# including ``seq`` — on Windows ``time.monotonic()`` has ~15 ms granularity,
# so two writes can share a timestamp and "which is newest" becomes a coin
# flip without a counter.

_MODE_MIRROR_LOCK = threading.Lock()
_mode_mirror: tuple[int, PluginMode | None] = (0, None)
_mode_mirror_by_conversation: dict[str, PluginMode | None] = {}


def publish_mode(conversation_id: str, mode: PluginMode | None) -> None:
    """Publish (or clear) a display mode for one conversation."""
    global _mode_mirror
    with _MODE_MIRROR_LOCK:
        _mode_mirror = (_mode_mirror[0] + 1, mode)
        conversation_id = str(conversation_id or "")
        if conversation_id:
            _mode_mirror_by_conversation[conversation_id] = mode


def current_mode(conversation_id: str | None = None) -> PluginMode | None:
    """The most recently published mode, or ``None``.

    Only for display.  Never route on this: it is process-wide and cannot
    distinguish routing state.  Pass ``conversation_id`` for workspace-
    isolated badge rendering; omitting it preserves the legacy latest-mode
    lookup for existing callers.
    """
    with _MODE_MIRROR_LOCK:
        if conversation_id is not None:
            return _mode_mirror_by_conversation.get(str(conversation_id or ""), None)
        return _mode_mirror[1]