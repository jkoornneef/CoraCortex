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
    """

    conversation_id: str
    profile_id: str = ""
    channel: str = ""
    channel_conversation_id: str = ""
    started_at: str | None = None
    skill_session: SkillSession = field(default_factory=SkillSession)
    time_state: TimeState = field(default_factory=TimeState)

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