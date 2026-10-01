"""Per-conversation active-skill state.

The two-phase skill flow costs **two model generations per tool-using
turn**: one to route (pick a skill) and one to execute it.  In practice a
skill stays relevant for a short run of related messages, so re-routing
every turn wastes a generation.

:class:`SkillSession` remembers the currently loaded skill and skips the
routing phase while it is still active, subject to a short TTL so a
genuinely new task re-routes.

Scope
-----
This is **per-conversation** mutable state and must never be a module-level
singleton — two concurrent conversations must not share an active skill.
The conversation layer owns the instance and passes it in on each request
via ``LLMPermissionRequest.skill_session``.

Note: ``main.py:_orchestrator_llm_call`` does pass through
:func:`llm_call`, but with an **empty tool set**
(``requested_tools=[]``), so it gets the unified capability checks and
logging without ever entering the two-phase flow.  That is deliberate:
orchestrator prompts are code-authored structured-extraction tasks
("Respond with JSON only"), not conversational turns.  Two-phase routing
is triggered purely by ``load_skill`` surviving the tool filter, so an
empty tool set makes it inert here by construction rather than by
convention — see the docstring on ``_orchestrator_llm_call``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Turns a loaded skill stays active before the routing phase runs again.
# Long enough to cover a follow-up exchange, short enough that a genuinely
# new task re-routes.  Deliberately small — a stale skill is worse than one
# wasted generation.  Overridable per deploy via ``skill_docs.session_ttl``
# in app.yaml; build sessions with ``SkillSession.from_config`` so that key
# is honoured rather than silently ignored.
DEFAULT_TTL = 3


@dataclass
class SkillSession:
    """Tracks the skill currently loaded for one conversation.

    Construct one per conversation and pass it as
    ``LLMPermissionRequest.skill_session`` so a follow-up turn can skip
    the routing phase while the skill is still active.  Build it with
    :meth:`from_config` so ``skill_docs.session_ttl`` in app.yaml is the
    single source of the TTL rather than the ``DEFAULT_TTL`` constant.
    """

    ttl: int = DEFAULT_TTL
    active: str | None = None
    turns_remaining: int = 0
    _instructions: str = field(default="", repr=False)

    @classmethod
    def from_config(cls, skill_docs_config: object = None) -> "SkillSession":
        """Build a session whose TTL comes from ``skill_docs.session_ttl``.

        Accepts a ``SkillDocsConfig`` or anything with a ``session_ttl``
        attribute; ``None`` (or a config without the key) falls back to
        ``DEFAULT_TTL``.  A non-positive or non-numeric TTL is ignored
        rather than producing a session that expires immediately.
        """
        ttl = DEFAULT_TTL
        raw = getattr(skill_docs_config, "session_ttl", None)
        if isinstance(raw, bool):
            raw = None          # a bool here is a config mistake, not a TTL
        if isinstance(raw, int) and raw > 0:
            ttl = raw
        elif raw is not None:
            logger.warning(
                "[skills] Ignoring invalid skill_docs.session_ttl=%r; "
                "using default %d", raw, DEFAULT_TTL,
            )
        return cls(ttl=ttl)

    @property
    def is_active(self) -> bool:
        """True while a skill is loaded and the TTL has not expired."""
        return self.active is not None and self.turns_remaining > 0

    @property
    def instructions(self) -> str:
        """Instructions of the active skill (empty when none is active)."""
        return self._instructions if self.is_active else ""

    def activate(self, name: str, instructions: str = "") -> None:
        """Mark *name* as the active skill and reset the TTL.

        Calling this while another skill is active replaces it (the model
        can break the TTL by loading a different skill mid-session).
        """
        self.active = name
        self._instructions = instructions
        self.turns_remaining = self.ttl

    def consume_turn(self) -> None:
        """Age the session by one turn, clearing it when the TTL expires."""
        if not self.is_active:
            return
        self.turns_remaining -= 1
        if self.turns_remaining <= 0:
            self.clear()

    def clear(self) -> None:
        """Drop the active skill and its body."""
        self.active = None
        self.turns_remaining = 0
        self._instructions = ""

    def __repr__(self) -> str:
        if not self.is_active:
            return "SkillSession(inactive)"
        return (
            f"SkillSession(active={self.active!r}, "
            f"turns_remaining={self.turns_remaining})"
        )
