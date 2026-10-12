"""Subagents: bounded LLM calls with an explicit relation to their caller.

A subagent is a second LLM call made *by* code that is already inside a
turn — an orchestrator pulling trip details, a plugin describing an image.
It is not a new conversation, and the difference matters.

The problem this solves: today there are three ways to make a nested LLM
call and each has quietly different state semantics.

* ``_orchestrator_llm_call`` (``main.py``) passes ``skill_session=None``
  and ``time_state=None``.
* ``image_enrich._call_via_llm_call`` passes neither.
* ``SkillPlugin.execute_from_query`` bypasses ``llm_call`` entirely and
  builds a hardcoded ``ChatAgent``.

None of these are *named*.  A reader cannot tell whether ``None`` means
"deliberately stateless" or "nobody wired this up", which is how
``SkillSession`` and ``TimeState`` ended up built, fully tested, and never
constructed in production.

Three relations, and the difference between them is what state the subagent
may see and what state it may change:

``CONTINUES``
    The subagent is still answering the *same* user turn.  It inherits the
    caller's ``SkillSession`` and ``TimeState``, so it continues the active
    skill and shares the timeline.  This is the orchestrator: the user
    asked a question, and the orchestrator's extraction is part of
    answering it.  Sharing the clock is what makes the ``[now: ...]``
    header honest — a subagent that reported "45s since last turn" using
    its own fresh ``TimeState`` would always be wrong.

``SIDE``
    Parallel exploration.  The result returns to the caller but never enters
    the conversation, and nothing the subagent does can advance the
    caller's turn number or consume the caller's skill TTL.  Fresh
    ``TimeState`` and no ``SkillSession``.

``NEW``
    A genuinely separate thread of work with its own timeline — describing
    an image while ingesting a folder, say.  Fresh ``TimeState``, fresh
    skill routing.  Same as SIDE in mechanics; separate in *intent*, and
    the distinction is kept because "should this count as part of the
    conversation?" is a question that recurs and deserves a name.

The trust boundary
------------------
:class:`SubagentRunner` is injected, never imported.  Construction is the
grant: code that was handed a runner may spawn subagents, code that was not
may not.  There is deliberately no module-level singleton and no
``get_subagent_runner()`` accessor, because an accessor is reachable from
any import and would make the boundary conventional rather than enforced.

Memory
------
A subagent may read memory.  It may write only when the caller passes a
``MemoryWriter``, and that is per-call rather than per-relation: a SIDE
agent surveying a folder might legitimately notice something worth
remembering, while an image description over untrusted third-party content
must not be able to write durable state on its own.  A runner with no
writer cannot write, and asking is not possible — there is nothing to opt
into.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from src.conversation.state import Conversation, TurnContext
from src.llm.modality import LLMPermissionRequest
from src.llm.time_awareness import TimeState
from src.skills.session import SkillSession

logger = logging.getLogger(__name__)


class Relation(str, Enum):
    """How a subagent relates to the conversation that spawned it."""

    #: Same user turn.  Inherits the caller's skill session and clock.
    CONTINUES = "continues"
    #: Parallel exploration.  Results return to the caller; nothing else moves.
    SIDE = "side"
    #: A separate thread of work with its own timeline.
    NEW = "new"


class MemoryWriter:
    """The only way a subagent can write durable memory.

    Wraps a ``MemoryStore`` (or anything with the same ``set``) rather than
    accepting one directly, so the *act* of granting write access is a
    visible object rather than a bare parameter.  Passing ``None`` — the
    default — means no writes, and there is no way to reach the underlying
    store from a runner that was not given one.
    """

    def __init__(self, store: Any, *, label: str = "") -> None:
        self._store = store
        self._label = label or getattr(store, "json_path", "memory")
        self._lock = threading.Lock()
        self.writes: list[tuple[str, Any]] = []

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._store.set(key, value)
            self.writes.append((key, value))
        logger.info(
            "[subagent] Memory write to %s via %s: %s",
            self._label, key, type(value).__name__,
        )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._store.snapshot()


@dataclass(frozen=True)
class SubagentResult:
    """What a subagent produced.

    ``history`` is returned but is the subagent's *own* — it is never merged
    into the caller's transcript.  That is the whole point of SIDE, and
    returning it would invite exactly the merge the relation forbids.

    ``memory_writer`` is the grant the caller passed to :meth:`SubagentRunner.run`,
    carried so the code driving the subagent can actually use it.  It is a
    grant to *code*, not to the model: the model gets no memory-write tool
    unless the caller lists one in ``tools=``, and that is already governed
    by the rights algebra.  ``None`` means no writes were permitted.
    """

    text: str
    relation: Relation
    conversation_id: str
    history: list[dict[str, Any]] = field(default_factory=list)
    routed_through: str = ""
    #: Whether this call could report a real elapsed gap.  False for NEW and
    #: SIDE (fresh ``TimeState``, nothing to measure against) and for
    #: CONTINUES on a caller that had no conversation to share.
    saw_elapsed: bool = False
    memory_writer: MemoryWriter | None = None

    def write_memory(self, key: str, value: Any) -> bool:
        """Write to durable memory, if the caller granted that.

        Returns ``False`` rather than raising when no writer was granted: a
        subagent that cannot remember should still be able to answer, and
        the refusal is already logged.
        """
        if self.memory_writer is None:
            logger.warning(
                "[subagent] %s subagent tried to write memory key %r but no "
                "writer was granted by the caller — refusing.",
                self.relation.value, key,
            )
            return False
        self.memory_writer.set(key, value)
        return True


class SubagentRunner:
    """Spawns subagent LLM calls.

    Injected into plugins and orchestrators at construction.  Holds no
    mutable per-call state — ``conversation`` is passed per invocation and
    every derived object is local — so one runner can serve concurrent
    conversations without leaking state between them.
    """

    def __init__(
        self,
        llm_call: Callable[..., Any],
        *,
        model_router: Any = None,
        capability_resolver: Any = None,
        time_awareness: Any = None,
        memory_reader: Any = None,
    ) -> None:
        self._llm_call = llm_call
        self._model_router = model_router
        self._capability_resolver = capability_resolver
        self._time_awareness = time_awareness
        self._memory_reader = memory_reader

    # -- introspection, for tests and logging ----------------------------

    @property
    def model_router(self) -> Any:
        return self._model_router

    @property
    def capability_resolver(self) -> Any:
        return self._capability_resolver

    def set_memory_reader(self, store: Any) -> None:
        """Attach a memory store for reading.

        Separate from the constructor because the app builds the runner
        before the memory store exists.  Only *reading* is granted here;
        writing always requires a per-call :class:`MemoryWriter`, which no
        runner holds by default.
        """
        self._memory_reader = store

    def read_memory(self, key: str, default: Any = None) -> Any:
        """Read structured memory.  Always permitted — reading is safe."""
        if self._memory_reader is None:
            return default
        try:
            return self._memory_reader.get(key, default)
        except Exception:                      # noqa: BLE001
            logger.warning("[subagent] Memory read of %r failed", key,
                           exc_info=True)
            return default

    # -- the API ----------------------------------------------------------

    def run(
        self,
        prompt: str,
        *,
        relation: Relation = Relation.SIDE,
        conversation: Conversation | None = None,
        route_name: str | None = None,
        system: str | None = None,
        tools: list[str] | None = None,
        vision: bool = False,
        audio: bool = False,
        tts: bool = False,
        history: list[dict[str, Any]] | None = None,
        attachments: list | None = None,
        temperature: float = 0.2,
        preserve_system: bool = False,
        stop_after_tool_call: bool = False,
        memory: MemoryWriter | None = None,
        label: str = "",
        usage_scope: str = "",
    ) -> SubagentResult:
        """Run one subagent call and return its result.

        ``relation`` decides which state the call sees:

        ============  ==================  ==================
        relation      skill_session      time_state
        ============  ==================  ==================
        CONTINUES     the caller's       the caller's (shared)
        SIDE          fresh (none)       fresh
        NEW           fresh (none)       fresh
        ============  ==================  ==================

        CONTINUES with no ``conversation`` falls back to fresh state rather
        than raising: a caller that has not established a conversation yet
        should still get an answer, and silently inventing a shared clock
        would be worse than admitting there is nothing to share.

        ``usage_scope`` attributes this subagent's token spend to a
        workflow instance.  A five-step orchestrator makes many such calls,
        and the question worth answering is what *that workflow* cost — so
        the caller passes one scope across its steps and reads the total
        back from the usage store (see :mod:`src.llm.usage`).

        If ``route_name`` is omitted, tool-bearing calls use ``synthesis``
        and tool-free calls use ``analysis``. Explicit routes are preserved.
        """
        route_name = route_name or ("synthesis" if tools else "analysis")
        skill_session, time_state, shares_clock = self._state_for(
            relation, conversation,
        )

        turn = TurnContext(
            conversation_id=(
                conversation.conversation_id if shares_clock and conversation else None
            ),
            route_name=route_name,
            tools=list(tools or ()),
            history=list(history or ()),
            turn_no=getattr(time_state, "turn_no", None),
        )

        request = LLMPermissionRequest(
            model_category=route_name,
            vision=vision,
            tools=bool(tools),
            requested_tools=list(tools) if tools else None,
            audio=audio,
            tts=tts,
            skill_session=skill_session,
            time_state=time_state,
            time_awareness=self._time_awareness,
            usage_scope=usage_scope,
            usage_label=label or f"subagent:{relation.value}",
        )

        logger.info(
            "[subagent] %s%s route=%s vision=%s tools=%s shares_clock=%s",
            relation.value,
            f" ({label})" if label else "",
            route_name, vision, bool(tools), shares_clock,
        )

        response, history_out = self._llm_call(
            request,
            prompt=prompt,
            system=system,
            history=turn.history or None,
            attachments=attachments,
            temperature=temperature,
            model_router=self._model_router,
            capability_resolver=self._capability_resolver,
            preserve_system=preserve_system,
            stop_after_tool_call=stop_after_tool_call,
        )

        return SubagentResult(
            text=response,
            relation=relation,
            conversation_id=turn.conversation_id or "",
            history=list(history_out or ()),
            routed_through=route_name,
            # A fresh TimeState has no previous turn to measure from, so
            # elapsed can only ever be reported by a call that shares one.
            saw_elapsed=shares_clock,
            memory_writer=memory,
        )

    def _state_for(
        self,
        relation: Relation,
        conversation: Conversation | None,
    ) -> tuple[SkillSession | None, TimeState | None, bool]:
        """Resolve (skill_session, time_state, shares_clock) for a relation."""
        if relation is Relation.CONTINUES and conversation is not None:
            return (
                conversation.skill_session,
                conversation.time_state,
                True,
            )
        if relation is Relation.NEW:
            # A fresh session rather than None: routing still has to happen,
            # and None means "always re-route" on every *subsequent* turn of
            # this subagent, which for a multi-step NEW agent is wrong.
            return (SkillSession(), TimeState(), False)
        # SIDE, and CONTINUES with no conversation to continue.
        return (None, TimeState(), False)
