"""
Abstract base class for orchestrator plugins.

Orchestrators are the **workflow** extension point in CoraCortex.  They
manage long-running, multi-phase workflows that persist across conversation
sessions — things like vacation planning, project management, or medication
tracking.

Both registered orchestrators share the persistent workflow ledger from
``src/workflows/engine.py``. The ledger owns lifecycle and step mechanics;
each orchestrator continues to own domain state and phase decisions.

Unlike :class:`SkillPlugin` (single-turn, stateless), orchestrators:

* Own a state machine with named phases.
* Persist state in their own SQLite tables.
* Call the LLM, RAG, and atomic skills as *tools*.
* Intercept the conversation pipeline when they are active.

Lifecycle
---------
1. Instantiate with a store / dependencies.
2. Register via :meth:`OrchestratorRegistry.register` (app launch path:
   PluginHost + a factory in ``src/plugins/builtins.py`` — see
   docs/PLUGIN-GUIDE.md).
3. When the ``ActionClassifier`` detects the orchestrator's domain, it
   activates the orchestrator via :meth:`OrchestratorRegistry.activate`.
4. While active, the orchestrator intercepts all messages in
   ``PersonalAssistant._answer`` before the normal pipeline runs.
5. The orchestrator deactivates itself (or the user explicitly disengages).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class OrchestratorStatus(str, Enum):
    """Lifecycle status of an orchestrator instance."""

    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class ExpertSurface:
    """One independently refreshable surface in an Expert workspace."""

    surface_id: str
    title: str
    kind: str = "html"


@dataclass(frozen=True)
class ExpertWorkspace:
    """Declarative description of an orchestrator-owned Expert panel."""

    title: str
    surfaces: tuple[ExpertSurface, ...] = ()


@dataclass
class OrchestratorResponse:
    """What an orchestrator returns after handling a message.

    Attributes
    ----------
    message:
        Response text for the user.
    actions_taken:
        Human-readable list of actions the orchestrator performed
        (e.g. "Created calendar event: Cruise Jan 15-29").
    needs_input:
        ``True`` if the orchestrator is waiting for a user reply before
        proceeding to the next step.
    context_for_llm:
        Optional extra context the orchestrator wants the synthesis LLM
        to incorporate if normal pipeline processing follows.
    needs_choice:
        A structured question the orchestrator is asking the user, when the
        question has *discrete options* the user should pick between —
        e.g. the overnight hotel proposal from the road trip planner.

        This is deliberately separate from ``message``: ``message`` is prose
        written for a human reading a transcript, and prose cannot carry a
        clickable, stable identifier. A host that can render controls (the
        Gradio picker) reads this; a host that cannot (email, the plain web
        API) ignores it and shows ``message`` alone, which already lists the
        same options in reading order. See ``notes/vacation_orchestrator_
        architecture.md`` §4.1a — the option ``ref`` is an opaque id the user
        never sees or types.
    """

    message: str
    actions_taken: list[str] = field(default_factory=list)
    needs_input: bool = False
    context_for_llm: str = ""
    needs_choice: dict | None = None
    continue_chain: bool = False
    """Run the next phase now, without waiting for the user.

    Distinct from ``needs_input``: that flag says *this handler* has nothing
    to ask, and is True for plain deliverables too — rendering a shortlist or
    listing offers both set ``needs_input=False`` while being the end of the
    turn.  Chaining on ``needs_input`` alone therefore appended "That's
    handled" to a perfectly good offer list (observed live 2026-10-05).

    Only a handler that has *announced* work it is about to do — "Let me
    research some options now." — sets this.  See ``ShoppingCoordinator
    .handle_message`` step 5.
    """


class OrchestratorPlugin(ABC):
    """Base class for stateful, multi-phase workflow orchestrators.

    Subclasses **must** implement :meth:`name`, :meth:`description`,
    :attr:`phase`, :attr:`status`, :meth:`get_context`, and
    :meth:`handle_message`.  Optionally override :meth:`check_in` for
    scheduled time-based progression and :meth:`can_handle` for custom
    routing logic.
    """

    def attach_workflow_engine(self, engine: Any) -> None:
        """Attach the shared workflow engine without changing domain state."""
        self._workflow_engine = engine

    @property
    def workflow_engine(self) -> Any | None:
        return getattr(self, "_workflow_engine", None)

    def sync_workflow(
        self,
        workflow_id: str,
        *,
        phase: str,
        status: OrchestratorStatus,
        context: dict[str, Any] | None = None,
    ) -> Any | None:
        """Mirror a domain workflow into the shared workflow ledger."""
        engine = getattr(self, "_workflow_engine", None)
        if engine is None:
            return None
        from src.workflows.engine import WorkflowStatus
        try:
            shared_status = WorkflowStatus(status.value)
        except ValueError:
            shared_status = WorkflowStatus.ACTIVE
        return engine.sync(
            workflow_id,
            status=shared_status,
            phase=phase,
            context=context,
        )

    def execute_workflow_skill(
        self,
        workflow_id: str,
        step_name: str,
        skill_registry: Any,
        skill_name: str,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """Execute a SkillPlugin through the shared workflow step ledger."""
        engine = getattr(self, "_workflow_engine", None)
        if engine is None:
            skill = skill_registry.get(skill_name) if skill_registry is not None else None
            if skill is None:
                raise KeyError(f"Unknown workflow skill: {skill_name}")
            return skill.execute(**(params or {}))
        return engine.execute_skill(
            workflow_id,
            step_name,
            skill_registry,
            skill_name,
            params,
        )

    # -- required -----------------------------------------------------------

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier, e.g. ``'vacation_planner'``."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description for the ``ActionClassifier``."""
        ...

    def get_activation_markers(self) -> tuple[str, ...]:
        """Return query fragments that clearly indicate this workflow should activate.

        Orchestrators own this contract; skill plugins do not.  The default is
        intentionally empty so a new orchestrator does not silently activate on
        every vague message unless it explicitly supplies markers.
        """
        return ()

    @property
    def activation_markers(self) -> tuple[str, ...]:
        """Compatibility alias for orchestrator code and tests that prefer an attribute."""
        return self.get_activation_markers()

    def matches_query(self, query: str) -> bool:
        """Does *query* clearly fall within this orchestrator's activation domain?"""
        if not query or not query.strip():
            return False
        text = " ".join(query.lower().strip().split())
        markers = self.get_activation_markers()
        return any(marker.lower() in text for marker in markers)

    # -- state --------------------------------------------------------------

    @property
    @abstractmethod
    def phase(self) -> str:
        """Current workflow phase name (e.g. ``'initial_planning'``).

        Used for status display and action classification.
        """
        ...

    @property
    @abstractmethod
    def status(self) -> OrchestratorStatus:
        """Current lifecycle status."""
        ...

    @abstractmethod
    def get_context(self) -> list[dict[str, Any]] | None:
        """Return current orchestrator state as context for the LLM.

        Called whenever the orchestrator is active, to give the LLM
        awareness of the current workflow state.

        Returns a list of context dicts with ``'content'`` and ``'source'``
        keys, or ``None`` if no context is relevant.
        """
        ...

    # -- execution ----------------------------------------------------------

    @abstractmethod
    def handle_message(
        self,
        message: str,
        history: list[dict[str, str]],
        *,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse:
        """Handle a user message within this orchestrator's workflow.

        This is the main entry point.  The orchestrator:

        1. Determines the current phase from persisted state.
        2. Decides what to do next (ask question, execute action, etc.).
        3. Uses ``llm_call`` / ``rag_search`` / ``skill_registry`` as tools.
        4. Persists any state changes.
        5. Returns an :class:`OrchestratorResponse`.

        Parameters
        ----------
        message:
            The user's current message.
        history:
            Full conversation history ``[{role, content}, ...]``.
        llm_call:
            Callable to invoke the LLM for NL understanding / generation.
            Signature: ``(prompt: str, system: str = ...) -> str``.
        rag_search:
            Callable to search RAG / wiki.
            Signature: ``(query: str, top_k: int = ...) -> list[Evidence]``.
        skill_registry:
            The application :class:`SkillRegistry` for calling atomic skills.
        now_iso:
            Current datetime in ISO-8601 format.
        """
        ...

    def check_in(
        self,
        *,
        llm_call: Callable[..., str],
        rag_search: Callable[..., Any],
        skill_registry: Any,
        now_iso: str,
    ) -> OrchestratorResponse | None:
        """Scheduled check-in called by the scheduler.

        Override this to implement time-based workflow progression (e.g.
        "1 month before trip, check for itinerary updates").

        Returns an :class:`OrchestratorResponse` if there's something to
        tell the user, or ``None`` if no action is needed.
        """
        return None

    # -- Expert workspace rendering ----------------------------------------

    def get_workspace(self) -> ExpertWorkspace | None:
        """Describe optional plugin-owned surfaces shown in the Experts tab.

        The default is intentionally empty.  Plugins may override this and
        ``refresh_workspace`` to expose data without the host learning plugin
        names or UI methods.
        """
        return None

    def refresh_workspace(self) -> dict[str, Any]:
        """Return current values keyed by the surface IDs in ``get_workspace``."""
        return {}

    def handle_workspace_action(
        self,
        action_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Handle a plugin-owned workspace action and return status data."""
        return {"success": False, "message": "This Expert has no workspace actions."}

    # -- routing ------------------------------------------------------------

    def can_handle(
        self, message: str, history: list[dict[str, str]]
    ) -> bool:
        """Quick check whether this orchestrator should handle *message*.

        The default returns ``True`` when status is :attr:`ACTIVE`.  Override
        for smarter routing (e.g. checking message keywords).
        """
        return self.status == OrchestratorStatus.ACTIVE

    # -- lifecycle ----------------------------------------------------------

    def suspend(self) -> None:
        """Suspend the orchestrator (e.g. user wants to talk about something
        else).  The orchestrator remains registered and can be resumed."""
        pass

    def resume(self) -> None:
        """Resume a suspended orchestrator."""
        pass
