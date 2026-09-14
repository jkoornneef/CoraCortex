"""
Orchestrator registry — manages lifecycle and activation of orchestrators.

The :class:`OrchestratorRegistry` holds all registered orchestrators and
tracks which one is currently active.  Only one orchestrator can be active
at a time — while active it intercepts all messages in the main pipeline.
"""

from __future__ import annotations

import logging
from typing import Any

from src.plugins.orchestrators.base import OrchestratorPlugin, OrchestratorStatus

logger = logging.getLogger(__name__)


class OrchestratorRegistry:
    """Central registry for orchestrator plugins.

    Usage::

        registry = OrchestratorRegistry()
        registry.register(VacationPlannerOrchestrator(...))

        # Activate when intent classifier detects vacation planning
        registry.activate("vacation_planner")

        # In the pipeline — check for active orchestrator
        active = registry.get_active()
        if active and active.can_handle(message, history):
            response = active.handle_message(...)
    """

    def __init__(self) -> None:
        self._orchestrators: dict[str, OrchestratorPlugin] = {}
        self._active_name: str | None = None

    # -- registration -------------------------------------------------------

    def register(self, orch: OrchestratorPlugin) -> None:
        """Register an orchestrator.  Logs a warning if the name is taken."""
        if orch.name in self._orchestrators:
            logger.warning(
                "Replacing existing orchestrator %r with %s",
                orch.name,
                type(orch).__name__,
            )
        self._orchestrators[orch.name] = orch
        logger.debug(
            "Registered orchestrator: %s (%s)", orch.name, type(orch).__name__
        )

    def unregister(self, name: str) -> OrchestratorPlugin | None:
        """Remove and return an orchestrator by name, or ``None``."""
        orch = self._orchestrators.pop(name, None)
        if orch is not None:
            if self._active_name == name:
                self._active_name = None
            logger.debug("Unregistered orchestrator: %s", name)
        return orch

    # -- lookup -------------------------------------------------------------

    def get(self, name: str) -> OrchestratorPlugin | None:
        """Return an orchestrator by name, or ``None``."""
        return self._orchestrators.get(name)

    def has(self, name: str) -> bool:
        """Return ``True`` if an orchestrator with *name* is registered."""
        return name in self._orchestrators

    @property
    def names(self) -> list[str]:
        """Return sorted list of registered orchestrator names."""
        return sorted(self._orchestrators.keys())

    def list_all(self) -> list[OrchestratorPlugin]:
        """Return all registered orchestrators."""
        return list(self._orchestrators.values())

    def __len__(self) -> int:
        return len(self._orchestrators)

    def __contains__(self, name: str) -> bool:
        return name in self._orchestrators

    # -- activation ---------------------------------------------------------

    def get_active(self) -> OrchestratorPlugin | None:
        """Return the currently active orchestrator, or ``None``."""
        if self._active_name is None:
            return None
        orch = self._orchestrators.get(self._active_name)
        if orch is None:
            # Active orchestrator was removed — reset
            self._active_name = None
            return None
        return orch

    def activate(self, name: str) -> OrchestratorPlugin | None:
        """Activate an orchestrator by name.

        Deactivates any currently active orchestrator first.
        Returns the activated orchestrator, or ``None`` if not found.
        """
        orch = self._orchestrators.get(name)
        if orch is None:
            logger.warning("Cannot activate unknown orchestrator: %s", name)
            return None

        if self._active_name and self._active_name != name:
            logger.info(
                "Deactivating %s to activate %s", self._active_name, name
            )
            self._deactivate_current()

        self._active_name = name
        orch.resume()
        logger.info("Activated orchestrator: %s", name)
        return orch

    def deactivate(self) -> OrchestratorPlugin | None:
        """Deactivate the current orchestrator.

        Returns the deactivated orchestrator, or ``None``.
        """
        orch = self._deactivate_current()
        if orch is not None:
            logger.info("Deactivated orchestrator: %s", orch.name)
        return orch

    def _deactivate_current(self) -> OrchestratorPlugin | None:
        """Suspend the current active orchestrator and clear the slot."""
        if self._active_name is None:
            return None
        orch = self._orchestrators.get(self._active_name)
        if orch is not None:
            orch.suspend()
        self._active_name = None
        return orch
