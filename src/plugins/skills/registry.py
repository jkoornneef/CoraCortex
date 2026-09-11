"""
Skill registry — manages discovery, schema collection, and handler mapping.

The :class:`SkillRegistry` replaces the plain ``skills: dict`` previously
held in :class:`AppRegistry`.  It wraps skill instances and exposes
convenience methods for the ``ActionClassifier``, ``ResponseGenerator``,
and the tool-calling handler loop.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from src.core.contracts import SkillCapability, SkillSchema
from src.plugins.skills.base import SkillPlugin

logger = logging.getLogger(__name__)


class SkillRegistry:
    """Central registry for all skill plugins.

    Usage::

        registry = SkillRegistry()
        registry.register(CalendarOpsSkill(...))
        registry.register(TodoOpsSkill(...))

        # Collect schemas for the LLM
        schemas = registry.all_schemas()

        # Build handler dict for ChatAgent tool loop
        handlers = registry.get_handlers()
    """

    def __init__(self) -> None:
        self._skills: dict[str, SkillPlugin] = {}

    # -- registration -------------------------------------------------------

    def register(self, skill: SkillPlugin) -> None:
        """Register a skill plugin.

        If a skill with the same name is already registered it is replaced
        and a warning is logged.
        """
        if skill.name in self._skills:
            logger.warning(
                "Replacing existing skill %r with %s",
                skill.name,
                type(skill).__name__,
            )
        self._skills[skill.name] = skill
        logger.debug("Registered skill: %s (%s)", skill.name, type(skill).__name__)

    def unregister(self, name: str) -> SkillPlugin | None:
        """Remove and return a skill by name, or ``None`` if not found."""
        skill = self._skills.pop(name, None)
        if skill is not None:
            logger.debug("Unregistered skill: %s", name)
        return skill

    # -- lookup -------------------------------------------------------------

    def get(self, name: str) -> SkillPlugin | None:
        """Return a skill by name, or ``None``."""
        return self._skills.get(name)

    def has(self, name: str) -> bool:
        """Return ``True`` if a skill with *name* is registered."""
        return name in self._skills

    @property
    def names(self) -> list[str]:
        """Return sorted list of registered skill names."""
        return sorted(self._skills.keys())

    def __len__(self) -> int:
        return len(self._skills)

    def __contains__(self, name: str) -> bool:
        return name in self._skills

    # -- schema collection --------------------------------------------------

    def all_schemas(self) -> list[SkillSchema]:
        """Return the tool schema for every registered skill."""
        return [skill.get_tool_schema() for skill in self._skills.values()]

    def schemas_for(self, names: list[str]) -> list[SkillSchema]:
        """Return tool schemas for the given skill names only.

        Names not found in the registry are silently skipped.
        """
        schemas: list[SkillSchema] = []
        for name in names:
            skill = self._skills.get(name)
            if skill is not None:
                schemas.append(skill.get_tool_schema())
            else:
                logger.debug("Schema requested for unknown skill: %s", name)
        return schemas

    # -- capability queries -------------------------------------------------

    def context_providers(self) -> list[SkillPlugin]:
        """Return skills that can provide read-only context."""
        return [
            skill
            for skill in self._skills.values()
            if skill.get_capabilities().provides_context
        ]

    def skills_with_side_effects(self) -> list[SkillPlugin]:
        """Return skills that can create, modify, or delete data."""
        return [
            skill
            for skill in self._skills.values()
            if skill.get_capabilities().has_side_effects
        ]

    def all_capabilities(self) -> list[SkillCapability]:
        """Return capabilities for every registered skill."""
        return [skill.get_capabilities() for skill in self._skills.values()]

    # -- handler mapping (for ChatAgent tool loop) --------------------------

    def get_handlers(self) -> dict[str, Callable[[dict], Any]]:
        """Return a ``{name: handler}`` dict for the LLM tool-calling loop.

        Each handler is a thin wrapper around ``skill.execute(**args)`` that
        catches exceptions and returns an error dict instead of propagating.
        """
        handlers: dict[str, Callable[[dict], Any]] = {}
        for name, skill in self._skills.items():
            handlers[name] = self._make_handler(skill)
        return handlers

    @staticmethod
    def _make_handler(skill: SkillPlugin) -> Callable[[dict], Any]:
        """Wrap a skill's ``execute`` method as a handler callable.

        The handler receives a single ``args`` dict (from the LLM tool call)
        and returns a JSON-serialisable result.
        """

        def handler(args: dict[str, Any]) -> dict[str, Any]:
            try:
                result = skill.execute(**args)
                if not isinstance(result, dict):
                    return {"output": str(result)}
                return result
            except Exception as exc:
                logger.error(
                    "Skill %r raised %s: %s", skill.name, type(exc).__name__, exc
                )
                return {"error": str(exc), "success": False}

        return handler
