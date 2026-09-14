# src/core/registry.py

"""
Unified registry for all extension points in CoraCortex.

Categories
----------
1. **Source connectors** — discover and load documents from external systems
   (OneNote, Obsidian, Google Drive, …).  Managed by
   :class:`src.plugins.registry.PluginRegistry`.
2. **Document handlers** — format-specific processors (.pdf, .html, .xlsx).
3. **Skills** — tool-calling capabilities the LLM can invoke (web search,
   home automation, …).
4. **Channel adapters** — transport layers that carry conversations (web,
   email, Slack, …).

The :class:`AppRegistry` is the single object that the rest of the
application uses to look up any extension.  It is intentionally thin —
it holds references and provides lookup, not lifecycle management.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class AppRegistry:
    """Central lookup for every extension point in the application."""

    def __init__(self) -> None:
        # Category 1 — source connectors (delegated to PluginRegistry)
        self.plugins: Any = None  # src.plugins.registry.PluginRegistry

        # Category 2 — document handlers keyed by file extension
        self.handlers: dict[str, Any] = {}

        # Category 3 — skills (tool-calling) keyed by skill name
        # Legacy dict for backward compatibility with existing callers
        self.skills: dict[str, Any] = {}

        # Category 3b — structured skill registry (Phase B+)
        from src.plugins.skills.registry import SkillRegistry
        self.skill_registry: SkillRegistry = SkillRegistry()

        # Category 3c — orchestrator registry (long-running workflows)
        from src.plugins.orchestrators.registry import OrchestratorRegistry
        self.orchestrator_registry: OrchestratorRegistry = OrchestratorRegistry()

        # Category 4 — channel adapters keyed by channel name
        self.channels: dict[str, Any] = {}

    # -- handlers ----------------------------------------------------------

    def register_handler(self, extensions: list[str], handler_class: Any) -> None:
        """Register a document handler for one or more file extensions."""
        for ext in extensions:
            key = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            self.handlers[key] = handler_class
            logger.debug("Registered handler for %s", key)

    def get_handler(self, extension: str) -> Any | None:
        key = extension.lower() if extension.startswith(".") else f".{extension.lower()}"
        return self.handlers.get(key)

    # -- skills (legacy dict) ----------------------------------------------

    def register_skill(self, name: str, skill: Any) -> None:
        """Register a skill in both the legacy dict and the new registry.

        If *skill* is a :class:`SkillPlugin` instance it is also added to
        the structured :attr:`skill_registry`.  Plain objects are only
        added to the legacy dict for backward compatibility.
        """
        self.skills[name] = skill
        logger.debug("Registered skill: %s", name)

        # Also register in the structured registry if it's a SkillPlugin
        try:
            from src.plugins.skills.base import SkillPlugin
            if isinstance(skill, SkillPlugin):
                self.skill_registry.register(skill)
        except ImportError:
            pass

    def get_skill(self, name: str) -> Any | None:
        return self.skills.get(name)

    # -- channels ----------------------------------------------------------

    def register_channel(self, name: str, adapter: Any) -> None:
        """Register a channel adapter (web, email, slack, …)."""
        self.channels[name] = adapter
        logger.debug("Registered channel: %s", name)

    def get_channel(self, name: str) -> Any | None:
        return self.channels.get(name)