"""Plugin-level tool and capability policy.

Encapsulates the ``tools`` and ``model_requirements`` blocks from
``plugins.json`` and provides methods to filter tool requests and
produce ``LLMPermissionRequest`` objects.

Cascading filter pipeline (top-down, earlier levels win)::

    1. Plugin code requests tools (e.g. ``["read_file", "write_file"]``)
    2. Plugin ``tools.disallowed`` removes specific tools          ← THIS MODULE
    3. Plugin ``tools.enabled`` master kill-switch                 ← THIS MODULE
    4. Model YAML ``tools.disallowed`` removes more tools          (llm_call)
    5. Model YAML ``tools.enabled`` kill-switch                    (llm_call)
    6. Model abilities (``ModelCapabilities.tools``)               (llm_call)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from src.llm.modality import LLMPermissionRequest

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# PluginToolPolicy
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PluginToolPolicy:
    """Per-plugin tool and capability restrictions.

    Loaded from the ``tools`` and ``model_requirements`` blocks in
    ``plugins.json``.  A plugin that omits these blocks gets a fully
    permissive policy (all tools allowed, no special model needs).

    Parameters
    ----------
    tools_enabled:
        Master kill switch for tool calling.  When *False*, **no**
        tools are sent to the LLM regardless of ``requested_tools``
        or ``tools_allowed``.
    tools_disallowed:
        Tool names this plugin forbids.  These are stripped *before*
        the model-level disallowed list is applied.
    tools_allowed:
        Optional whitelist.  When non-empty, only these tools survive
        even if the plugin code requests others.  ``None`` or empty
        list means "all tools" (the default) — this is effectively a
        placebo because tools are on by default, but we parse it
        without error for forward-compatibility.
    model_vision:
        Whether this plugin needs vision capability.
    model_tools:
        Whether this plugin needs tool-calling capability at all.
    model_audio:
        Whether this plugin needs audio capability.
    model_tts:
        Whether this plugin needs text-to-speech capability.
    """

    tools_enabled: bool = True
    tools_disallowed: list[str] = field(default_factory=list)
    tools_allowed: list[str] | None = None  # None = all tools allowed (default)
    model_vision: bool = False
    model_tools: bool = True
    model_audio: bool = False
    model_tts: bool = False

    # -- Factory ----------------------------------------------------------

    @classmethod
    def from_config(cls, plugin_config: dict[str, Any]) -> PluginToolPolicy:
        """Parse ``tools`` and ``model_requirements`` from a plugins.json entry.

        Parameters
        ----------
        plugin_config:
            The full plugin entry from ``plugins.json``.  Example::

                {
                    "plugin_type": "music",
                    "enabled": true,
                    "config": { ... },
                    "tools": {
                        "enabled": true,
                        "disallowed": ["write_file", "clipboard"],
                        "allowed": ["read_file"]
                    },
                    "model_requirements": {
                        "vision": false,
                        "tools": true
                    }
                }

        If either block is missing the defaults are fully permissive.
        Unknown keys in ``tools`` or ``model_requirements`` are silently
        ignored so the schema can grow without breaking existing configs.
        """
        tools_block = plugin_config.get("tools") or {}
        mr_block = plugin_config.get("model_requirements") or {}

        return cls(
            tools_enabled=tools_block.get("enabled", True),
            tools_disallowed=list(tools_block.get("disallowed", [])),
            tools_allowed=(
                list(tools_block["allowed"])
                if "allowed" in tools_block and tools_block["allowed"]
                else None
            ),
            model_vision=mr_block.get("vision", False),
            model_tools=mr_block.get("tools", True),
            model_audio=mr_block.get("audio", False),
            model_tts=mr_block.get("tts", False),
        )

    # -- Filtering --------------------------------------------------------

    def filter_tools(
        self, requested_tools: list[str] | None
    ) -> list[str]:
        """Apply plugin-level tool filtering (Levels 2-3 of the pipeline).

        Level 1 (plugin code requesting tools) is the *input* to this
        method.  Levels 4-6 are applied later by ``llm_call``.

        Parameters
        ----------
        requested_tools:
            Tool names the plugin code wants to use.

        Returns
        -------
        Filtered list of tool names.  May be empty.
        """
        if not requested_tools:
            return []

        # Level 3: master kill switch
        if not self.tools_enabled:
            logger.debug(
                "[PluginToolPolicy] tools.enabled=false — "
                "all tools suppressed for this plugin"
            )
            return []

        allowed = list(requested_tools)

        # Level 2: plugin-level disallowed
        if self.tools_disallowed:
            disallowed_set = set(self.tools_disallowed)
            before = len(allowed)
            allowed = [t for t in allowed if t not in disallowed_set]
            removed = before - len(allowed)
            if removed:
                logger.debug(
                    "[PluginToolPolicy] Filtered %d tool(s) via "
                    "plugin disallowed list: %s",
                    removed,
                    self.tools_disallowed,
                )

        # Placebo: tools.allowed whitelist (non-empty = restrict to subset)
        if self.tools_allowed:
            allowed_set = set(self.tools_allowed)
            before = len(allowed)
            allowed = [t for t in allowed if t in allowed_set]
            removed = before - len(allowed)
            if removed:
                logger.debug(
                    "[PluginToolPolicy] Filtered %d tool(s) via "
                    "plugin allowed whitelist: %s",
                    removed,
                    self.tools_allowed,
                )

        return allowed

    # -- Permission request builder ---------------------------------------

    def to_permission_request(
        self,
        model_category: str = "analysis",
        requested_tools: list[str] | None = None,
    ) -> LLMPermissionRequest:
        """Build an ``LLMPermissionRequest`` incorporating plugin requirements.

        The returned request carries the *filtered* tool list and the
        plugin's disallowed list so that ``llm_call`` can apply
        Levels 4-6 (model disallowed, model enabled, model abilities).

        Parameters
        ----------
        model_category:
            The routing category for model selection (e.g.
            ``"analysis"``, ``"synthesis"``, ``"vision"``).
        requested_tools:
            Tool names the plugin wants to use (before filtering).
            ``None`` means no tools requested.

        Returns
        -------
        An ``LLMPermissionRequest`` ready for ``llm_call()``.
        """
        filtered = self.filter_tools(requested_tools)

        # If plugin says tools not needed, don't request them
        need_tools = bool(filtered) and self.model_tools

        return LLMPermissionRequest(
            model_category=model_category,
            vision=self.model_vision,
            tools=need_tools,
            requested_tools=filtered if filtered else None,
            disallowed=self.tools_disallowed,
            audio=self.model_audio,
            tts=self.model_tts,
        )
