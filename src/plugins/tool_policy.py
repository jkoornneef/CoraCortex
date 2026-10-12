"""Plugin-level tool and capability policy.

Encapsulates the ``tools`` and ``model_requirements`` blocks from
``ingestion_plugins.json`` and provides methods to filter tool requests and
produce ``LLMPermissionRequest`` objects.

There is no separate plugin LLM entry point.  A plugin builds a request
with :meth:`PluginToolPolicy.to_permission_request` and passes it to
:func:`src.llm.llm_call.llm_call`; the policy's ``disallowed`` and
``requested_tools`` travel *on the request*, so ``llm_call`` is the one
place they are enforced.

Effective tool set, in the order it is narrowed::

    1. Plugin code requests tools (e.g. ``["read_file", "write_file"]``)
    2. Plugin ``tools.allowed: []``  -> no tools                   ← THIS MODULE
    3. Plugin ``tools.enabled: false``-> no tools (kill switch)    ← THIS MODULE
    4. Plugin ``tools.disallowed``    -> removes named tools       ← THIS MODULE
    5. Plugin ``tools.allowed``       -> restricts to a subset     ← THIS MODULE
    6. Route YAML ``tools.disallowed``-> removes more              (llm_call)
    7. Route YAML ``tools.enabled``   -> model kill switch         (llm_call)
    8. Resolved capabilities ``.tools``                            (llm_call)

This used to be described as a "6-level cascade" but listed only five
filters under two different numbering schemes, and counted the plugin's
own request as a level.  The order above is what the code actually does.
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
    ``ingestion_plugins.json``.  A plugin that omits these blocks gets a fully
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
        Optional allow-list, with the SAME semantics as the model layer
        (``ModelRoute.tools_allowed``) so one config means one thing:

        * ``None`` (key absent) -> no allow-list; everything the plugin
          requests survives, minus ``tools_disallowed``.
        * ``[]`` (present but empty) -> **no tools at all**.
        * ``["*"]`` -> every tool, minus ``tools_disallowed``.

        These three were previously collapsed: an empty list and a wildcard
        both became ``None``, so ``allowed: []`` granted everything — the
        exact opposite of what the user wrote.  ``filter_tools`` also never
        ran in production, which is how the "placebo" wording survived; it is
        now wired via ``to_permission_request`` and enforced.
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
    # None = no allow-list (default); [] = no tools; ["*"] = every tool.
    tools_allowed: list[str] | None = None
    model_vision: bool = False
    model_tools: bool = True
    model_audio: bool = False
    model_tts: bool = False

    # -- Factory ----------------------------------------------------------

    @classmethod
    def from_config(cls, plugin_config: dict[str, Any]) -> PluginToolPolicy:
        """Parse ``tools`` and ``model_requirements`` from a ingestion_plugins.json entry.

        Parameters
        ----------
        plugin_config:
            The full plugin entry from ``ingestion_plugins.json``.  Example::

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
            # Mirror the model layer exactly: absent -> None, present ->
            # the list verbatim (including [] and ["*"]).  Truthiness here
            # would silently turn "no tools" into "all tools".
            tools_allowed=(
                list(tools_block["allowed"])
                if "allowed" in tools_block
                and isinstance(tools_block["allowed"], (list, tuple))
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

        # ``allowed: []`` means NO tools — checked before the requested list
        # so an explicitly empty allow-list wins even over a non-empty
        # request.  (The model layer treats () the same way.)
        if self.tools_allowed is not None and not self.tools_allowed:
            logger.debug(
                "[PluginToolPolicy] tools.allowed=[] — "
                "no tools permitted for this plugin"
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

        # Plugin-level allow-list.  A wildcard collapses onto "no
        # allow-list" so "disallowed wins" still applies to it — the same
        # rule ModelRoute.effective_tools() uses.
        if self.tools_allowed and "*" not in self.tools_allowed:
            allowed_set = set(self.tools_allowed)
            before = len(allowed)
            allowed = [t for t in allowed if t in allowed_set]
            removed = before - len(allowed)
            if removed:
                logger.debug(
                    "[PluginToolPolicy] Filtered %d tool(s) via "
                    "plugin allowed list: %s",
                    removed,
                    self.tools_allowed,
                )

        return allowed

    # -- Permission request builder ---------------------------------------

    def to_permission_request(
        self,
        model_category: str | None = None,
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
            ``"analysis"``, ``"synthesis"``, ``"vision"``). If omitted,
            filtered tool requests default to ``"synthesis"``; tool-free
            requests default to ``"analysis"``.
        requested_tools:
            Tool names the plugin wants to use (before filtering).
            ``None`` means no tools requested.

        Returns
        -------
        An ``LLMPermissionRequest`` ready for ``llm_call()``.
        """
        filtered = self.filter_tools(requested_tools)

        # If plugin says tools not needed, don't request them.
        need_tools = bool(filtered) and self.model_tools
        if model_category is None:
            model_category = "synthesis" if filtered else "analysis"

        return LLMPermissionRequest(
            model_category=model_category,
            vision=self.model_vision,
            tools=need_tools,
            requested_tools=filtered if filtered else None,
            disallowed=self.tools_disallowed,
            audio=self.model_audio,
            tts=self.model_tts,
        )
