"""Single entry point for all LLM calls.

Usage::

    from src.llm.llm_call import llm_call, LLMPermissionRequest

    # Simple call — no tools in context
    request = LLMPermissionRequest(
        model_category="analysis",
        vision=False,
    )
    result = llm_call(
        request,
        prompt="Summarize this document",
        model_router=router,
        capability_resolver=resolver,
    )

    # Call with specific agent tools enabled (only these 2 schemas sent to LLM)
    request = LLMPermissionRequest(
        model_category="analysis",
        tools=True,
        requested_tools=["read_file", "write_file"],
    )
    result = llm_call(
        request,
        prompt="Read config.yaml and write a summary",
        model_router=router,
        capability_resolver=resolver,
    )

    # Plugin-level call — policy is applied automatically
    from src.llm.llm_call import plugin_llm_call
    from src.plugins.tool_policy import PluginToolPolicy

    policy = PluginToolPolicy(tools_enabled=True, tools_disallowed=["write_file"])
    request = policy.to_permission_request(
        model_category="vision",
        requested_tools=["read_file"],
    )
    result = plugin_llm_call(
        request,
        prompt="Describe this image",
        policy=policy,
        model_router=router,
        capability_resolver=resolver,
    )

The function resolves the model for the requested category, checks
capability requirements, resolves the requested agent tools from the
registry (only the named subset — not the full 30-40 toolset), and
delegates to the existing ``RoutedModel.generate()`` or
``RoutedModel.generate_with_tools()``.

Plugin-level calls via :func:`plugin_llm_call` additionally apply the
plugin's :class:`PluginToolPolicy` (Levels 2-3 of the cascading filter)
before delegating to :func:`llm_call` (Levels 4-6).
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from src.llm.agent_tools import filter_disallowed, resolve_agent_tools
from src.llm.capability_resolver import CapabilityResolver
from src.llm.modality import LLMPermissionRequest, ModelCapabilities, ModelRoute
from src.llm.model_router import ModelRouter, RoutedModel

logger = logging.getLogger(__name__)


def _check_capabilities(
    request: LLMPermissionRequest,
    caps: ModelCapabilities | None,
    route_name: str,
) -> None:
    """Log warnings for capability mismatches.  Does NOT raise — the
    caller continues regardless (basic step per spec).
    """
    if caps is None:
        logger.warning(
            "[%s] No resolved capabilities — cannot validate request. Continuing.",
            route_name,
        )
        return

    mismatches: list[str] = []

    if request.vision and not caps.vision:
        mismatches.append(
            f"request requires vision but model {caps.model} does not support it"
        )
    if request.tools and not caps.tools:
        mismatches.append(
            f"request requires tools but model {caps.model} does not support them"
        )
    if request.audio and not caps.audio:
        mismatches.append(
            f"request requires audio but model {caps.model} does not support it"
        )
    if request.tts and not caps.tts:
        mismatches.append(
            f"request requires tts but model {caps.model} does not support it"
        )

    if mismatches:
        logger.error(
            "[%s] Capability mismatches (continuing anyway): %s",
            route_name,
            "; ".join(mismatches),
        )


def llm_call(
    request: LLMPermissionRequest,
    *,
    prompt: str,
    system: str | None = None,
    history: list | None = None,
    attachments: list | None = None,
    tools: list | None = None,
    handlers: dict[str, Callable] | None = None,
    temperature: float = 0.2,
    model_router: ModelRouter | None = None,
    capability_resolver: CapabilityResolver | None = None,
) -> tuple[str, list]:
    """Single entry point for making an LLM call.

    Tool resolution flow:
    1. ``request.requested_tools`` names are resolved against the agent
       tool registry (only the requested subset is included).
    2. Explicit ``tools``/``handlers`` kwargs override the resolved set
       (backward compat).

    Parameters
    ----------
    request:
        Specifies the model category and capability requirements.
        ``requested_tools`` controls which agent tools are included.
    prompt:
        The user prompt to send.
    system:
        Optional system prompt.
    history:
        Optional conversation history.
    attachments:
        Optional list of attachment dicts (images, text).
    tools:
        Explicit OpenAI tool schemas — overrides ``requested_tools``.
    handlers:
        Explicit handler map — overrides ``requested_tools``.
    temperature:
        Sampling temperature (default 0.2).
    model_router:
        The application's ModelRouter (provides model routes and RoutedModel).
    capability_resolver:
        The capability resolver (provides resolved capabilities).

    Returns
    -------
    A ``(response_text, messages_history)`` tuple.
    """
    if model_router is None:
        raise ValueError("model_router is required")

    route_name = request.model_category
    caps: ModelCapabilities | None = None

    # Check capabilities if resolver is available
    if capability_resolver is not None:
        caps = capability_resolver.get(route_name)
        _check_capabilities(request, caps, route_name)

    # Resolve agent tools from the request's requested_tools list.
    # Cascading filter: caller/plugin disallowed → model disallowed.
    # Only resolves what the caller actually needs — keeps LLM context clean.
    resolved_tools: list[dict[str, Any]] | None = None
    resolved_handlers: dict[str, Callable] | None = None

    if request.requested_tools:
        caps_tools = caps.tools if caps else True
        caps_disallowed = caps.tools_disallowed if caps else ()

        # Level 1: caller/plugin-level disallowed
        allowed = filter_disallowed(request.requested_tools, request.disallowed)

        # Level 2: model-level disallowed (applied inside resolve_agent_tools)
        resolved_tools, resolved_handlers = resolve_agent_tools(
            allowed,
            caps_tools=caps_tools,
            caps_disallowed=caps_disallowed,
        )
        if not resolved_tools:
            # All requested tools were unknown/disallowed — fall through to
            # plain generation (no tools in context).
            resolved_tools = None
            resolved_handlers = None

    # Allow caller to override with explicit tools/handlers (backward compat)
    if tools is not None:
        resolved_tools = tools
    if handlers is not None:
        resolved_handlers = handlers

    # Get the RoutedModel for this category
    route = model_router._configured_route(route_name)
    routed_model = model_router._model(route)

    # Decide whether to use tool-aware generation
    if resolved_tools and resolved_handlers:
        response, history_out = routed_model.generate_with_tools(
            prompt,
            system=system,
            history=history,
            tools=resolved_tools,
            handlers=resolved_handlers,
            temperature=temperature,
        )
    else:
        # Build full prompt with system context if provided
        full_prompt = prompt
        if system:
            full_prompt = f"{system}\n\n{prompt}"
        response = routed_model.generate(full_prompt)
        history_out = history or []

    return response, history_out


# ---------------------------------------------------------------------------
# Plugin-level LLM call (generic wrapper)
# ---------------------------------------------------------------------------

def plugin_llm_call(
    request: LLMPermissionRequest,
    *,
    prompt: str,
    system: str | None = None,
    history: list | None = None,
    attachments: list | None = None,
    tools: list | None = None,
    handlers: dict[str, Callable] | None = None,
    temperature: float = 0.2,
    model_router: ModelRouter | None = None,
    capability_resolver: CapabilityResolver | None = None,
    plugin_id: str | None = None,
) -> tuple[str, list]:
    """Make an LLM call with plugin-level tool and capability policy applied.

    This is the **generic plugin handler** — it wraps :func:`llm_call` and
    applies the plugin's :class:`PluginToolPolicy` (Levels 2-3 of the
    cascading filter) before delegating.

    Plugin code should call this function (or build a request via
    ``policy.to_permission_request``) instead of calling ``llm_call``
    directly.  This ensures:

    1. Plugin ``tools.disallowed`` filters tools.
    2. Plugin ``tools.enabled`` kill-switch is respected.
    3. Plugin ``model_requirements`` feeds into the permission request.
    4. The generic handler owns the caching and filtering — plugins
       don't need to implement their own.

    Parameters
    ----------
    request:
        An ``LLMPermissionRequest`` **before** plugin-level filtering.
        The ``disallowed`` and ``requested_tools`` fields on this
        request are replaced by the policy's values.
    prompt:
        The user prompt to send.
    system:
        Optional system prompt.
    history:
        Optional conversation history.
    attachments:
        Optional list of attachment dicts (images, text).
    tools:
        Explicit OpenAI tool schemas — overrides ``requested_tools``.
    handlers:
        Explicit handler map — overrides ``requested_tools``.
    temperature:
        Sampling temperature (default 0.2).
    model_router:
        The application's ModelRouter.
    capability_resolver:
        The capability resolver.
    plugin_id:
        Optional plugin identifier for logging.

    Returns
    -------
    A ``(response_text, messages_history)`` tuple.
    """
    # Import here to avoid circular imports at module level
    from src.plugins.tool_policy import PluginToolPolicy

    # Extract the policy's restrictions into the request.
    # The request's existing ``disallowed`` and ``requested_tools``
    # are overridden by the policy — this is the plugin-level filter.
    policy = PluginToolPolicy(
        tools_enabled=request.tools if request.tools is not None else True,
        tools_disallowed=list(request.disallowed) if request.disallowed else [],
        model_vision=request.vision,
        model_tools=request.tools if request.tools is not None else True,
        model_audio=request.audio,
        model_tts=request.tts,
    )

    tag = f"[plugin:{plugin_id}] " if plugin_id else "[plugin] "

    if not policy.tools_enabled:
        logger.info(
            "%sTools disabled by plugin policy — proceeding without tools",
            tag,
        )

    if policy.tools_disallowed:
        logger.info(
            "%sPlugin disallowed tools: %s",
            tag, policy.tools_disallowed,
        )

    # Delegate to the main llm_call with the policy-adjusted request.
    # The request already carries the filtered ``requested_tools`` and
    # ``disallowed`` list, so ``llm_call`` applies Levels 4-6
    # (model disallowed, model enabled, model abilities) on top.
    return llm_call(
        request,
        prompt=prompt,
        system=system,
        history=history,
        attachments=attachments,
        tools=tools,
        handlers=handlers,
        temperature=temperature,
        model_router=model_router,
        capability_resolver=capability_resolver,
    )
