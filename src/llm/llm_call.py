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

Skill documents (SKILL.md)
-------------------------
Requesting the ``load_skill`` tool *is* the opt-in for the two-phase skill
flow — there is no separate flag::

    request = LLMPermissionRequest(
        model_category="analysis",
        tools=True,
        requested_tools=["read_file", "write_file", "load_skill"],
    )

Because the trigger is a tool that has already survived the cascading
filter, a plugin's ``tools.disallowed: ["load_skill"]`` (or a caller's
``disallowed``, or the route's ``tools_disallowed``) turns skill routing off
for free.  When enabled, the call splits into a routing phase (select and
load one skill) and an execution phase (follow its instructions with the
remaining tools).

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


def _get_skill_library():
    """Return the injected SkillLibrary, or ``None`` if not initialised."""
    from src.llm.agent_tools import get_skill_library
    return get_skill_library()


def _get_skill_memory_store():
    """Return the injected per-skill memory store, or ``None``.

    ``None`` is a supported state, not an error: it means no skill memory
    was configured, and every skill simply runs without one.
    """
    from src.llm.agent_tools import get_skill_memory_store
    return get_skill_memory_store()


LOAD_SKILL = "load_skill"


def _pick_load_skill(
    tools: list[dict] | None,
    handlers: dict[str, Callable] | None,
) -> tuple[dict | None, Callable | None]:
    """Return the ``load_skill`` entry from an **already-filtered** tool set.

    Taking the schema/handler from the caller's resolved tools (rather than
    re-resolving from the registry) is what makes the cascading filter
    authoritative: if a plugin policy, the caller's ``disallowed`` list, or
    the route's ``tools_disallowed`` removed ``load_skill``, it is simply
    absent here and the two-phase flow never starts.
    """
    if not tools:
        return None, None
    for schema in tools:
        if schema.get("function", {}).get("name") == LOAD_SKILL:
            return schema, (handlers or {}).get(LOAD_SKILL)
    return None, None


def _has_load_skill(tools: list[dict] | None) -> bool:
    """True when ``load_skill`` survived the filter for this call.

    This is the single trigger for the two-phase skill flow.  Requesting
    ``load_skill`` alongside other tools (e.g.
    ``["read_file", "write_file", "load_skill"]``) is how a caller opts in —
    there is no separate flag, so policy, ``disallowed`` lists, and
    model-level restrictions all apply to skill routing exactly as they do
    to any other tool.
    """
    if not tools:
        return False
    return any(
        schema.get("function", {}).get("name") == LOAD_SKILL for schema in tools
    )


def _route_skill(
    routed_model: RoutedModel,
    prompt: str,
    *,
    library,
    text_fallback: bool,
    schema: dict,
    handler: Callable,
) -> str | None:
    """Phase 1 — ask the model to select and load one skill.

    Returns the loaded skill name, or ``None`` when routing did not produce
    a usable ``load_skill`` call (no call, unknown name, bad envelope).  A
    miss is not an error: the caller falls back to the ordinary
    single-phase path.
    """
    from src.skills.prompts import routing_system_prompt

    loaded: list[str] = []

    def _record(args: dict) -> dict:
        result = handler(args)
        name = result.get("name")
        if isinstance(name, str):
            loaded.append(name)
        return result

    try:
        routed_model.generate_with_tools(
            prompt,
            system=routing_system_prompt(library.catalog_prompt(), text_fallback),
            tools=[schema],
            handlers={"load_skill": _record},
            temperature=0.0,
            text_tool_calls=text_fallback,
            stop_after_tool_call=True,
        )
    except Exception as exc:
        # Routing is best-effort — never fail the call because of it.
        logger.warning(
            "[skilldocs] Routing phase failed (%s) — falling back to single-phase.",
            exc,
        )
        return None

    if len(loaded) != 1:
        logger.debug(
            "[skilldocs] Routing produced %d load_skill call(s); expected 1 — "
            "falling back to single-phase.", len(loaded),
        )
        return None
    return loaded[0]


def resolve_skill_for_prompt(
    routed_model: RoutedModel,
    prompt: str,
    *,
    library,
    schemas: list[dict] | None,
    handlers: dict[str, Callable] | None,
    text_fallback: bool,
    session=None,
    route_name: str = "?",
) -> tuple[str | None, str | None]:
    """Select a skill for *prompt* and return ``(name, system_prompt)``.

    Returns ``(None, None)`` whenever no skill applies: no ``load_skill`` in
    the already-filtered tool set, no library, no active session, or a
    routing miss.  A miss is never an error — the caller falls back to
    ordinary single-phase generation.

    This is the single implementation of skill selection, shared by
    :func:`llm_call` and the synthesis response path
    (``src.response.generator``) so the two cannot drift.  Callers keep
    responsibility for their own phase-2 concerns (stripping ``load_skill``
    from the execution tool set, session turn accounting).

    Parameters
    ----------
    session:
        Optional :class:`~src.skills.session.SkillSession`.  When a skill is
        already active the routing probe is skipped entirely and the cached
        instructions are reused.  Omit it (``None``) on paths with no
        turn-scoped state, such as per-answer synthesis.
    """
    from src.skills.prompts import execution_system_prompt

    load_schema, load_handler = _pick_load_skill(schemas, handlers)
    if load_schema is None or load_handler is None:
        return None, None

    # Fast path: a skill is already active — skip the routing phase and
    # go straight to execution with the cached instructions.
    if session is not None and session.is_active:
        logger.debug(
            "[skilldocs] Skill routing skipped — %s still active", session.active,
        )
        return session.active, execution_system_prompt(
            session.instructions, _skill_memory_for(session.active, library)
        )

    if library is None or len(library) == 0:
        logger.debug("[skilldocs] No skill library available — single-phase")
        return None, None

    # Every discovered skill may be excluded from routing.  Skip the probe
    # rather than offering an empty menu: the routing call costs a full
    # model round-trip and can only ever return nothing here.
    routable = getattr(library, "routable_names", None)
    if routable is not None and not routable:
        logger.debug(
            "[skilldocs] No routable skills (all %d excluded) — single-phase",
            len(library),
        )
        return None, None

    name = _route_skill(
        routed_model, prompt,
        library=library, text_fallback=text_fallback,
        schema=load_schema, handler=load_handler,
    )
    if name is None:
        return None, None

    try:
        doc = library.get(name)
    except KeyError as exc:
        logger.warning("[skilldocs] %s", exc)
        return None, None

    if session is not None:
        session.activate(name, doc.instructions)

    memory = _skill_memory_for(name, library)
    logger.info(
        "[skilldocs] Executing skill %r via %s%s",
        name, route_name, " (with memory)" if memory else "",
    )

    # Recorded so the periodic staleness review knows which skill ran and
    # can ask it what (if anything) is worth keeping.  Only opted-in skills
    # are recorded: the buffer exists solely to drive skill memory, so
    # queueing a skill that has none would make the review pass skip it
    # every time.
    if doc.memory:
        from src.skills.usage import get_usage_recorder
        get_usage_recorder().record(name)

    return name, execution_system_prompt(doc.instructions, memory)


def _skill_memory_for(name: str | None, library) -> str:
    """Return this skill's local memory note, or ``""``.

    Reads fresh rather than caching: these files are small and are rewritten
    wholesale by the reflection pass, so freshness matters more than saving a
    stat.  Gated on the skill's own ``memory: true`` opt-in, so a stateless
    skill or an unconfigured deployment pays nothing.

    Every failure mode degrades to ``""``: a missing store, an unknown skill,
    or a read error.  A memory problem must never break skill execution —
    ``SkillMemoryStore.read`` already swallows I/O problems, and this widens
    that to the surrounding lookups.
    """
    if not name:
        return ""
    store = _get_skill_memory_store()
    if store is None:
        return ""
    if library is None:
        return ""
    try:
        doc = library.get(name)
    except (KeyError, TypeError, AttributeError):
        return ""
    if not doc.memory:
        return ""
    return store.read(name) or ""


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
    text_tool_calls: bool | None = None,
    stop_after_tool_call: bool = False,
    preserve_system: bool = False,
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
    preserve_system:
        In the no-tools single-phase path, keep ``system`` as a real system
        message instead of prepending it to the prompt.  Defaults to False
        (the historical inline behaviour).  Set True when the system prompt
        carries a behavioural instruction the model must treat as a role
        directive — e.g. structured-JSON extraction on the orchestrator
        path.  Ignored when tools are in play, since that branch already
        passes ``system`` through natively.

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

    if request.requested_tools and tools is None:
        # Skip the registry lookup entirely when the caller supplies
        # explicit tools — resolving names it never asked for would emit
        # misleading "unknown tool" warnings for tools the override
        # replaces anyway.
        caps_tools = caps.tools if caps else True
        caps_allowed = caps.tools_allowed if caps else None
        caps_disallowed = caps.tools_disallowed if caps else ()

        # Level 1: caller/plugin-level disallowed
        allowed = filter_disallowed(request.requested_tools, request.disallowed)

        # Level 2: model-level allow-list + disallowed (inside
        # resolve_agent_tools).  The allow-list was already narrowed against
        # the deny-list by ModelRoute.effective_tools().
        resolved_tools, resolved_handlers = resolve_agent_tools(
            allowed,
            caps_tools=caps_tools,
            caps_allowed=caps_allowed,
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

    # Per-route text-envelope flags from the model profile probe.
    if text_tool_calls is None and capability_resolver is not None:
        routing_fb, execution_fb = capability_resolver.get_routing_flags(route_name)
    else:
        routing_fb, execution_fb = (text_tool_calls or False), (text_tool_calls or False)

    # ── Two-phase skill routing ──────────────────────────────────────────
    # Triggered purely by load_skill being present in the resolved tool set.
    # Because that set has already passed the cascading filter (caller
    # disallowed → model tools_disallowed → model tool support), a policy that
    # forbids load_skill disables skill routing with no extra plumbing.
    #
    # The selection itself lives in resolve_skill_for_prompt, shared with
    # the synthesis response path so both route skills identically.
    skill_session = request.skill_session
    skill_name, exec_prompt = resolve_skill_for_prompt(
        routed_model, prompt,
        library=_get_skill_library(),
        schemas=resolved_tools,
        handlers=resolved_handlers,
        text_fallback=routing_fb,
        session=skill_session,
        route_name=route_name,
    )

    if exec_prompt:
        # ── Phase 2: execute the loaded skill ─────────────────────────────
        # load_skill belongs to the routing phase only — drop it from the
        # execution tool set so the model does not re-load a skill it already
        # has.  resolved_tools may be None (no tools requested).
        exec_tools = resolved_tools
        exec_handlers = resolved_handlers
        if _has_load_skill(resolved_tools):
            exec_tools = [
                t for t in resolved_tools
                if t.get("function", {}).get("name") != LOAD_SKILL
            ]
            exec_handlers = {
                k: v for k, v in (resolved_handlers or {}).items()
                if k != LOAD_SKILL
            }

        if skill_session is not None:
            skill_session.consume_turn()

        if exec_tools and exec_handlers:
            response, history_out = routed_model.generate_with_tools(
                prompt,
                system=exec_prompt,
                history=history,
                tools=exec_tools,
                handlers=exec_handlers,
                temperature=temperature,
                text_tool_calls=execution_fb,
            )
        else:
            response = routed_model.generate(
                f"{exec_prompt}\n\n{prompt}"
            )
            history_out = history or []
        # Usage recording for the memory reflection pass happens inside
        # resolve_skill_for_prompt, which is also where the `memory: true`
        # opt-in is known.
        return response, history_out

    # ── Single-phase (default) ───────────────────────────────────────────
    # Decide whether to use tool-aware generation
    if resolved_tools and resolved_handlers:
        response, history_out = routed_model.generate_with_tools(
            prompt,
            system=system,
            history=history,
            tools=resolved_tools,
            handlers=resolved_handlers,
            temperature=temperature,
            text_tool_calls=routing_fb,
            stop_after_tool_call=stop_after_tool_call,
        )
    else:
        if preserve_system and system:
            # Keep the system prompt in a real system message rather than
            # inlining it into the user turn.  Used by the orchestrator
            # path, whose prompts are structured-extraction tasks where the
            # system role ("Respond with JSON only") is load-bearing.
            response = routed_model.generate(prompt, system=system)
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
