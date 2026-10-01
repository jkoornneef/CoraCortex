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

    # Plugin-level call — build the request from the plugin's policy, then
    # call llm_call directly.  The policy's `disallowed` / `requested_tools`
    # are carried ON the request, so llm_call applies them; there is no
    # separate plugin wrapper.
    from src.plugins.tool_policy import PluginToolPolicy

    policy = PluginToolPolicy(tools_enabled=True, tools_disallowed=["write_file"])
    request = policy.to_permission_request(
        model_category="vision",
        requested_tools=["read_file"],
    )
    result = llm_call(
        request,
        prompt="Describe this image",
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

Plugin-level policy is applied by carrying the plugin's
:class:`PluginToolPolicy` fields ON the request (see
``PluginToolPolicy.to_permission_request``) — the request *is* the
policy, so there is no separate wrapper and no second code path.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from src.llm.agent_tools import list_available_tools, resolve_agent_tools
from src.llm.capability_resolver import CapabilityResolver
from src.llm.modality import LLMPermissionRequest, ModelCapabilities, ModelRoute
from src.llm.model_router import ModelRouter, RoutedModel
from src.llm.rights import RightsRequest, resolve_rights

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
            # No _timing on the routing probe: the model only selects a
            # skill here, it never reads this result, so a timing block
            # would be pure noise.
            time_awareness=False,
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


def _stamp_time_header(
    prompt: str,
    time_state: Any = None,
    cfg: Any = None,
) -> tuple[str, Any]:
    """Prefix *prompt* with a ``[now: ...]`` header when time awareness is on.

    Returns ``(prompt, time_state)``.  Degrades to the prompt unchanged if
    anything is unavailable — a missing clock must never break an LLM call.

    ``time_state`` is the per-conversation :class:`TimeState`.  When
    present, the turn is begun (producing an elapsed value and turn number)
    and ended, so the next turn can report its gap.  When absent, the header
    carries ``now`` only and never fabricates a "since last turn" with no
    anchor.
    """
    try:
        if cfg is not None and not getattr(cfg, "enabled", True):
            return prompt, time_state
        from src.llm.time_awareness import stamp_prompt, get_timezone

        # The zone is resolved ONCE at startup (time_awareness.configure_timezone)
        # from config, then memory.json, then the machine.  Re-deriving it here
        # used to call resolve_local_tz() with no arguments, so the
        # memory_store override was unreachable and a user-set timezone never
        # reached the header.
        tz_name = get_timezone()

        since: float | None = None
        turn_no: int | None = None
        if time_state is not None:
            turn_no, since = time_state.begin_turn()

        stamped = stamp_prompt(
            prompt,
            tz_name=tz_name,
            since_last_s=since,
            turn_no=turn_no,
            stale_after_s=int(getattr(cfg, "stale_after_s", 15 * 60)),
        )
        if time_state is not None:
            time_state.end_turn()
        return stamped, time_state
    except Exception as exc:  # noqa: BLE001 — never break a call for a clock
        logger.warning("[time] header injection skipped (%s)", exc)
        return prompt, time_state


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
    skill_routing_done: bool = False,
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
    skill_routing_done:
        The caller already resolved a skill and folded the result into
        ``system``; skip this function's own two-phase routing.  Set by the
        synthesis path, which calls ``resolve_skill_for_prompt`` itself so
        it can append ``_SYNTHESIS_GROUNDING`` to the skill's prompt.  Leave
        False everywhere else — routing is on by default and is triggered
        by ``load_skill`` being present in the resolved tool set.

    Returns
    -------
    A ``(response_text, messages_history)`` tuple.
    """
    if model_router is None:
        raise ValueError("model_router is required")

    route_name = request.model_category
    caps: ModelCapabilities | None = None

    # ── Time awareness ───────────────────────────────────────────────
    # Prefix the user message with a [now: ...] header so the model has a
    # clock.  Done here — a single choke point before any branch — so every
    # path (single-phase, two-phase, orchestrator) is stamped identically.
    # The header goes on the USER message, never the system prompt: a
    # system prompt that changes each turn goes stale and defeats prompt
    # caching.  See src/llm/time_awareness.py.
    prompt, _time_state_used = _stamp_time_header(
        prompt, request.time_state, request.time_awareness
    )
    # Whether time awareness is active, so tool results carry a _timing
    # block.  Resolved the same way as the header so the two can never
    # disagree (a disabled header means disabled tool timing).
    _time_enabled = (
        request.time_awareness is None
        or bool(getattr(request.time_awareness, "enabled", True))
    )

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

        # The single authority for what may be offered.  ``needs`` is the
        # caller's declared set, which acts as a hard ceiling: config can
        # remove a tool but never introduce one the code never asked for.
        # This replaces the ad-hoc filter_disallowed() + resolve_agent_tools()
        # pairing, which could disagree about wildcard and empty-list
        # semantics depending on which layer you asked.
        rights = resolve_rights(RightsRequest(
            needs=request.requested_tools,
            grants=caps_allowed,
            denies=tuple(caps_disallowed) + tuple(request.disallowed or ()),
            caps_allowed=None,          # already folded into grants above
            caps_tools=caps_tools,
            available=list_available_tools(),
        ))
        if rights.degraded:
            # Already logged per-tool inside resolve_rights; this line makes
            # the degradation attributable to this call.
            logger.info(
                "Tool rights reduced for %s: %d of %d requested",
                route_name, len(rights.effective), len(request.requested_tools),
            )

        allowed = list(rights.effective)

        # resolve_agent_tools turns names into schemas + handlers.  The
        # allow-list has already been applied by resolve_rights above.
        resolved_tools, resolved_handlers = resolve_agent_tools(
            allowed,
            caps_tools=True,             # already checked by resolve_rights
            caps_allowed=None,
            caps_disallowed=(),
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
    if skill_routing_done:
        # The caller already ran resolve_skill_for_prompt and folded the
        # result into ``system``. Running it again here would overwrite that
        # system prompt with a second, grounding-unaware one — which is how
        # citations were being dropped from every skill-routed answer.
        skill_name, exec_prompt = None, None
    else:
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
                time_awareness=_time_enabled,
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
    # Decide whether to use tool-aware generation.
    # ``execution_fb``, not ``routing_fb``: the two-phase branch above uses
    # the routing flag for skill *selection* and the execution flag for
    # running the skill's tools.  A model can route natively yet need the
    # text envelope to execute (that is exactly what the probe records as
    # two separate flags), so the single-phase path — where the model is
    # executing tool calls, not choosing a skill — must use the execution
    # flag.  Passing routing_fb here silently disabled tool calling for any
    # model in that combination.
    if resolved_tools and resolved_handlers:
        response, history_out = routed_model.generate_with_tools(
            prompt,
            system=system,
            history=history,
            tools=resolved_tools,
            handlers=resolved_handlers,
            temperature=temperature,
            text_tool_calls=execution_fb,
            stop_after_tool_call=stop_after_tool_call,
            time_awareness=_time_enabled,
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
