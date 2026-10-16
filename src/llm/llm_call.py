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
        model_category="synthesis",
        tools=True,
        requested_tools=["calculate", "convert_units"],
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
        model_category="synthesis",
        tools=True,
        requested_tools=["calculate", "load_skill"],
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
from pathlib import Path
from typing import Any, Callable

from src.llm.agent_tools import list_available_tools, resolve_agent_tools
from src.llm.capability_resolver import CapabilityResolver
from src.llm.modality import LLMPermissionRequest, ModelCapabilities, ModelRoute
from src.llm.model_router import ModelRouter, RoutedModel
from src.llm.rights import RightsRequest, resolve_rights
from src.llm.usage import usage_kwargs_for as _usage_kwargs
from src.llm.llm_trace import trace_call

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
    usage_scope: str = "",
) -> str | None:
    """Phase 1 — ask the model to select and load one skill.

    Returns the loaded skill name, or ``None`` when routing did not produce
    a usable ``load_skill`` call (no call, unknown name, bad envelope).  A
    miss is not an error: the caller falls back to the ordinary
    single-phase path.

    ``usage_scope`` attributes the probe's tokens to the calling workflow
    instance.  The probe is a full provider round-trip that happens before
    any answer is produced, so leaving it unattributed would make a
    turn's cost quietly under-report by one call.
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
            # The routing probe is a real provider call that costs real
            # tokens, and is easy to forget when auditing a turn's spend.
            **_usage_kwargs(
                routed_model.generate_with_tools,
                usage_scope=usage_scope,
                usage_label="skill-routing-probe",
            ),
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
    usage_scope: str = "",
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
        usage_scope=usage_scope,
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


def _with_capability_notice(response: str, notice: str) -> str:
    """Prefix the reply with the capability limitation, if there was one.

    Deliberately does not touch an empty response: a failed call already
    returns empty, and adding prose to it would disguise the failure as
    an answer.
    """
    if not notice or not response:
        return response
    return f"{notice}\n\n{response}"


def _proven_absences(
    request: LLMPermissionRequest,
    caps: ModelCapabilities | None,
) -> dict[str, bool]:
    """Capabilities this request needs that the model *provably* lacks.

    Only ``False`` counts.  ``None`` (never probed) and "no resolved
    capabilities at all" both mean we do not know, and neither may move a
    request to a different model.
    """
    if caps is None:
        return {}
    return {
        capability: True
        for wanted, capability in (
            (request.vision, "vision"),
            (request.tools, "tools"),
            (request.audio, "audio"),
            (request.tts, "tts"),
        )
        if wanted and caps.supports(capability) is False
    }


def _route_name_for(model_router, route: ModelRoute) -> str | None:
    """Name the configured route that uses ``route``, if any.

    Capabilities are cached per route *name*, so substituting a model
    whose name we cannot recover would leave us reading the original
    model's cached profile — reporting the problem we just fixed.
    """
    for name, configured in model_router.config.model_routes.items():
        if (configured.provider, configured.model) == (route.provider, route.model):
            return name
    return None


def _check_capabilities(
    request: LLMPermissionRequest,
    caps: ModelCapabilities | None,
    route_name: str,
) -> list[str]:
    """Report capability mismatches.  Does NOT raise.

    Returns a list of human-readable problems so the caller can surface
    them to the user rather than only writing a log line the user never
    sees.  The old behaviour logged ERROR and continued, which meant a
    tool-less model produced a confidently tool-less answer behind a
    single log entry.

    Unknown is reported separately from absent (Phase 4.4).  "The probe
    could not reach this model" and "this model cannot do that" call for
    different responses: the first is a configuration problem, the
    second is a real limitation worth substituting around.
    """
    if caps is None:
        message = (
            f"route '{route_name}' has no resolved capabilities — cannot "
            f"validate this request"
        )
        logger.warning("[%s] %s. Continuing.", route_name, message)
        return [message]

    mismatches: list[str] = []
    unknown: list[str] = []

    for wanted, capability in (
        (request.vision, "vision"),
        (request.tools, "tools"),
        (request.audio, "audio"),
        (request.tts, "tts"),
    ):
        if not wanted:
            continue
        state = caps.supports(capability)
        if state is None:
            unknown.append(capability)
        elif state is False:
            mismatches.append(
                f"requires {capability} but {caps.provider}/{caps.model} "
                f"does not support it"
            )

    problems = list(mismatches)
    if unknown:
        problems.append(
            f"requires {', '.join(unknown)} but the capability probe for "
            f"{caps.provider}/{caps.model} never reported on it — treated "
            f"as unavailable, which may be wrong"
        )
        logger.warning(
            "[%s] Capability probe incomplete for %s/%s: unknown %s",
            route_name, caps.provider, caps.model, ", ".join(unknown),
        )

    if problems:
        logger.error(
            "[%s] Capability problems (continuing anyway): %s",
            route_name, "; ".join(problems),
        )
    return problems


#: Keys a chat-completions message may carry.  Everything else in a history
#: entry is CoraCortex bookkeeping and is stripped here — this is the single
#: choke point every history passes through, and an unrecognised key is a 400
#: from the API, not a warning.
_HISTORY_API_KEYS = frozenset({
    "role", "content", "tool_calls", "tool_call_id", "name",
})


def _model_key(route) -> str:
    """``"provider/model"`` for a route — the identity reconciliation uses.

    Matches the format the store records, so a stored model column and a
    live route compare equal.  Empty on a malformed route rather than
    raising: an unusable key must not block the call.
    """
    provider = getattr(route, "provider", "") or ""
    model = getattr(route, "model", "") or ""
    return f"{provider}/{model}" if provider and model else ""


def _attachments_have_images(attachments: list | None) -> bool:
    """Detect image inputs without treating ordinary document attachments as images."""
    image_suffixes = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff"}
    for attachment in attachments or []:
        if isinstance(attachment, dict):
            if attachment.get("image") or attachment.get("image_url"):
                return True
            media_type = str(
                attachment.get("mime_type")
                or attachment.get("content_type")
                or attachment.get("media_type")
                or ""
            ).lower()
            kind = str(attachment.get("type") or "").lower()
            if media_type.startswith("image/") or kind in {"image", "image_url"}:
                return True
            name = str(attachment.get("filename") or attachment.get("name") or "")
        else:
            name = str(attachment)
        if Path(name).suffix.lower() in image_suffixes:
            return True
    return False


def _trace_done(trace: dict, response: str, model_key: str,
                tools: list | None = None) -> None:
    """Hand the reply to an open :func:`trace_call` block.

    Called at each ``return`` of :func:`llm_call` rather than wrapping the
    body, because the context manager has to survive the many early exits and
    the two-phase branch.  A falsy ``trace`` means tracing is off, and a
    silent tracer must never break a real call.
    """
    if trace is None:
        return
    trace["response"] = response
    trace["model"] = model_key
    if tools:
        trace["tools"] = tools


def _prepare_history(history: list | None, model: str | None) -> list | None:
    """Strip private keys and reconcile tool turns across a model switch.

    Two jobs, both only possible here:

    * **Stripping.**  History carries ``_model`` bookkeeping that the API
      would reject outright.
    * **Reconciling.**  This is the one place that knows which model is about
      to answer, which is exactly what a switch is defined against.  Tool
      turns the *incoming* model produced itself are still interpretable and
      are kept; turns from a different model are not.

    The rules are the store's, applied here because the store cannot see the
    incoming model.  Keeping them in one implementation matters: two copies
    of "what counts as a switch" would drift, and the drift would only show
    up as a protocol error at some provider.
    """
    if not history:
        return history

    prepared = [
        {k: v for k, v in entry.items() if k in _HISTORY_API_KEYS}
        for entry in history
        if isinstance(entry, dict)
    ]
    if len(prepared) != len(history):
        logger.warning(
            "[history] Dropped %d non-dict history entr(ies)", len(history) - len(prepared)
        )

    if not model:
        return prepared

    return _reconcile_tool_turns(prepared, history, model)


def _reconcile_tool_turns(
    prepared: list[dict],
    original: list,
    model: str,
) -> list[dict]:
    """Drop tool turns produced by a model other than *model*.

    Mirrors ``ConversationStore._reconcile``; kept separate so the history a
    caller hands to ``llm_call`` is governed the same way as history loaded
    from the store.
    """
    # Pair each cleaned entry with the model that produced it, so the two
    # lists stay aligned even if an entry was dropped as malformed.
    models = [
        entry.get("_model") if isinstance(entry, dict) else None
        for entry in original
    ][: len(prepared)]

    stale_ids: set[str] = set()
    for entry, produced_by in zip(prepared, models):
        if not produced_by or produced_by == model:
            continue
        if entry.get("role") == "tool":
            call_id = entry.get("tool_call_id")
            if call_id:
                stale_ids.add(call_id)
        for call in entry.get("tool_calls") or ():
            if isinstance(call, dict) and call.get("id"):
                stale_ids.add(call["id"])

    if not stale_ids:
        return prepared

    cleaned: list[dict] = []
    dropped = 0
    for entry in prepared:
        if entry.get("role") == "tool" and entry.get("tool_call_id") in stale_ids:
            dropped += 1
            continue
        calls = entry.get("tool_calls")
        if calls and any(
            isinstance(c, dict) and c.get("id") in stale_ids for c in calls
        ):
            # Keep the model's own words; drop only the call it cannot answer.
            entry = {k: v for k, v in entry.items() if k != "tool_calls"}
            dropped += 1
        cleaned.append(entry)

    logger.info(
        "[history] Model %s cannot interpret %d tool message(s) from an "
        "earlier model; stripped before sending.",
        model, dropped,
    )
    return cleaned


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
    step_kind: str | None = None,
    force: str | None = None,
    priority: str = "interactive",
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
    step_kind:
        ``"decision"`` (short structured output) or ``"final"`` (prose
        answer) — consumed by the plan-aware router's accept-lists when a
        routing plan exists (plan Phase 3).  ``None`` derives a per-profile
        default centrally (analysis=decision, synthesis=final).
    force:
        Pin the model for ingest/background calls: ``"home"`` skips
        accept-lists; a model id pins that model if installed.  Ingest
        call sites get this from ``INGEST_CALL_DEFAULTS``.
    priority:
        ``"interactive"`` (default) or ``"background"``.  Background
        calls never trigger prewarm hooks and are invisible to the
        turn's model accounting (spec §11 ingest contract).

    Returns
    -------
    A ``(response_text, messages_history)`` tuple.
    """
    if model_router is None:
        raise ValueError("model_router is required")

    route_name = request.model_category
    if route_name == "analysis" and (
        request.tools or request.requested_tools or tools or handlers
    ):
        raise ValueError(
            "The analysis profile does not allow tools; "
            "use synthesis for tool-enabled calls."
        )

    caps: ModelCapabilities | None = None

    # Resolve the model first.  Capability checking and the tool-rights
    # ceiling below both key off which model we actually got, and if a
    # substitution happens the *substituted* model's capabilities are the
    # ones that matter — checking the original would report a problem the
    # substitution already solved, and gating tools on the original's
    # allow-list would strip tools the replacement can legitimately run.
    route = model_router._configured_route(route_name)
    route_step_kind = step_kind
    if LOAD_SKILL in (request.requested_tools or []) or _has_load_skill(tools):
        route_step_kind = "decision"
    routed_model = model_router._model(
        route,
        profile=route_name,
        step_kind=route_step_kind,
        force=force,
        priority=priority,
        has_images=_attachments_have_images(attachments),
    )
    capability_notice = ""

    # Console trace of this call: the prompt on the way in, the head of the
    # reply and the elapsed time on the way out.  Opt in with CORA_TRACE_LLM=1.
    #
    # Opened here — after the model is resolved, before any branch — so the
    # model identity is known and every path below is covered.  The prompt
    # shown is the user prompt plus any system prompt that will be prepended
    # to it, which is how the model actually receives it.
    #
    # ⚠️ Opened with ``__enter__`` and closed by ``_trace_done`` at each
    # return, not with a ``with`` block, because this function has many exits
    # plus the two-phase branch.  A missing close leaves the "waiting…"
    # marker on screen forever — which is exactly the "was the process killed
    # mid-call?" signal, so a dangling marker is the intended failure mode.
    _trace = trace_call(
        label=route_name or "llm_call",
        model=_model_key(route),
        prompt=prompt,
        system=system,
    )
    t = _trace.__enter__()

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

    # Check capabilities, then try to make the mismatch go away (Phase 4.3).
    #
    # The ordering matters: an unknown capability must NOT trigger a
    # substitution.  "We never found out" is not "the model cannot", and
    # swapping models on a failed probe would mean an unreachable Ollama
    # silently reroutes every request.  Only a *proven* absence — or the
    # complete absence of resolved capabilities — justifies moving.
    if capability_resolver is not None:
        caps = capability_resolver.get(route_name)
        _check_capabilities(request, caps, route_name)
        # Only the proven-absence half justifies substituting; the unknown
        # half is a probe problem, logged above but not acted on.
        proven = _proven_absences(request, caps)
        if proven:
            substitute = model_router.find_route_for(
                provider=route.provider,
                exclude=(route.provider, route.model),   # the same-model trap
                needs=proven,
            )
            if substitute is not None:
                logger.warning(
                    "[%s] %s/%s cannot %s — substituting %s/%s",
                    route_name, route.provider, route.model,
                    ", ".join(sorted(proven)),
                    substitute.provider, substitute.model,
                )
                route = substitute
                routed_model = model_router._model(
                    route,
                    profile=_route_name_for(model_router, substitute) or route_name,
                    step_kind=route_step_kind,
                    force=force,
                    priority=priority,
                    has_images=_attachments_have_images(attachments),
                )
                # Re-read capabilities for the model we actually chose, and
                # recompute the gap.  Leaving ``proven`` pointing at the
                # original model would report a problem the substitution
                # just solved — telling the user their answer "may be
                # incomplete" when the whole point was that it isn't.
                caps = capability_resolver.get(
                    _route_name_for(model_router, substitute)
                ) or caps
                proven = _proven_absences(request, caps)
                _check_capabilities(request, caps, route_name)
            else:
                logger.error(
                    "[%s] No alternative on provider '%s' can %s",
                    route_name, route.provider, ", ".join(sorted(proven)),
                )
        if proven:
            # Phase 4.3: the user asked for something this stack provably
            # cannot do.  A log line nobody reads is not "loud" — say so in
            # the reply, ahead of whatever the model went on to say.
            #
            # Only proven absences reach the user.  An *unknown* capability
            # is deliberately kept to the log: it means the probe has not
            # run, which is a setup condition, not something the reader of
            # this reply can act on.  Telling a user "I could not fully use
            # the capability this needed" every turn, on a machine where
            # nothing has ever been probed, is noise that trains people to
            # ignore the notice that would have mattered.
            capability_notice = (
                "Note: this request needed a capability the selected model "
                f"does not have ({', '.join(sorted(proven))}), so the answer "
                f"below may be incomplete."
            )

    # History is prepared *after* the route is final, so reconciliation
    # compares against the model that will actually answer — including one
    # installed by substitution above.  Doing it earlier would reconcile
    # against a model we already decided not to use.
    history = _prepare_history(history, _model_key(route))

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
    # (route and routed_model were resolved near the top, before the
    # capability check, so that a substitution would be picked up by
    # everything downstream.)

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
            usage_scope=request.usage_scope,
        )

    if exec_prompt:
        execution_profile = _route_name_for(model_router, route) or route_name
        execution_model = model_router._model(
            route,
            profile=execution_profile,
            step_kind="final",
            force=force,
            priority=priority,
            has_images=_attachments_have_images(attachments),
        )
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
            response, history_out = execution_model.generate_with_tools(
                prompt,
                system=exec_prompt,
                history=history,
                tools=exec_tools,
                handlers=exec_handlers,
                temperature=temperature,
                text_tool_calls=execution_fb,
                time_awareness=_time_enabled,
                **_usage_kwargs(
                    execution_model.generate_with_tools,
                    usage_scope=request.usage_scope,
                    usage_label=request.usage_label or "skill-execution",
                ),
            )
        else:
            response = execution_model.generate(
                f"{exec_prompt}\n\n{prompt}",
                **_usage_kwargs(
                    execution_model.generate,
                    usage_scope=request.usage_scope,
                    usage_label=request.usage_label or "skill-execution",
                ),
            )
            history_out = history or []
        # Usage recording for the memory reflection pass happens inside
        # resolve_skill_for_prompt, which is also where the `memory: true`
        # opt-in is known.
        _trace_done(t, response, _model_key(route), resolved_tools)
        return _with_capability_notice(response, capability_notice), history_out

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
            **_usage_kwargs(
                routed_model.generate_with_tools,
                usage_scope=request.usage_scope,
                usage_label=request.usage_label or route_name or "llm_call",
            ),
        )
    else:
        if preserve_system and system:
            # Keep the system prompt in a real system message rather than
            # inlining it into the user turn.  Used by the orchestrator
            # path, whose prompts are structured-extraction tasks where the
            # system role ("Respond with JSON only") is load-bearing.
            response = routed_model.generate(
                prompt, system=system,
                **_usage_kwargs(
                    routed_model.generate,
                    usage_scope=request.usage_scope,
                    usage_label=request.usage_label or route_name or "llm_call",
                ),
            )
        else:
            # Concatenate with explicit role markers rather than a bare
            # join.  Providers on this path have no system role, and a bare
            # ``f"{system}\n\n{prompt}"`` gives the model no structural
            # signal about where instructions end and data begins — untrusted
            # retrieved content in ``prompt`` then reads as a continuation
            # of the system prompt.
            full_prompt = prompt
            if system:
                full_prompt = (
                    f"[SYSTEM]\n{system}\n[/SYSTEM]\n\n"
                    f"[USER]\n{prompt}\n[/USER]"
                )
            response = routed_model.generate(
                full_prompt,
                **_usage_kwargs(
                    routed_model.generate,
                    usage_scope=request.usage_scope,
                    usage_label=request.usage_label or route_name or "llm_call",
                ),
            )
        history_out = history or []

    _trace_done(t, response, _model_key(route), resolved_tools)
    return _with_capability_notice(response, capability_notice), history_out
