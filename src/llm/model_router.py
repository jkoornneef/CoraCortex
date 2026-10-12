# src/llm/model_router.py

from __future__ import annotations

from dataclasses import dataclass, field, replace
import logging
from typing import Any, Callable, Mapping

from src.config import AppConfig, TaskCategory
from src.llm.modality import ExecutionPlan, InputModality, InteractionMode, ModelRoute, ProcessingTier

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RoutedModel:
    """Lazy adapter around the repository's existing ChatAgent."""

    provider: str
    model: str
    provider_configs: tuple = ()  # serialized dict of provider configs
    resource_lock: object = None  # injected ResourceLock instance
    # Plan-pinned per-request options (num_ctx / think / keep_alive) from
    # Resolution.options (plan Phase 4).  Empty = unpinned = today's
    # behavior (REQ-001).  ChatAgent decides the transport per option.
    options: Mapping[str, Any] = field(default_factory=dict)
    on_complete: Callable[[], None] | None = None

    def _notify_complete(self) -> None:
        if self.on_complete is not None:
            try:
                self.on_complete()
            except Exception:  # noqa: BLE001 — lifecycle hooks are advisory
                logger.debug("[model_router] completion hook failed", exc_info=True)

    def generate(self, prompt: str, system: str | None = None,
                 *, usage_scope: str = "", usage_label: str = "") -> str:
        from src.llm.llmrequest import ChatAgent

        configs = self.provider_configs[0] if self.provider_configs else None

        # Use resource lock if available — serialises LLM access
        lock = self.resource_lock
        if lock is not None and getattr(lock, "config", None) and lock.config.enabled:
            if not lock.acquire(task_id=f"model:{self.provider}/{self.model}", timeout=600):
                raise TimeoutError("Timed out waiting for LLM resource")
            try:
                agent = ChatAgent(
                    provider=self.provider,
                    model=self.model,
                    provider_configs=configs,
                    options=self.options or None,
                )
                response, _ = agent.run(prompt, system=system,
                                        usage_scope=usage_scope,
                                        usage_label=usage_label)
            finally:
                lock.release(task_id=f"model:{self.provider}/{self.model}")
            self._notify_complete()
            return response
        else:
            agent = ChatAgent(
                provider=self.provider,
                model=self.model,
                provider_configs=configs,
                options=self.options or None,
            )
            response, _ = agent.run(prompt, system=system,
                                    usage_scope=usage_scope,
                                    usage_label=usage_label)
        self._notify_complete()
        return response

    def generate_with_tools(
        self,
        prompt: str,
        *,
        system: str | None = None,
        history: list | None = None,
        tools: list | None = None,
        handlers: dict[str, Callable] | None = None,
        temperature: float = 0.2,
        text_tool_calls: bool = False,
        stop_after_tool_call: bool = False,
        time_awareness: bool = True,
        usage_scope: str = "",
        usage_label: str = "",
    ) -> tuple[str, list]:
        """Tool-aware generation that delegates to ChatAgent.run().

        Unlike :meth:`generate`, this method passes ``tools`` and
        ``handlers`` through to the LLM so it can issue function calls
        during response generation.

        ``text_tool_calls`` enables parsing a strict JSON tool envelope
        from plain text (for models without native tool calling), and
        ``stop_after_tool_call`` returns immediately after the first tool
        call — both default to off, so existing callers are unaffected.

        ``usage_scope`` / ``usage_label`` attribute this turn's token
        spend to a workflow instance (see :mod:`src.llm.usage`).

        Returns
        -------
        A ``(response_text, messages_history)`` tuple.
        """
        from src.llm.llmrequest import ChatAgent

        configs = self.provider_configs[0] if self.provider_configs else None

        lock = self.resource_lock
        if lock is not None and getattr(lock, "config", None) and lock.config.enabled:
            if not lock.acquire(task_id=f"model:{self.provider}/{self.model}", timeout=600):
                raise TimeoutError("Timed out waiting for LLM resource")
            try:
                agent = ChatAgent(
                    provider=self.provider,
                    model=self.model,
                    provider_configs=configs,
                    options=self.options or None,
                )
                result = agent.run(
                    prompt,
                    system=system,
                    history=history,
                    tools=tools,
                    handlers=handlers,
                    temperature=temperature,
                    text_tool_calls=text_tool_calls,
                    stop_after_tool_call=stop_after_tool_call,
                    time_awareness=time_awareness,
                    usage_scope=usage_scope,
                    usage_label=usage_label,
                )
            finally:
                lock.release(task_id=f"model:{self.provider}/{self.model}")
            self._notify_complete()
            return result
        else:
            agent = ChatAgent(
                provider=self.provider,
                model=self.model,
                provider_configs=configs,
                options=self.options or None,
            )
            result = agent.run(
                prompt,
                system=system,
                history=history,
                tools=tools,
                handlers=handlers,
                temperature=temperature,
                text_tool_calls=text_tool_calls,
                stop_after_tool_call=stop_after_tool_call,
                time_awareness=time_awareness,
                usage_scope=usage_scope,
                usage_label=usage_label,
            )
            self._notify_complete()
            return result

class ModelRouter:
    """Route tasks to appropriate model/provider"""
    
    def __init__(self, config: AppConfig, model_factory=None, fake_models: dict[tuple[str, str], object] | None = None):
        self.config = config
        self.model_factory = model_factory
        self.fake_models = fake_models or {}
        # Store provider configs for passing through to ChatAgent
        self._provider_configs = config.providers if config.providers else None
        # LLM resource lock (injected by main.py)
        self._resource_lock = None
        # Capability resolver (injected by main.py). Absent means
        # selection cannot be capability-aware; it falls back to the
        # first route on the provider rather than refusing to select.
        self._capability_resolver = None
        # Plan-aware resolver (src/llm/model_routing; plan Phase 3). Absent
        # = legacy resolution, byte-identical to today (REQ-001).  Wired by
        # main.py via set_optimal_router() once a plan may exist.
        self._optimal_router = None

    def set_resource_lock(self, lock) -> None:
        """Inject the LLM resource lock for serialised access."""
        self._resource_lock = lock

    def set_capability_resolver(self, resolver) -> None:
        """Inject the capability resolver for model capability lookups."""
        self._capability_resolver = resolver

    def set_optimal_router(self, router) -> None:
        """Inject the plan-aware resolver (src/llm/model_routing).

        Without it — and without a plan on disk — resolution is exactly
        the legacy binding lookup (plan D-001, REQ-001).
        """
        self._optimal_router = router

    def _unique_profile_name(self, route: ModelRoute) -> str | None:
        """The profile *name* a route maps to, when exactly one matches.

        Resolution is keyed by profile (homes, accept-lists and step
        kinds are per-profile), but some callers hand us only a route
        (e.g. ``ResponseGenerator._synthesis_model``).  A reverse lookup
        is safe only when unambiguous — two profiles sharing one binding
        would otherwise resolve against the wrong plan entry.  Ambiguous
        or missing → None → legacy path (conservative, REQ-001).
        """
        matches = [
            name for name, candidate in self.config.model_routes.items()
            if candidate == route
        ]
        return matches[0] if len(matches) == 1 else None
    
    def get_model(self, task: TaskCategory):
        """Get model for task"""
        task_name = task.value if isinstance(task, TaskCategory) else str(task)
        route_name = "analysis" if task_name == TaskCategory.INTENT_DETECTION.value else "synthesis"
        if task_name == TaskCategory.OCR.value:
            route_name = "vision"
        return self._model(self._configured_route(route_name))

    def _configured_route(self, name: str) -> ModelRoute:
        """Return the configured route for profile *name*.

        Raises on an unknown profile.  This used to fall back to an env-var
        default (``CORA_MODEL_PROVIDER``/``CORA_MODEL``, ultimately
        ``ollama/llama3.1``), which was the most PERMISSIVE configuration that
        exists rather than a safe one:

        * an unresolved profile is never registered with the capability
          resolver, so ``resolver.get(name)`` returns ``None``;
        * ``llm_call`` then reads ``caps_tools = True`` and ``grants = None``;
        * and ``resolve_rights`` treats ``grants is None`` as "no allow-list"
          with ``needs is None`` as "the whole registry is the pool".

        So a typo — or a profile that used to exist and was deleted — silently
        received the ENTIRE toolset instead of the tools its config declared.
        The failure was invisible and it failed open, which is why removing the
        ``tools`` profile went unnoticed.  A missing profile is a configuration
        error; say so.

        ``from_file`` warns about the other direction (a ``models:`` block with
        no registered profile), so a typo is reported on both sides.
        """
        route = self.config.model_routes.get(name)
        if route:
            return route
        known = ", ".join(sorted(self.config.model_routes))
        raise KeyError(
            f"Unknown model profile {name!r}. Configured profiles: {known}. "
            "Add the block under `models:` in config/app.yaml AND register the "
            "name in the model_routes dict in src/config.py."
        )

    # -- Capability-aware selection (Phase 4) -----------------------------
    def find_route_for(
        self,
        *,
        provider: str | None = None,
        exclude: tuple[str, str] | None = None,
        needs: dict[str, bool] | None = None,
        needs_vision: bool = False,
        needs_tools: bool = False,
        needs_audio: bool = False,
        needs_tts: bool = False,
    ) -> ModelRoute | None:
        """Find a route whose capabilities satisfy the request.

        Walks ``app.yaml:models`` in declaration order, considering only
        routes on *provider*, and returns the first that satisfies every
        requirement.  ``None`` means nothing on that provider can do it.

        ``exclude`` is a ``(provider, model)`` pair to skip.  It exists
        because of a verified trap in the real config: ``analysis`` and
        ``tools`` are both ``ollama/mistral``, so a fallback that did not
        skip the failing pair would pick the *same model* and report
        success without changing anything.

        A capability that was never probed counts as satisfying the
        request.  That is deliberate: this runs at selection time, before
        any call, and a failed probe says nothing about whether the model
        can actually do the work.  Refusing to select on an unknown would
        mean an unreachable Ollama disables every fallback, which is the
        opposite of what you want when a provider is having trouble.
        ``_check_capabilities`` still reports the unknown afterwards, so
        it surfaces rather than being silently ignored.

        Without a resolver (tests, scripts) this returns the first route
        on the provider, which preserves the old two-line-lookup
        behaviour exactly.
        """
        resolver = self._capability_resolver
        wanted = {
            "vision": needs_vision, "tools": needs_tools,
            "audio": needs_audio, "tts": needs_tts,
        }
        wanted.update({k: v for k, v in (needs or {}).items() if v})
        wanted = {k: v for k, v in wanted.items() if v}
        for name, route in self.config.model_routes.items():
            if provider is not None and route.provider != provider:
                continue
            if exclude is not None and (route.provider, route.model) == exclude:
                logger.debug(
                    "[router] Skipping %s (%s/%s): same as the failing model",
                    name, route.provider, route.model,
                )
                continue
            if resolver is None:
                return route
            caps = resolver.get(name)
            if caps is None:
                # Not resolved — treat as usable rather than unusable.
                return route
            unsatisfied = [
                capability
                for capability, required in wanted.items()
                if caps.supports(capability) is False
            ]
            if unsatisfied:
                logger.debug(
                    "[router] Route %s (%s/%s) lacks %s",
                    name, route.provider, route.model, ", ".join(unsatisfied),
                )
                continue
            logger.info(
                "[router] Selected %s (%s/%s) for provider=%s",
                name, route.provider, route.model, provider,
            )
            return route
        return None

    def describe_selection(
        self,
        route_name: str,
        **needs: bool,
    ) -> str:
        """Explain what selection did — for logs and error messages."""
        route = self._configured_route(route_name)
        excluding = (route.provider, route.model)
        wanted = {k: v for k, v in needs.items() if v}
        if not wanted:
            return f"route '{route_name}' ({route.provider}/{route.model})"
        fallback = self.find_route_for(
            provider=route.provider,
            exclude=excluding,
            needs=wanted,
        )
        if fallback is None:
            available = sorted(
                r.provider for r in self.config.model_routes.values()
            )
            return (
                f"route '{route_name}' ({route.provider}/{route.model}) "
                f"cannot satisfy {', '.join(sorted(wanted))}, and no other "
                f"route on provider '{route.provider}' can either "
                f"(routes exist on: {', '.join(available)}). Note that "
                f"fallback stays within one provider, so a route on another "
                f"provider cannot be reached."
            )
        return (
            f"route '{route_name}' ({route.provider}/{route.model}) "
            f"cannot satisfy {', '.join(sorted(wanted))}; using "
            f"{fallback.provider}/{fallback.model} instead"
        )

    def _model(self, route: ModelRoute, *, profile: str | None = None,
               step_kind: str | None = None, force: str | None = None,
               priority: str = "interactive", has_images: bool = False) -> RoutedModel:
        # Plan-aware resolution (plan Phase 3, TASK-025).  The router
        # picks the MODEL; the profile CONTRACT (tools, format, sampling)
        # still comes from `route` — routing picks a model, never a
        # contract (REQ-002).  Any failure degrades to legacy resolution.
        pinned_options: dict[str, Any] = {}
        completion_callback = None
        if self._optimal_router is not None:
            name = profile or self._unique_profile_name(route)
            if name is not None:
                try:
                    resolution = self._optimal_router.resolve(
                        name,
                        step_kind=step_kind,
                        force=force,
                        priority=priority,
                        has_images=has_images,
                    )
                except Exception:  # noqa: BLE001 — REQ-001: never raise
                    logger.warning(
                        "[model_router] optimal routing failed for %r — "
                        "falling back to legacy resolution", name, exc_info=True,
                    )
                    resolution = None
                if resolution is not None:
                    route = replace(
                        route,
                        provider=resolution.provider,
                        model=resolution.model,
                    )
                    pinned_options = dict(resolution.options)
                    optimal_router = self._optimal_router
                    completion_callback = (
                        lambda: optimal_router.after_call(name, priority=priority)
                    )
                else:
                    pinned_options = {}
        factory = self.model_factory
        fake = self.fake_models.get((route.provider, route.model))
        if factory is None and fake is not None:
            factory = lambda _provider, _model: fake
        if factory is not None:
            return _FactoryRoutedModel(route, factory, completion_callback)
        # Wrap provider_configs in a tuple so it's hashable for frozen dataclass
        configs = (self._provider_configs,) if self._provider_configs else ()
        return RoutedModel(
            provider=route.provider,
            model=route.model,
            provider_configs=configs,
            resource_lock=self._resource_lock,
            options=pinned_options,
            on_complete=completion_callback,
        )

    def get_route(self, interaction_mode: InteractionMode, input_modality: InputModality = InputModality.TEXT,
                  processing_tier: ProcessingTier = ProcessingTier.FAST) -> ModelRoute:
        if input_modality == InputModality.IMAGE or interaction_mode == InteractionMode.VISION:
            return self._configured_route("vision")
        if input_modality == InputModality.AUDIO or interaction_mode == InteractionMode.SPEECH:
            return self._configured_route("speech")
        if input_modality == InputModality.VIDEO or interaction_mode == InteractionMode.VIDEO:
            return self._configured_route("video")
        return self._configured_route("analysis" if processing_tier == ProcessingTier.FAST else "synthesis")

    def get_analysis_route(self) -> ModelRoute:
        return self._configured_route("analysis")

    def get_synthesis_route(self) -> ModelRoute:
        return self._configured_route("synthesis")

    def get_reasoning_route(self) -> ModelRoute:
        """Route for multi-step tool work (skills, tool chaining, big context).

        A step above ``synthesis`` in expected effort, not a different kind of
        task.  The old accessor of this name sniffed the model against
        ``ollama/llama3.1`` to decide whether the profile was "unset" and
        silently redirected to analysis when it was — so configuring the very
        model that was the default quietly gave you the default instead.  The
        profile either exists or it does not; there is no sentinel.
        """
        return self._configured_route("reasoning")

    def get_reasoning_strong_route(self) -> ModelRoute:
        """Route for the hardest tool work; same contract as ``reasoning``.

        Exists as a separate profile so the expensive model is only used where
        it earns its cost, and so an operator can retune the top of the ladder
        without disturbing the default heavy lifter.
        """
        return self._configured_route("reasoning_strong")

    def get_vision_ingest_route(self) -> ModelRoute:
        """Route for vision during BACKGROUND ingest.

        Deliberately not ``vision``.  Both run the identical code path
        (``src.ingestion.image_enrich.describe_image``) and differ only in the
        model they resolve: chat is interactive and can afford a strong, slow
        model, while ingest runs continuously and wants a small, fast one.
        """
        return self._configured_route("vision_ingest")

    def get_model_for_plan(self, plan: ExecutionPlan):
        """Select a model for ``plan``, weighing what the plan actually needs.

        Previously this was ``plan.model_route or get_route(...)`` — a
        two-line lookup that weighed nothing.  An ``ExecutionPlan`` says
        what it needs (an image needs vision, audio needs audio) but
        nothing checked that, so a plan asking to read a photo could land
        on a text-only model and get a confident description of nothing.

        The plan's explicit ``model_route`` still wins: the caller knows
        something the plan's enums do not express, and overriding a
        deliberate choice would be worse than honouring it.  What changes
        is that a route that *cannot* satisfy the plan's needs is now
        reported rather than silently used, and a route that never
        declared the capability is not mistaken for one that lacks it.
        """
        route = plan.model_route
        if route is None:
            route = self.get_route(
                plan.interaction_mode, plan.input_modality, plan.processing_tier,
            )

        needs = self.needs_for_plan(plan)
        if needs and self._capability_resolver is not None:
            problems = self._route_problems(route, needs, route_name=None)
            if problems:
                logger.warning(
                    "[router] Selected %s/%s for a plan needing %s: %s",
                    route.provider, route.model,
                    ", ".join(sorted(needs)), "; ".join(problems),
                )
        return self._model(route)

    @staticmethod
    def needs_for_plan(plan: ExecutionPlan) -> dict[str, bool]:
        """What capabilities ``plan`` needs, as ``{capability: wanted}``.

        Only capabilities the plan *positively* implies are listed.  A
        text chat plan implies nothing, so selection is left alone —
        that is the common case and must not start shuffling models.
        """
        return {
            "vision": (
                plan.input_modality == InputModality.IMAGE
                or plan.interaction_mode == InteractionMode.VISION
            ),
            "audio": (
                plan.input_modality == InputModality.AUDIO
                or plan.interaction_mode == InteractionMode.SPEECH
            ),
            "video": (
                plan.input_modality == InputModality.VIDEO
                or plan.interaction_mode == InteractionMode.VIDEO
            ),
        }

    def _route_problems(
        self,
        route: ModelRoute,
        needs: dict[str, bool],
        route_name: str | None,
    ) -> list[str]:
        """Which of ``needs`` this ``route`` provably cannot satisfy.

        Only *known-absent* capabilities count.  A capability that was
        never probed, or one the resolver has not seen for this route,
        yields no problem — an unprobed model is not a broken one.
        """
        resolver = self._capability_resolver
        if resolver is None:
            return []
        caps = resolver.get(route_name) if route_name else self._caps_for(route)
        if caps is None:
            return []
        return [
            f"{capability} is not available on {route.provider}/{route.model}"
            for capability, wanted in needs.items()
            if wanted and caps.supports(capability) is False
        ]

    def _caps_for(self, route: ModelRoute):
        """Resolve capabilities for a route that has no name of its own."""
        resolver = self._capability_resolver
        if resolver is None:
            return None
        for name, configured in self.config.model_routes.items():
            if (configured.provider, configured.model) == (route.provider, route.model):
                return resolver.get(name)
        return None
    
    def route_query(self, query: str, task: TaskCategory):
        """Execute task with appropriate model"""
        model = self.get_model(task)
        return model.generate(query)


class _FactoryRoutedModel(RoutedModel):
    def __init__(self, route: ModelRoute, factory, on_complete=None):
        super().__init__(route.provider, route.model, on_complete=on_complete)
        object.__setattr__(self, "_factory", factory)

    def generate(self, prompt: str, system: str | None = None, *,
                 usage_scope: str = "", usage_label: str = "") -> str:
        from src.llm.usage import usage_kwargs_for

        delegate = self._factory(self.provider, self.model)
        # ``system`` is forwarded only when the delegate accepts it.  This
        # override previously called ``delegate.generate(prompt)`` with no
        # system at all, and delegating models in the wild (the action
        # classifier's fake among them) declare ``generate(self, prompt)``.
        # Passing it unconditionally turned a working delegate into a
        # TypeError on an unrelated code path.
        extra = usage_kwargs_for(
            delegate.generate,
            system=system,
            usage_scope=usage_scope,
            usage_label=usage_label,
        )
        response = delegate.generate(prompt, **extra)
        self._notify_complete()
        return response

    def generate_with_tools(
        self,
        prompt: str,
        *,
        system: str | None = None,
        history: list | None = None,
        tools: list | None = None,
        handlers: dict[str, Callable] | None = None,
        temperature: float = 0.2,
        text_tool_calls: bool = False,
        stop_after_tool_call: bool = False,
        time_awareness: bool = True,
        usage_scope: str = "",
        usage_label: str = "",
    ) -> tuple[str, list]:
        # Delegate to the factory model which should support tools. The
        # usage kwargs are filtered against the delegate's signature: a
        # factory can hand back any object, including one with a narrower
        # signature, and a TypeError here would surface as a failed turn.
        from src.llm.usage import usage_kwargs_for

        delegate = self._factory(self.provider, self.model)
        result = delegate.generate_with_tools(
            prompt,
            system=system,
            history=history,
            tools=tools,
            handlers=handlers,
            temperature=temperature,
            text_tool_calls=text_tool_calls,
            stop_after_tool_call=stop_after_tool_call,
            time_awareness=time_awareness,
            **usage_kwargs_for(
                delegate.generate_with_tools,
                usage_scope=usage_scope,
                usage_label=usage_label,
            ),
        )
        self._notify_complete()
        return result
    