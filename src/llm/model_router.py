# src/llm/model_router.py

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Callable

from src.config import AppConfig, TaskCategory
from src.llm.modality import ExecutionPlan, InputModality, InteractionMode, ModelRoute, ProcessingTier


@dataclass(frozen=True)
class RoutedModel:
    """Lazy adapter around the repository's existing ChatAgent."""

    provider: str
    model: str
    provider_configs: tuple = ()  # serialized dict of provider configs
    resource_lock: object = None  # injected ResourceLock instance

    def generate(self, prompt: str, system: str | None = None) -> str:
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
                )
                response, _ = agent.run(prompt, system=system)
                return response
            finally:
                lock.release(task_id=f"model:{self.provider}/{self.model}")
        else:
            agent = ChatAgent(
                provider=self.provider,
                model=self.model,
                provider_configs=configs,
            )
            response, _ = agent.run(prompt, system=system)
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
    ) -> tuple[str, list]:
        """Tool-aware generation that delegates to ChatAgent.run().

        Unlike :meth:`generate`, this method passes ``tools`` and
        ``handlers`` through to the LLM so it can issue function calls
        during response generation.

        ``text_tool_calls`` enables parsing a strict JSON tool envelope
        from plain text (for models without native tool calling), and
        ``stop_after_tool_call`` returns immediately after the first tool
        call — both default to off, so existing callers are unaffected.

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
                )
                return agent.run(
                    prompt,
                    system=system,
                    history=history,
                    tools=tools,
                    handlers=handlers,
                    temperature=temperature,
                    text_tool_calls=text_tool_calls,
                    stop_after_tool_call=stop_after_tool_call,
                )
            finally:
                lock.release(task_id=f"model:{self.provider}/{self.model}")
        else:
            agent = ChatAgent(
                provider=self.provider,
                model=self.model,
                provider_configs=configs,
            )
            return agent.run(
                prompt,
                system=system,
                history=history,
                tools=tools,
                handlers=handlers,
                temperature=temperature,
                text_tool_calls=text_tool_calls,
                stop_after_tool_call=stop_after_tool_call,
            )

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

    def set_resource_lock(self, lock) -> None:
        """Inject the LLM resource lock for serialised access."""
        self._resource_lock = lock

    def set_capability_resolver(self, resolver) -> None:
        """Inject the capability resolver for model capability lookups."""
        self._capability_resolver = resolver
    
    def get_model(self, task: TaskCategory):
        """Get model for task"""
        task_name = task.value if isinstance(task, TaskCategory) else str(task)
        route_name = "analysis" if task_name == TaskCategory.INTENT_DETECTION.value else "synthesis"
        if task_name == TaskCategory.OCR.value:
            route_name = "vision"
        return self._model(self._configured_route(route_name))

    def _configured_route(self, name: str) -> ModelRoute:
        route = self.config.model_routes.get(name)
        if route:
            return route
        return ModelRoute(
            os.getenv("CORA_MODEL_PROVIDER", "ollama"),
            os.getenv("CORA_MODEL", os.getenv("OLLAMA_MODEL", "llama3.1")),
        )

    def _model(self, route: ModelRoute) -> RoutedModel:
        factory = self.model_factory
        fake = self.fake_models.get((route.provider, route.model))
        if factory is None and fake is not None:
            factory = lambda _provider, _model: fake
        if factory is not None:
            return _FactoryRoutedModel(route, factory)
        # Wrap provider_configs in a tuple so it's hashable for frozen dataclass
        configs = (self._provider_configs,) if self._provider_configs else ()
        return RoutedModel(
            provider=route.provider,
            model=route.model,
            provider_configs=configs,
            resource_lock=self._resource_lock,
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

    def get_tools_route(self) -> ModelRoute:
        """Return the model route for tool-aware synthesis.

        Falls back to the analysis route when no dedicated ``tools``
        route is configured, since the analysis model typically has
        tool-calling enabled.
        """
        route = self._configured_route("tools")
        # If the configured tools route has no provider override it
        # means it fell through to the default — use analysis instead.
        if route.provider == "ollama" and route.model == "llama3.1":
            return self.get_analysis_route()
        return route

    def get_model_for_plan(self, plan: ExecutionPlan):
        return self._model(plan.model_route or self.get_route(plan.interaction_mode, plan.input_modality, plan.processing_tier))
    
    def route_query(self, query: str, task: TaskCategory):
        """Execute task with appropriate model"""
        model = self.get_model(task)
        return model.generate(query)


class _FactoryRoutedModel(RoutedModel):
    def __init__(self, route: ModelRoute, factory):
        super().__init__(route.provider, route.model)
        object.__setattr__(self, "_factory", factory)

    def generate(self, prompt: str) -> str:
        return self._factory(self.provider, self.model).generate(prompt)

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
    ) -> tuple[str, list]:
        # Delegate to the factory model which should support tools
        return self._factory(self.provider, self.model).generate_with_tools(
            prompt,
            system=system,
            history=history,
            tools=tools,
            handlers=handlers,
            temperature=temperature,
            text_tool_calls=text_tool_calls,
            stop_after_tool_call=stop_after_tool_call,
        )
    