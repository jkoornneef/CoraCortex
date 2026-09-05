# src/llm/model_router.py

from dataclasses import dataclass
import os

from src.config import AppConfig, TaskCategory
from src.llm.modality import ExecutionPlan, InputModality, InteractionMode, ModelRoute, ProcessingTier


@dataclass(frozen=True)
class RoutedModel:
    """Lazy adapter around the repository's existing ChatAgent."""

    provider: str
    model: str

    def generate(self, prompt: str) -> str:
        from src.llm.llmrequest import ChatAgent

        agent = ChatAgent(provider=self.provider, model=self.model)
        response, _ = agent.run(prompt)
        return response

class ModelRouter:
    """Route tasks to appropriate model/provider"""
    
    def __init__(self, config: AppConfig, model_factory=None, fake_models: dict[tuple[str, str], object] | None = None):
        self.config = config
        self.model_factory = model_factory
        self.fake_models = fake_models or {}
    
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
        return RoutedModel(provider=route.provider, model=route.model) if factory is None else _FactoryRoutedModel(route, factory)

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
    