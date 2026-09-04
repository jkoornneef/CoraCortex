# src/llm/model_router.py

from dataclasses import dataclass
import os

from src.config import AppConfig, TaskCategory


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
    
    def __init__(self, config: AppConfig):
        self.config = config
    
    def get_model(self, task: TaskCategory):
        """Get model for task"""
        task_name = task.value if isinstance(task, TaskCategory) else str(task)
        provider = os.getenv("CORA_MODEL_PROVIDER", "ollama")
        model = os.getenv("CORA_MODEL", os.getenv("OLLAMA_MODEL", "llama3.1"))

        if task_name == TaskCategory.OCR.value:
            provider = os.getenv("CORA_OCR_PROVIDER", provider)
            model = os.getenv("CORA_OCR_MODEL", model)

        return RoutedModel(provider=provider, model=model)
    
    def route_query(self, query: str, task: TaskCategory):
        """Execute task with appropriate model"""
        model = self.get_model(task)
        return model.generate(query)
    