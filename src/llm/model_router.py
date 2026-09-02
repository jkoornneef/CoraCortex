# src/llm/model_router.py

from src.config import AppConfig, TaskCategory, ModelConfig
from src.llm.ollama_client import OllamaClient
from src.llm.openai_client import OpenAIClient  # Your existing wrapper
from src.llm.google_client import GoogleVisionClient

class ModelRouter:
    """Route tasks to appropriate model/provider"""
    
    def __init__(self, config: AppConfig):
        self.config = config
        self.ollama = OllamaClient()
        self.openai = OpenAIClient()  # Your wrapper
        self.google_vision = GoogleVisionClient()
    
    def get_model(self, task: TaskCategory):
        """Get model for task"""
        model_config = self.config.get_model(task)
        
        if model_config.provider == "ollama":
            return self.ollama.get_model(model_config.model_name)
        elif model_config.provider == "openai":
            return self.openai.get_model(model_config.model_name)
        elif model_config.provider == "google":
            return self.google_vision
        else:
            raise ValueError(f"Unknown provider: {model_config.provider}")
    
    def route_query(self, query: str, task: TaskCategory):
        """Execute task with appropriate model"""
        model = self.get_model(task)
        return model.generate(query)
    