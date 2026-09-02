# src/query/analyzer.py

from src.llm.model_router import ModelRouter
from src.config import TaskCategory
import json

class QueryAnalyzer:
    """
    Analyze query intent generically.
    Don't assume domain - let the LLM decide what to search for.
    """
    
    def __init__(self, model_router: ModelRouter):
        self.model_router = model_router
    
    def analyze(self, query: str) -> dict:
        """
        Returns:
        {
            "search_type": "document_search | web_search | hybrid",
            "confidence": 0.0-1.0,
            "explanation": "why this search type"
        }
        """
        
        llm = self.model_router.get_model(TaskCategory.INTENT_DETECTION)
        
        prompt = f"""
        Analyze this query. Should the user search their personal documents,
        the web, or both?
        
        Query: "{query}"
        
        Respond with JSON:
        {{
            "search_type": "document_search | web_search | hybrid",
            "reasoning": "...",
            "keywords_to_search": ["keyword1", "keyword2", ...]
        }}
        
        Examples:
        - "When did we visit Aruba?" -> document_search (personal knowledge)
        - "What's the weather in Toronto?" -> web_search (current info)
        - "How many times did we visit Aruba and what are flights there now?" -> hybrid
        """
        
        response = llm.generate(prompt)
        
        try:
            analysis = json.loads(response)
        except:
            analysis = {
                "search_type": "document_search",
                "reasoning": "default",
                "keywords_to_search": [query]
            }
        
        return analysis