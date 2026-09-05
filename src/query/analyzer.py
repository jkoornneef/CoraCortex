# src/query/analyzer.py

from src.llm.model_router import ModelRouter
from src.config import TaskCategory
from src.llm.modality import ExecutionPlan, InputModality, InteractionMode, ProcessingTier
import json

class QueryAnalyzer:
    """
    Analyze query intent generically.
    Don't assume domain - let the LLM decide what to search for.
    """
    
    def __init__(self, model_router: ModelRouter):
        self.model_router = model_router
    
    def analyze(self, query: str) -> ExecutionPlan:
        """
        Returns:
        {
            "search_type": "document_search | web_search | hybrid",
            "confidence": 0.0-1.0,
            "explanation": "why this search type"
        }
        """
        
        mode, modality = self._classify_mode(query)
        route = self.model_router.get_analysis_route()
        llm = self.model_router.get_model_for_plan(ExecutionPlan(
            interaction_mode=mode, input_modality=modality,
            processing_tier=ProcessingTier.FAST, model_route=route,
        ))
        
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
        except (TypeError, ValueError, json.JSONDecodeError):
            analysis = {
                "search_type": "document_search",
                "reasoning": "default",
                "keywords_to_search": [query]
            }
        
        analysis.setdefault("interaction_mode", mode.value)
        analysis.setdefault("input_modality", modality.value)
        analysis.setdefault("processing_tier", ProcessingTier.FAST.value)
        return ExecutionPlan.from_mapping(analysis, model_route=route)

    @staticmethod
    def _classify_mode(query: str) -> tuple[InteractionMode, InputModality]:
        text = query.lower()
        if any(word in text for word in ("video", "footage", "clip")):
            return InteractionMode.VIDEO, InputModality.VIDEO
        if any(word in text for word in ("audio", "voice", "speech", "transcribe")):
            return InteractionMode.SPEECH, InputModality.AUDIO
        if any(word in text for word in ("image", "photo", "picture", "visual")):
            return InteractionMode.VISION, InputModality.IMAGE
        if any(word in text for word in ("process", "ingest", "index", "document")):
            return InteractionMode.PROCESS, InputModality.DOCUMENT
        if text.strip():
            return InteractionMode.CHAT, InputModality.TEXT
        return InteractionMode.UNKNOWN, InputModality.UNKNOWN