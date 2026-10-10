# src/ingestion/metadata_extractor.py

from src.llm.model_router import ModelRouter
from src.llm.model_routing import INGEST_CALL_DEFAULTS, ingest_profile

class MetadataExtractor:
    """
    Use LLM to intelligently extract:
    - Travel dates
    - Locations
    - Costs
    - People involved
    - Document type/category
    - Key entities
    """
    
    def __init__(self, config):
        self.config = config
        self.model_router = ModelRouter(config)
    
    def extract(self, content: str, notebook_name: str, 
                section_name: str, page_name: str,
                structured_data: dict = None) -> dict:
        """
        Multi-pass extraction:
        1. Classify document type
        2. Extract entities
        3. Structure data
        """
        
        # Get appropriate model for entity extraction.
        #
        # Text ingest is LOCKED to the analysis profile (spec §11 ingest
        # contract, plan REQ-005/D-003): this used to resolve
        # TaskCategory.ENTITY_EXTRACTION → the *synthesis* model via a
        # locally-built router — a background extraction borrowing the
        # interactive model's VRAM, with no resource lock and no
        # capability checks.  ``INGEST_CALL_DEFAULTS`` adds force='home'
        # (never borrow a resident interactive model) and
        # priority='background' (no prewarm, no turn accounting).
        llm = self.model_router._model(
            self.model_router._configured_route(ingest_profile("text")),
            profile=ingest_profile("text"),
            **INGEST_CALL_DEFAULTS,
        )
        
        prompt = f"""
        Analyze this document and extract structured metadata:
        
        Notebook: {notebook_name}
        Section: {section_name}
        Page: {page_name}
        
        Content:
        {content[:2000]}
        
        Structured Data Found:
        {structured_data}
        
        Extract and return JSON with:
        {{
            "document_type": "cruise_booking|vacation|expense|recipe|code|note|...",
            "locations": ["city", "country", ...],
            "people": ["name", ...],
            "date_start": "YYYY-MM-DD or null",
            "date_end": "YYYY-MM-DD or null",
            "costs": {{"currency": "CAD", "amounts": [{{"type": "cruise_fare", "amount": 908.00}}, ...]}},
            "key_entities": {{"airline": "...", "hotel": "...", ...}},
            "summary": "One sentence summary",
            "tags": ["travel", "caribbean", "carnival", ...]
        }}
        """
        
        # Call LLM
        response = llm.generate(prompt)
        
        # Parse JSON response
        import json
        try:
            metadata = json.loads(response)
        except:
            metadata = {"document_type": "note", "tags": []}
        
        # Merge with structured_data
        if structured_data:
            metadata["structured_data"] = structured_data
        
        return metadata
    