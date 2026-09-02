# src/response/generator.py

from src.llm.model_router import ModelRouter
from src.config import TaskCategory
from src.rag.search import RAGSearch

class ResponseGenerator:
    """
    Use LLM to reason over search results.
    AI extracts what it needs from the documents.
    """
    
    def __init__(self, model_router: ModelRouter, rag_search: RAGSearch):
        self.model_router = model_router
        self.rag_search = rag_search
    
    def generate(self, query: str, search_results: list, 
                 search_type: str) -> str:
        """
        Route query based on search_type.
        Use STANDARD or SIMPLE model to reason over results.
        """
        
        if search_type == "web_search":
            return self._handle_web_search(query)
        
        elif search_type == "document_search":
            return self._handle_document_search(query, search_results)
        
        elif search_type == "hybrid":
            return self._handle_hybrid_search(query, search_results)
    
    def _handle_document_search(self, query: str, search_results: list) -> str:
        """
        Given search results from personal docs,
        use LLM to extract the answer.
        """
        
        llm = self.model_router.get_model(TaskCategory.SUMMARIZATION)
        
        # Format search results for LLM
        context = self._format_context(search_results)
        
        prompt = f"""
        User Query: "{query}"
        
        I searched your personal documents and found these relevant sections:
        
        {context}
        
        Based on the documents above, answer the user's question directly.
        If the answer isn't in the documents, say "I couldn't find this information in your documents."
        If multiple documents are relevant, synthesize the information.
        
        Answer:
        """
        
        response = llm.generate(prompt)
        return response
    
    def _handle_hybrid_search(self, query: str, 
                              doc_results: list, 
                              web_results: list = None) -> str:
        """Handle queries needing both personal + web data"""
        
        llm = self.model_router.get_model(TaskCategory.SUMMARIZATION)
        
        doc_context = self._format_context(doc_results)
        
        prompt = f"""
        User Query: "{query}"
        
        From your personal documents, I found:
        {doc_context}
        
        [Web search results would go here]
        
        Please synthesize both sources to answer the question.
        """
        
        response = llm.generate(prompt)
        return response
    
    def _handle_web_search(self, query: str) -> str:
        """Route to web search (stub for now)"""
        return f"[Web search for: {query}]"
    
    def _format_context(self, search_results: list) -> str:
        """Format search results for LLM prompt"""
        formatted = ""
        for i, result in enumerate(search_results, 1):
            formatted += f"\n--- Document {i}: {result['file_name']} ---\n"
            formatted += result['content'][:1000] + "...\n"  # Truncate
        return formatted

    