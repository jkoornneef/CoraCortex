# src/rag/search.py (updated)

from typing import Optional, List
from src.database.schema import DocumentDB

class RAGSearch:
    """
    Hybrid search with plugin metadata support.
    """
    
    def __init__(self, vector_db, metadata_db: DocumentDB):
        self.vector_db = vector_db  # Chroma
        self.metadata_db = metadata_db
    
    def search(self, query: str, top_k: int = 10, 
               source_type: Optional[str] = None,
               plugin_id: Optional[str] = None,
               filters: Optional[dict] = None) -> List[dict]:
        """
        Search documents with optional filtering.
        
        filters: {
            "notebook": "Cruise Feb 2026",
            "section": "Expenses",
            ...
        }
        """
        
        # Build where filter for Chroma
        where_filter = {}
        
        if source_type:
            where_filter["source_type"] = source_type
        
        if plugin_id:
            where_filter["plugin_id"] = plugin_id
        
        # Vector search with optional filtering
        if where_filter:
            vector_results = self.vector_db.query(
                query_texts=[query],
                n_results=top_k,
                where=where_filter
            )
        else:
            vector_results = self.vector_db.query(
                query_texts=[query],
                n_results=top_k
            )
        
        # Format results
        results = []
        
        if vector_results and vector_results['documents']:
            for i, doc in enumerate(vector_results['documents'][0]):
                metadata = vector_results['metadatas'][0][i] if vector_results['metadatas'] else {}
                
                results.append({
                    "content": doc,
                    "score": vector_results['distances'][0][i] if vector_results['distances'] else 0,
                    "file_name": metadata.get("file_name"),
                    "source_type": metadata.get("source_type"),
                    "plugin_id": metadata.get("plugin_id"),
                    "doc_id": metadata.get("doc_id"),
                    "plugin_metadata": {
                        "notebook": metadata.get("notebook"),
                        "section": metadata.get("section"),
                        "page": metadata.get("page"),
                    }
                })
        
        return results
    
    def search_by_metadata(self, key: str, value: str) -> List[dict]:
        """
        Search by plugin metadata field.
        
        Example: search_by_metadata("notebook", "Cruise Feb 2026")
        Returns all documents/chunks from that notebook.
        """
        
        doc_ids = self.metadata_db.search_by_metadata(key, value)
        
        if not doc_ids:
            return []
        
        # Query vector DB for these docs
        where_filter = {"doc_id": {"$in": [doc_id[0] for doc_id in doc_ids]}}
        
        vector_results = self.vector_db.query(
            query_texts=[""],  # Empty query to get all
            n_results=1000,    # Large number
            where=where_filter
        )
        
        # Format results
        results = []
        if vector_results and vector_results['documents']:
            for i, doc in enumerate(vector_results['documents'][0]):
                metadata = vector_results['metadatas'][0][i]
                results.append({
                    "content": doc,
                    "file_name": metadata.get("file_name"),
                    "plugin_metadata": {
                        "notebook": metadata.get("notebook"),
                        "section": metadata.get("section"),
                        "page": metadata.get("page"),
                    }
                })
        
        return results