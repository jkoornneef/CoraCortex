# src/rag/search.py (updated)

from dataclasses import dataclass
from typing import Optional, List
from src.database.schema import DocumentDB


@dataclass
class EvidenceBundle:
    """Keep raw RAG evidence separate from distilled wiki conclusions."""

    rag: list[dict]
    wiki: list[dict]

class RAGSearch:
    """
    Hybrid search with plugin metadata support.
    """
    
    def __init__(self, vector_db, metadata_db: DocumentDB):
        self.vector_db = vector_db  # Chroma
        self.metadata_db = metadata_db

    def search_with_wiki(self, query: str, top_k: int = 10, wiki_store=None,
                         source_dir: str = "", file_type: str = "") -> EvidenceBundle:
        """Search RAG and wiki independently without collapsing provenance.

        When *source_dir* is provided, only documents originating from that
        registered folder are returned — preventing cross-folder bleed.
        When *file_type* is provided, only documents of that content
        category are returned (e.g. "image", "music", "pdf").
        """
        filters = {}
        if source_dir:
            filters["source_dir"] = source_dir
        if file_type:
            filters["file_type"] = file_type
        rag_results = self.search(query, top_k=top_k, filters=filters or None)
        wiki_results = []
        if wiki_store is not None:
            wiki_results = [
                {
                    "content": page.content,
                    "title": page.title,
                    "source_path": page.relative_path,
                    "page_type": page.page_type,
                    "evidence_type": "wiki_conclusion",
                    "evidence_id": (
                        f"wiki:{page.page_type}:"
                        f"{getattr(page, 'slug', page.relative_path.rsplit('/', 1)[-1].rsplit('.', 1)[0])}"
                    ),
                }
                for page in wiki_store.search(query, limit=top_k)
            ]
        return EvidenceBundle(rag=rag_results, wiki=wiki_results)
    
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
        conditions = []

        if source_type:
            conditions.append({"source_type": source_type})
        
        if plugin_id:
            conditions.append({"plugin_id": plugin_id})

        if filters:
            for key, value in filters.items():
                if isinstance(value, (str, int, float, bool)) or value is None:
                    conditions.append({key: value})
        
        # ChromaDB requires a single top-level operator
        if len(conditions) == 0:
            where_filter = None
        elif len(conditions) == 1:
            where_filter = conditions[0]
        else:
            where_filter = {"$and": conditions}
        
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
                    "source_path": metadata.get("file_path"),
                    "source_type": metadata.get("source_type"),
                    "plugin_id": metadata.get("plugin_id"),
                    "doc_id": metadata.get("doc_id"),
                    "chunk_index": metadata.get("chunk_index"),
                    "evidence_id": self._evidence_id(metadata),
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
                    "source_path": metadata.get("file_path"),
                    "doc_id": metadata.get("doc_id"),
                    "chunk_index": metadata.get("chunk_index"),
                    "evidence_id": self._evidence_id(metadata),
                    "plugin_metadata": {
                        "notebook": metadata.get("notebook"),
                        "section": metadata.get("section"),
                        "page": metadata.get("page"),
                    }
                })
        
        return results

    @staticmethod
    def _evidence_id(metadata: dict) -> str | None:
        doc_id = metadata.get("doc_id")
        chunk_index = metadata.get("chunk_index")
        if doc_id is None:
            return None
        return f"{doc_id}:{chunk_index}" if chunk_index is not None else str(doc_id)