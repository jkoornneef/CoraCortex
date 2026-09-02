# src/ingestion/processor.py

from pathlib import Path
from typing import Optional
from src.plugins.registry import PluginRegistry
from src.plugins.base import PluginDocument
from src.database.schema import DocumentDB
import hashlib

class GenericDocumentProcessor:
    """
    Process documents from ANY plugin.
    Plugins handle format-specific logic.
    Processor handles generic operations.
    """
    
    def __init__(self, config, plugin_registry: PluginRegistry):
        self.config = config
        self.plugin_registry = plugin_registry
        self.doc_db = DocumentDB(config.metadata_db_path)
        self.vector_db = None  # Initialized by caller
    
    def process_plugin(self, plugin_id: str):
        """
        Process all documents from a plugin.
        
        Usage:
        processor.process_plugin("onenote_default")
        """
        
        plugin = self.plugin_registry.get_plugin(plugin_id)
        if not plugin:
            raise ValueError(f"Plugin not found: {plugin_id}")
        
        print(f"Processing {plugin.name} plugin: {plugin_id}")
        
        # Discover all documents
        count = 0
        for file_path in plugin.discover_documents():
            try:
                plugin_doc = plugin.load_document(file_path)
                self._process_plugin_document(plugin_doc, plugin_id)
                count += 1
            except Exception as e:
                print(f"✗ Error processing {file_path}: {e}")
        
        print(f"✓ Processed {count} documents from {plugin_id}")
    
    def reprocess_plugin_document(self, plugin_id: str, file_path: Path):
        """
        Reprocess a single document from a plugin.
        Delete old entries and reprocess.
        """
        
        plugin = self.plugin_registry.get_plugin(plugin_id)
        if not plugin:
            raise ValueError(f"Plugin not found: {plugin_id}")
        
        # Delete old entries
        old_docs = self.doc_db.get_documents_by_path(str(file_path))
        for doc_id in old_docs:
            self.vector_db.delete(
                where={"doc_id": {"$eq": doc_id}}
            )
            self.doc_db.delete_document(doc_id)
        
        # Reprocess
        plugin_doc = plugin.load_document(file_path)
        self._process_plugin_document(plugin_doc, plugin_id)
        
        print(f"✓ Reprocessed {file_path.name}")
    
    def _process_plugin_document(self, plugin_doc: PluginDocument, plugin_id: str):
        """
        Generic processing of a plugin document.
        """
        
        # 1. Store document metadata
        doc_metadata = {
            "file_path": str(plugin_doc.file_path),
            "file_name": plugin_doc.file_name,
            "source_type": plugin_doc.source_type,
            "plugin_id": plugin_id,
            "file_size_bytes": plugin_doc.file_size_bytes,
            "detected_language": plugin_doc.detected_language,
            "file_hash": hashlib.md5(plugin_doc.content.encode()).hexdigest(),
            "processed_at": plugin_doc.processed_at.isoformat(),
        }
        
        doc_id = self.doc_db.insert_document(doc_metadata)
        
        # 2. Store plugin-specific metadata
        if plugin_doc.plugin_metadata:
            self.doc_db.insert_plugin_metadata(doc_id, plugin_doc.plugin_metadata)
        
        # 3. Chunk content
        chunks = self._chunk_content(plugin_doc.content, doc_id, doc_metadata)
        
        # 4. Add to vector DB with plugin context
        for chunk in chunks:
            # Enhance chunk metadata with plugin info
            chunk["metadata"].update(plugin_doc.plugin_metadata)
            
            self.vector_db.add_documents(
                ids=[chunk["id"]],
                documents=[chunk["content"]],
                metadatas=[chunk["metadata"]]
            )
    
    def _chunk_content(self, text: str, doc_id: int, metadata: dict) -> list:
        """Smart chunking (same as before)"""
        chunks = []
        paragraphs = text.split('\n\n')
        
        for i, para in enumerate(paragraphs):
            if para.strip():
                chunk_id = f"{doc_id}_{i}"
                chunks.append({
                    "id": chunk_id,
                    "content": para,
                    "metadata": {
                        **metadata,
                        "chunk_index": i
                    }
                })
        
        return chunks

    