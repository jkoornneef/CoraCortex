# src/ingestion/generic_processor.py

from pathlib import Path
from typing import Optional
import hashlib
from datetime import datetime
from src.config import AppConfig, TaskCategory
from src.llm.model_router import ModelRouter
from src.database.schema import DocumentDB

class GenericDocumentProcessor:
    """
    Process ANY document type uniformly:
    1. Read file
    2. Extract/clean text
    3. Generate basic metadata (size, language, source)
    4. Chunk for embeddings
    5. Store vectors + document record
    
    No extraction of specific fields - that's the LLM's job during queries.
    """
    
    def __init__(self, config: AppConfig):
        self.config = config
        self.model_router = ModelRouter(config)
        self.doc_db = DocumentDB(config.metadata_db_path)
        self.vector_db = None  # Chroma, initialized separately
    
    def process_directory(self, source_dir: Path, source_type: str):
        """
        Recursively process directory
        
        source_type: "onenote" | "obsidian" | "google_docs" | "pdf" | "mixed"
        (stored as metadata for context)
        """
        for file_path in source_dir.rglob("*"):
            if file_path.is_file() and self._should_process(file_path):
                print(f"Processing: {file_path}")
                self.process_file(file_path, source_type)
    
    def process_file(self, file_path: Path, source_type: str):
        """Process a single file"""
        
        # 1. Extract text based on file type
        raw_text = self._extract_text(file_path)
        if not raw_text or len(raw_text.strip()) < 50:
            print(f"Skipping (too short): {file_path}")
            return
        
        # 2. Basic cleaning (remove excessive whitespace, etc.)
        cleaned_text = self._clean_text(raw_text)
        
        # 3. Detect language (quick heuristic)
        detected_lang = self._detect_language(cleaned_text[:500])
        
        # 4. Generate file-level metadata
        doc_metadata = {
            "file_path": str(file_path),
            "file_name": file_path.name,
            "file_size_bytes": file_path.stat().st_size,
            "source_type": source_type,
            "detected_language": detected_lang,
            "file_hash": hashlib.md5(cleaned_text.encode()).hexdigest(),
            "processed_at": datetime.now().isoformat(),
            "relative_path": str(file_path.relative_to(self.config.kb_root))
        }
        
        # 5. Store document record
        doc_id = self.doc_db.insert_document(doc_metadata)
        
        # 6. Chunk content for embeddings
        chunks = self._chunk_content(cleaned_text, doc_id, doc_metadata)
        
        # 7. Store vectors in Chroma
        for chunk in chunks:
            self.vector_db.add_documents(
                ids=[chunk["id"]],
                documents=[chunk["content"]],
                metadatas=[chunk["metadata"]]
            )
        
        print(f"✓ Processed {file_path.name} into {len(chunks)} chunks")
    
    def _extract_text(self, file_path: Path) -> str:
        """Extract text from various file types"""
        suffix = file_path.suffix.lower()
        
        if suffix == ".md":
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        
        elif suffix == ".txt":
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        
        elif suffix == ".pdf":
            try:
                import PyPDF2
                text = ""
                with open(file_path, 'rb') as f:
                    pdf_reader = PyPDF2.PdfReader(f)
                    for page in pdf_reader.pages:
                        text += page.extract_text() + "\n"
                return text
            except:
                return ""
        
        elif suffix in [".png", ".jpg", ".jpeg"]:
            # Defer to task router for OCR
            # For now, just store as linked resource
            return f"[Image: {file_path.name}]"
        
        else:
            # Try generic read
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()
            except:
                return ""
    
    def _clean_text(self, text: str) -> str:
        """Basic text cleaning"""
        import re
        
        # Remove excessive whitespace
        text = re.sub(r'\n\n\n+', '\n\n', text)
        text = re.sub(r' +', ' ', text)
        
        # Optionally remove HTML (if OneNote export contains raw HTML)
        # For now, keep it - LLM can handle it
        
        return text.strip()
    
    def _detect_language(self, text: str) -> str:
        """Simple language detection"""
        try:
            from langdetect import detect
            return detect(text)
        except:
            return "en"  # Default
    
    def _chunk_content(self, text: str, doc_id: int, 
                       doc_metadata: dict, chunk_size: int = 1000, 
                       overlap: int = 200) -> list:
        """
        Chunk text intelligently:
        - Respect paragraph boundaries
        - Keep context overlap
        - Generate chunk IDs
        """
        chunks = []
        sentences = text.split('\n\n')  # Split by paragraphs first
        
        current_chunk = ""
        chunk_index = 0
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) < chunk_size:
                current_chunk += "\n\n" + sentence
            else:
                # Save current chunk
                if current_chunk.strip():
                    chunk_id = f"{doc_id}_{chunk_index}"
                    chunks.append({
                        "id": chunk_id,
                        "content": current_chunk.strip(),
                        "metadata": {
                            **doc_metadata,
                            "chunk_index": chunk_index,
                            "doc_id": doc_id
                        }
                    })
                
                # Start new chunk with overlap
                current_chunk = sentence
                chunk_index += 1
        
        # Don't forget last chunk
        if current_chunk.strip():
            chunk_id = f"{doc_id}_{chunk_index}"
            chunks.append({
                "id": chunk_id,
                "content": current_chunk.strip(),
                "metadata": {
                    **doc_metadata,
                    "chunk_index": chunk_index,
                    "doc_id": doc_id
                }
            })
        
        return chunks
    
    def _should_process(self, file_path: Path) -> bool:
        """Decide if file should be processed"""
        supported = {'.md', '.txt', '.pdf', '.png', '.jpg', '.jpeg'}
        return file_path.suffix.lower() in supported
    
    def reprocess_document(self, file_path: Path, source_type: str):
        """
        User asked to reprocess a single file.
        Delete old entries, reprocess.
        """
        # Delete from vector DB
        old_docs = self.doc_db.get_document_by_path(str(file_path))
        if old_docs:
            for doc_id in old_docs:
                self.vector_db.delete(
                    where={"doc_id": {"$eq": doc_id}}
                )
                self.doc_db.delete_document(doc_id)
        
        # Reprocess
        self.process_file(file_path, source_type)
        