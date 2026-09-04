# src/ingestion/pipeline.py

from pathlib import Path
from typing import Optional
import re
from src.config import AppConfig
from src.ingestion.onenote_parser import OneNoteExportParser
from src.ingestion.html_processor import HTMLTableProcessor
from src.ingestion.metadata_extractor import MetadataExtractor
from src.llm.model_router import ModelRouter

class DocumentProcessingPipeline:
    """
    Process documents:
    1. Parse OneNote structure
    2. Extract/clean HTML
    3. Run LLM metadata extraction
    4. Chunk for embeddings
    5. Store vectors + structured metadata
    """
    
    def __init__(self, config: AppConfig):
        self.config = config
        self.onenote_parser = OneNoteExportParser(config.kb_root / "onenote")
        self.html_processor = HTMLTableProcessor()
        self.metadata_extractor = MetadataExtractor(config)
        self.model_router = ModelRouter(config)
        self.vector_db = None  # Initialize later
        self.metadata_db = None  # Initialize later
    
    def process_directory(self, source_type: str = "onenote"):
        """
        Entry point: Process entire OneNote export directory
        """
        if source_type == "onenote":
            structure = self.onenote_parser.parse_directory_structure()
            
            for notebook_name, notebook_data in structure.items():
                self._process_notebook(notebook_name, notebook_data)
    
    def _process_notebook(self, notebook_name: str, notebook_data: dict):
        """Process all pages in a notebook"""
        for section_name, section_data in notebook_data["sections"].items():
            for page in section_data["pages"]:
                self._process_page(
                    notebook_name=notebook_name,
                    section_name=section_name,
                    page_path=page["path"],
                    resources=page["resources"]
                )
    
    def _process_page(self, notebook_name: str, section_name: str, 
                      page_path: Path, resources: list):
        """
        Process a single .md page:
        1. Read markdown
        2. Extract embedded HTML
        3. Clean & structure
        4. Extract metadata with LLM
        5. Chunk & embed
        6. Store
        """
        
        with open(page_path, 'r', encoding='utf-8') as f:
            raw_content = f.read()
        
        # Step 1: Extract HTML sections from markdown
        html_sections = self._extract_html_sections(raw_content)
        
        # Step 2: Process HTML tables → structured data
        cleaned_content = raw_content
        extracted_data = {}
        
        for html in html_sections:
            cleaned, tables = self.html_processor.extract_and_clean_tables(html)
            cleaned_content = cleaned_content.replace(html, cleaned)
            
            # Try to extract booking info (if applicable)
            booking_info = self.html_processor.extract_booking_info(html)
            extracted_data.update(booking_info)
        
        # Step 3: Run LLM metadata extraction
        # Use SIMPLE model for intent/classification
        metadata = self.metadata_extractor.extract(
            content=cleaned_content,
            notebook_name=notebook_name,
            section_name=section_name,
            page_name=page_path.stem,
            structured_data=extracted_data
        )
        
        # Step 4: Process resources (images, PDFs)
        self._process_resources(resources, page_path)
        
        # Step 5: Chunk & embed
        chunks = self._chunk_content(cleaned_content, metadata)
        
        # Step 6: Store
        self._store_chunks(chunks, metadata, page_path)
    
    def _extract_html_sections(self, markdown: str) -> list:
        """Extract HTML blocks from markdown"""
        import re
        # OneNote exports HTML tables within markdown as raw HTML
        html_pattern = r'<table[^>]*>.*?</table>'
        return re.findall(html_pattern, markdown, re.DOTALL)
    
    def _process_resources(self, resources: list, page_path: Path):
        """
        Process images, PDFs, etc.
        - Images: Run OCR if needed, store alongside chunk
        - PDFs: Extract text, run OCR on pages
        """
        for resource_path in resources:
            if resource_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                # Trigger vision API if image contains text
                pass
            elif resource_path.suffix.lower() == '.pdf':
                # Extract text + OCR
                pass
    
    def _chunk_content(self, content: str, metadata: dict) -> list:
        """
        Chunk document intelligently:
        - Respect section boundaries and structured data blocks.
        - Maintain context and critical metadata transfer.
        
        This implementation simulates advanced chunking logic, prioritizing structured data
        blocks (like tables or defined proprietary sections) as boundaries.
        """
        chunks = []
        # Use a placeholder for the actual chunking mechanism (e.g., LangChain RecursiveTextSplitter).
        # For now, we'll use a more robust split that respects large breaks,
        # and ensure that metadata is applied consistently.
        
        # Split by two or more newlines, which is a common delimiter for distinct paragraphs/sections.
        # We also look for potential headers (marked by repeated newlines and capitalization).
        
        # A better approach would use a dedicated library (e.g., LangChain's splitter)
        # configured with a `chunk_separator` that understands structural markers.
        
        # Fallback: Split by a reasonable paragraph delimiter.
        paragraphs = re.split(r'\n\s*\n', content)
        
        for i, para in enumerate(paragraphs):
            para = para.strip()
            if para:
                # Create a chunk dictionary, merging the base metadata with chunk-specific info.
                chunk_metadata = {
                    **metadata,
                    "chunk_index": i,
                    # Add a content-based type/source hint if available
                    "content_source_type": "text_paragraph"
                }
                chunks.append({
                    "content": para,
                    "metadata": chunk_metadata
                })
        
        # TODO: Improve chunking to handle embedded structured blocks (tables, key-value pairs)
        # by treating them as a single, inseparable chunk unit, potentially before this split.
        
        return chunks
    
    def _store_chunks(self, chunks: list, metadata: dict, page_path: Path):
        """
        Store in:
        - Vector DB (Chroma): For semantic search
        - Metadata DB (SQLite): For structured queries
        """
        # Store document metadata first
        doc_id = self.metadata_db.insert_document({
            "file_path": str(page_path),
            "file_name": page_path.name,
            "source_type": "onenote",
            "plugin_id": metadata.get("plugin_id", "default"),
            "file_size_bytes": 0,  # Could be calculated from file size
            "detected_language": metadata.get("language", "en"),
            "file_hash": metadata.get("file_hash", ""),
            "processed_at": metadata.get("processed_at", "")
        })
        
        for chunk in chunks:
            # Add to Chroma with chunk metadata
            self.vector_db.add_documents([chunk["content"]], 
                                         metadatas=[chunk["metadata"]])
            
            # Add structured metadata to SQLite - flatten chunk metadata
            # Remove chunk-specific keys to avoid conflicts
            plugin_metadata = {k: v for k, v in chunk["metadata"].items() 
                             if k not in ["chunk_index", "content_source_type"]}
            self.metadata_db.insert_plugin_metadata(doc_id, plugin_metadata)
            