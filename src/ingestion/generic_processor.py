# src/ingestion/generic_processor.py

from pathlib import Path
from typing import Optional
import hashlib
import logging
from datetime import datetime
from src.config import AppConfig
from src.llm.model_router import ModelRouter
from src.database.schema import DocumentDB
from src.ingestion.chunking import chunk_text, chunk_email_thread
from src.plugins.base import PluginDocument, PluginSkip, DocumentPlugin
from src.core.shutdown import is_shutdown_requested

logger = logging.getLogger(__name__)

# ── File type classification ────────────────────────────────────────────
# Maps file extensions to human-readable categories used for search
# filtering.  A single document's ``file_type`` metadata is set from
# its extension, so users can ask "What images do I have?" and get
# results scoped to image files regardless of which folder they're in.
_EXTENSION_TO_TYPE: dict[str, str] = {}
_MIME_TO_TYPE: dict[str, str] = {
    "application/pdf": "pdf",
    "text/plain": "text",
    "text/markdown": "text",
    "text/html": "text",
    "text/csv": "spreadsheet",
    "application/vnd.google-apps.document": "document",
    "application/vnd.google-apps.spreadsheet": "spreadsheet",
    "application/vnd.google-apps.presentation": "document",
}
_TYPE_MAP: dict[str, list[str]] = {
    "image":      [".jpg", ".jpeg", ".png", ".gif", ".webp", ".tiff", ".tif",
                   ".heic", ".bmp", ".svg"],
    "music":      [".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma",
                   ".wav"],
    "pdf":        [".pdf"],
    "spreadsheet":[".xlsx", ".xls", ".csv", ".tsv"],
    "document":   [".docx", ".doc", ".pptx", ".ppt"],
    "text":       [".md", ".txt", ".html", ".htm", ".rst"],
    "email":      [".eml", ".msg"],
    "video":      [".mp4", ".mkv", ".avi", ".mov", ".webm"],
}
for _type, _exts in _TYPE_MAP.items():
    for _ext in _exts:
        _EXTENSION_TO_TYPE[_ext] = _type


def classify_file_type(file_path: Path, mime_type: str | None = None) -> str:
    """Return a content category from the path, falling back to MIME type.

    Unknown extensions and MIME types return ``"other"`` so the field is
    always present.  MIME fallback supports virtual plugin paths.
    """
    file_type = _EXTENSION_TO_TYPE.get(file_path.suffix.lower())
    if file_type:
        return file_type
    return _MIME_TO_TYPE.get((mime_type or "").lower(), "other")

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
    
    def __init__(self, config: AppConfig, plugin_registry=None):
        self.config = config
        self.model_router = ModelRouter(config)
        self.doc_db = DocumentDB(config.metadata_db_path)
        self.vector_db = None  # Chroma, initialized separately
        self.plugin_registry = plugin_registry
        # Source types that have a matching plugin in the registry.
        # When a source_type has a plugin, files are routed through
        # the plugin's load_document() instead of generic text extraction.
        # plugin_type in plugins.json = source_type in the KB dropdown.
        self._plugin_backed_types: set[str] = {"photo_album", "music_collection"}

    def close(self) -> None:
        """Release resources owned by the processor."""
        self.doc_db.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def process_plugin(self, plugin_id: str) -> dict[str, int]:
        """Process all documents discovered by a configured source plugin.

        Unchanged documents (same content hash, vector chunks present)
        are skipped, so repeat cycles are cheap no-ops.  Returns counts
        keyed by ``new`` / ``changed`` / ``unchanged``.

        When the global shutdown flag is raised (SIGINT/SIGTERM), the
        sweep finishes the file it is on and stops; deferred documents
        are picked up by the next cycle after restart.
        """
        if self.plugin_registry is None:
            raise RuntimeError("plugin_registry must be assigned before processing plugins")

        plugin = self.plugin_registry.get_plugin(plugin_id)
        if plugin is None:
            raise ValueError(f"Plugin not found: {plugin_id}")

        counts: dict[str, int] = {"new": 0, "changed": 0, "unchanged": 0}
        for file_path in plugin.discover_documents():
            if is_shutdown_requested():
                logger.info(
                    "Shutdown requested — %s ingest stopped after %d document(s); "
                    "remainder deferred to next cycle",
                    plugin_id, sum(counts.values()),
                )
                break
            plugin_document = plugin.load_document(file_path)
            status = self._process_plugin_document(plugin_document, plugin_id)
            counts[status] = counts.get(status, 0) + 1
        return counts

    def reprocess_plugin_document(self, plugin_id: str, file_path: Path) -> None:
        """Reprocess a single document from a plugin, replacing old index entries."""
        if self.plugin_registry is None:
            raise RuntimeError("plugin_registry must be assigned before processing plugins")

        plugin = self.plugin_registry.get_plugin(plugin_id)
        if plugin is None:
            raise ValueError(f"Plugin not found: {plugin_id}")

        plugin_document = plugin.load_document(file_path)
        # Explicit reprocess always rewrites — even when the hash is
        # unchanged (e.g. chunking config changed since the last index).
        self._process_plugin_document(
            plugin_document, plugin_id, force_refresh=True
        )
        logger.info("Reprocessed %s from plugin %s", file_path.name, plugin_id)
    
    def process_directory(
        self,
        source_dir: Path,
        source_type: str,
        force_refresh: bool = False,
    ):
        """Synchronize a directory and return a processing summary."""
        return self.sync_directory(source_dir, source_type, force_refresh)

    def sync_directory(
        self,
        source_dir: Path,
        source_type: str,
        force_refresh: bool = False,
    ) -> dict[str, list[str]]:
        """
        Recursively process a directory.

        source_type: "mixed" | "onenote" | "obsidian" | "google_docs" |
                     "pdf" | "photo_album" | "music_collection"

        Overlap validation is handled by the caller (add_knowledge_source)
        so overlapping directories are never registered in the first place.
        """
        result = {"new": [], "changed": [], "unchanged": [], "deleted": [], "skipped": []}
        discovered: set[str] = set()
        source_dir_str = str(source_dir.resolve())
        for file_path in source_dir.rglob("*"):
            if is_shutdown_requested():
                # Stop at the current file boundary.  Bail before the
                # deletion sweep too — never remove index rows mid-shutdown.
                logger.info(
                    "Shutdown requested — directory sync stopped for %s "
                    "after %d processed file(s)",
                    source_dir, len(discovered),
                )
                return result
            if file_path.is_file() and self._should_process(file_path):
                discovered.add(str(file_path))
                status = self.process_file(file_path, source_type, force_refresh, source_dir=source_dir_str)
                if status in result:
                    result[status].append(str(file_path))
                else:
                    result["skipped"].append(str(file_path))

        for document in self.doc_db.list_documents_under(str(source_dir)):
            if document["file_path"] not in discovered:
                self._delete_document(document["id"])
                result["deleted"].append(document["file_path"])

        return result

    def remove_directory(self, source_dir: Path) -> dict[str, list[str]]:
        """Remove indexed documents under a directory without deleting files."""
        result = {"deleted": []}
        for document in self.doc_db.list_documents_under(str(source_dir.resolve())):
            self._delete_document(document["id"])
            result["deleted"].append(document["file_path"])
        return result
    
    def process_file(self, file_path: Path, source_type: str, force_refresh: bool = False, source_dir: str = ""):
        """Process a single file.

        If a plugin is registered for *source_type*, the file is routed
        through the plugin's ``load_document()`` which handles EXIF, tags,
        companion descriptions, etc.  Otherwise generic text extraction is
        used.
        """
        if self.vector_db is None:
            raise RuntimeError("vector_db must be assigned before processing documents")

        # ── Plugin routing ──────────────────────────────────────────────
        # plugin_type in plugins.json = source_type in the KB dropdown
        if source_type in self._plugin_backed_types and self.plugin_registry is not None:
            plugin = self.plugin_registry.get_plugin(source_type)
            if plugin is not None and plugin.validate_config():
                return self._process_with_plugin(file_path, plugin, source_type, force_refresh, source_dir)

        return self._process_generic(file_path, source_type, force_refresh, source_dir)

    def _process_generic(self, file_path: Path, source_type: str, force_refresh: bool, source_dir: str = "") -> str:
        """Generic text extraction — fallback when no plugin handles the file."""
        # 1. Extract text based on file type
        raw_text = self._extract_text(file_path)
        # context.md/context.txt are small metadata files — always index them
        is_context_file = file_path.name.lower() in ("context.md", "context.txt")
        if not raw_text or (len(raw_text.strip()) < 50 and not is_context_file):
            print(f"Skipping (too short): {file_path}")
            return "skipped"
        
        # 2. Basic cleaning (remove excessive whitespace, etc.)
        cleaned_text = self._clean_text(raw_text)
        
        # 3. Detect language (quick heuristic)
        detected_lang = self._detect_language(cleaned_text[:500])
        
        # 4. Generate file-level metadata
        try:
            rel_path = str(file_path.relative_to(self.config.kb_root))
        except ValueError:
            rel_path = str(file_path)
        doc_metadata = {
            "file_path": str(file_path),
            "file_name": file_path.name,
            "file_size_bytes": file_path.stat().st_size,
            "source_type": source_type,
            "source_dir": source_dir,
            "file_type": classify_file_type(file_path),
            "detected_language": detected_lang,
            "file_hash": hashlib.md5(cleaned_text.encode()).hexdigest(),
            "processed_at": datetime.now().isoformat(),
            "relative_path": rel_path,
        }

        existing = self.doc_db.get_document(str(file_path))
        if (
            not force_refresh
            and existing
            and existing["file_hash"] == doc_metadata["file_hash"]
            and existing["source_type"] == source_type
            and self._has_vector_document(existing["id"])
        ):
            return "unchanged"

        self._store_document(
            content=cleaned_text,
            doc_metadata=doc_metadata,
            plugin_metadata={},
        )

        print(f"✓ Processed {file_path.name}")
        return "changed" if existing else "new"

    def _process_plugin_document(
        self,
        plugin_document: PluginDocument,
        plugin_id: str,
        source_dir: str = "",
        force_refresh: bool = False,
    ) -> str:
        """Store a plugin document, skipping it when already indexed.

        Content-hash dedupe: if SQLite already has this file with the
        same hash and its vector chunks exist, do nothing.  Returns
        ``"unchanged"``, ``"changed"`` or ``"new"`` so batch sweeps
        (email cache sync, provider jobs) report real work instead of
        re-embedding the whole corpus every cycle.  ``force_refresh``
        bypasses the check for explicit reprocess requests.
        """
        file_hash = hashlib.md5(plugin_document.content.encode()).hexdigest()
        doc_metadata = {
            "file_path": str(plugin_document.file_path),
            "file_name": plugin_document.file_name,
            "source_type": plugin_document.source_type,
            "source_dir": source_dir,
            "file_type": classify_file_type(
                plugin_document.file_path,
                plugin_document.plugin_metadata.get("mime_type"),
            ),
            "plugin_id": plugin_id,
            "file_size_bytes": plugin_document.file_size_bytes,
            "detected_language": plugin_document.detected_language,
            "file_hash": file_hash,
            "processed_at": plugin_document.processed_at.isoformat(),
        }

        existing = self.doc_db.get_document(str(plugin_document.file_path))
        if (
            not force_refresh
            and existing
            and existing["file_hash"] == file_hash
            and self._has_vector_document(existing["id"])
        ):
            return "unchanged"

        self._store_document(
            content=plugin_document.content,
            doc_metadata=doc_metadata,
            plugin_metadata=plugin_document.plugin_metadata,
        )
        return "changed" if existing else "new"

    def _process_with_plugin(
        self,
        file_path: Path,
        plugin: "DocumentPlugin",
        plugin_id: str,
        force_refresh: bool,
        source_dir: str = "",
    ) -> str:
        """Process a file through a plugin and store the result.

        Only routes files the plugin actually handles (e.g. images for
        photo_album, audio for music).  Other files (context.txt, etc.)
        fall through to generic text extraction.
        """
        plugin_result = plugin.process_file(file_path)
        if plugin_result is None:
            return self._process_generic(file_path, "mixed", force_refresh, source_dir)
        if isinstance(plugin_result, PluginSkip):
            if plugin_result.reason:
                print(f"  ↳ Skipping {file_path.name}: {plugin_result.reason}")
            return "skipped"
        plugin_doc = plugin_result

        # Unchanged check (hash + vector chunks) lives in
        # _process_plugin_document so every ingest path dedupes the same way.
        status = self._process_plugin_document(
            plugin_doc, plugin_id, source_dir, force_refresh=force_refresh
        )
        if status != "unchanged":
            print(f"✓ Processed {file_path.name} (via {plugin_id})")
        return status

    def _store_document(self, content: str, doc_metadata: dict, plugin_metadata: dict):
        """Replace a document's prior index entries and write its current chunks."""
        old_docs = self.doc_db.get_document_by_path(doc_metadata["file_path"])
        for old_doc_id in old_docs:
            self._delete_document(old_doc_id)
        
        doc_id = self.doc_db.insert_document(doc_metadata)
        if plugin_metadata:
            self.doc_db.insert_plugin_metadata(doc_id, plugin_metadata)

        chunks = self._chunk_content(content, doc_id, doc_metadata)
        for chunk in chunks:
            chunk["metadata"].update(self._vector_metadata(plugin_metadata))
            self._add_vector_document(chunk)
        
        print(f"✓ Processed {doc_metadata['file_name']} into {len(chunks)} chunks")

    def _delete_document(self, doc_id: int) -> None:
        self.vector_db.delete(where={"doc_id": {"$eq": doc_id}})
        self.doc_db.delete_document(doc_id)

    def purge_documents_with_prefix(self, *prefixes: str) -> int:
        r"""Remove documents (rows + vectors) whose file_path starts with a prefix.

        Used to migrate legacy virtual mail paths (``gmail:\...``,
        ``outlook:\...``) after mail fetchers began materializing real
        ``.eml`` files in the shared cache.  Idempotent.
        """
        if self.vector_db is None:
            raise RuntimeError("vector_db must be assigned before purging documents")
        removed = 0
        for prefix in prefixes:
            for document in self.doc_db.list_documents_with_prefix(prefix):
                logger.info("Purging legacy document: %s", document["file_path"])
                self._delete_document(document["id"])
                removed += 1
        return removed

    def _has_vector_document(self, doc_id: int) -> bool:
        """Detect partially indexed documents so a failed write can self-heal."""
        if hasattr(self.vector_db, "get"):
            result = self.vector_db.get(where={"doc_id": doc_id}, limit=1)
            return bool(result.get("ids"))
        if hasattr(self.vector_db, "items"):
            return any(
                metadata.get("doc_id") == doc_id
                for _, (_, metadata) in self.vector_db.items.items()
            )
        return True

    def _add_vector_document(self, chunk: dict) -> None:
        """Use the native Chroma API while retaining compatibility with test fakes."""
        if hasattr(self.vector_db, "add"):
            self.vector_db.add(
                ids=[chunk["id"]],
                documents=[chunk["content"]],
                metadatas=[chunk["metadata"]],
            )
            return
        self.vector_db.add_documents(
            ids=[chunk["id"]],
            documents=[chunk["content"]],
            metadatas=[chunk["metadata"]],
        )

    @staticmethod
    def _vector_metadata(plugin_metadata: dict) -> dict:
        """Keep Chroma metadata scalar while richer values remain in SQLite."""
        return {
            key: value
            for key, value in plugin_metadata.items()
            if isinstance(value, (str, int, float, bool)) or value is None
        }
    
    def _extract_text(self, file_path: Path) -> str:
        """Extract text from various file types"""
        suffix = file_path.suffix.lower()
        
        if suffix == ".md":
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        
        elif suffix == ".txt":
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        
        elif suffix in (".html", ".htm"):
            from src.ingestion.conversion import convert, ContentType
            with open(file_path, 'r', encoding='utf-8') as f:
                return convert(ContentType.HTML, ContentType.MARKDOWN, f.read())
        
        elif suffix == ".pdf":
            from src.ingestion.conversion import convert, ContentType
            try:
                return convert(ContentType.PDF, ContentType.MARKDOWN, file_path)
            except Exception:
                return ""
        
        elif suffix in (".png", ".jpg", ".jpeg"):
            from src.ingestion.conversion import convert, ContentType
            try:
                return convert(ContentType.IMAGE, ContentType.MARKDOWN, file_path)
            except Exception:
                # No EXIF data, corrupt image, etc. — keep a linked-resource placeholder
                return f"[Image: {file_path.name}]"
        
        elif suffix in (".mp3", ".flac", ".m4a", ".aac", ".mp4", ".ogg", ".opus", ".wma"):
            from src.ingestion.conversion import convert, ContentType
            try:
                return convert(ContentType.AUDIO, ContentType.MARKDOWN, file_path)
            except Exception:
                return f"[Audio: {file_path.name}]"
        
        elif suffix in (".eml", ".msg"):
            from src.ingestion.conversion import convert, ContentType
            try:
                return convert(ContentType.EMAIL, ContentType.MARKDOWN, file_path)
            except Exception:
                return f"[Email: {file_path.name}]"
        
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
        - Use email-specific chunker for email source types
        - Respect paragraph boundaries
        - Keep context overlap
        - Generate chunk IDs
        """
        chunks = []
        
        # Use email-aware chunker for email content
        source_type = doc_metadata.get("source_type", "")
        if source_type == "email":
            blocks = chunk_email_thread(text, chunk_size=chunk_size)
        else:
            blocks = chunk_text(text, chunk_size=chunk_size)
        
        chunk_index = 0
        
        for block in blocks:
            chunk_id = f"{doc_id}_{chunk_index}"
            chunks.append({
                "id": chunk_id,
                "content": block,
                "metadata": {
                    **doc_metadata,
                    "chunk_index": chunk_index,
                    "doc_id": doc_id
                }
            })
            chunk_index += 1
        
        return chunks
    
    def _should_process(self, file_path: Path) -> bool:
        """Decide if file should be processed"""
        supported = {'.md', '.txt', '.html', '.htm', '.pdf', '.png', '.jpg', '.jpeg',
                     '.mp3', '.flac', '.m4a', '.aac', '.mp4', '.ogg', '.opus', '.wma',
                     '.eml', '.msg'}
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
        