# src/ingestion/generic_processor.py

from pathlib import Path
from typing import Optional
import os
import hashlib
import logging
from datetime import datetime
from src.config import AppConfig
# NOTE (plan Phase 3, TASK-017): the ``ModelRouter`` import that used to
# live here fed a dead ``ModelRouter(config)`` construction — a side door
# bypassing the app router, the resource lock and the capability resolver.
# Removed.  Ingest LLM calls belong on ``llm_call`` with
# ``ingest_profile()`` + INGEST_CALL_DEFAULTS (see src/llm/model_routing/).
from src.database.schema import DocumentDB
from src.ingestion.chunking import chunk_text, chunk_email_thread
from src.ingestion.image_enrich import ImageEnrichOptions, enrich_image_markdown
from src.ingestion.attachment_images import ImageDisposition, decide_image
from src.ingestion.attachment_store import build_lineage_key, store_attachment
from src.ingestion.pdf_ocr import ocr_image
from src.ingestion.email_utils import (
    extract_attachments,
    is_email_too_old,
    parse_email,
    parse_email_date,
    peek_email_date,
)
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

# Bitmap image suffixes (SVG is XML text and is not routed here).
_IMAGE_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".tiff", ".tif",
    ".heic", ".bmp",
}


def classify_file_type(file_path: Path, mime_type: str | None = None) -> str:
    """Return a content category from the path, falling back to MIME type.

    Unknown extensions and MIME types return ``"other"`` so the field is
    always present.  MIME fallback supports virtual plugin paths.
    """
    file_type = _EXTENSION_TO_TYPE.get(file_path.suffix.lower())
    if file_type:
        return file_type
    return _MIME_TO_TYPE.get((mime_type or "").lower(), "other")


def _file_mtime(path: Path) -> datetime | None:
    """Naive mtime of *path*, or ``None`` when the file is gone."""
    try:
        return datetime.fromtimestamp(path.stat().st_mtime)
    except OSError:
        return None


def _email_age_exceeded(
    date_str: str | None,
    path: Path,
    max_age_days: int,
    now: datetime,
) -> bool:
    """Age decision for one email: Date header, falling back to file mtime.

    Fail-open: when there is no usable date (header unparseable *and*
    file gone) the message is kept.
    """
    when = parse_email_date(date_str) if date_str else None
    if when is None:
        when = _file_mtime(path)
    if when is None:
        return False
    return is_email_too_old(when, max_age_days, now=now)


def _is_under(path: Path, roots: list[Path]) -> bool:
    """True when *path* lives inside any of *roots*."""
    try:
        resolved = path.resolve()
    except OSError:
        return False
    for root in roots:
        try:
            if resolved.is_relative_to(root.resolve()):
                return True
        except OSError:
            continue
    return False


def _is_image_attachment(attachment) -> bool:
    """True when an attachment part is a bitmap image.

    Checks the declared MIME type first, falling back to the filename
    extension because some senders mislabel parts (or omit the type
    entirely, leaving the generic ``application/octet-stream``).
    """
    if attachment.mime_type.startswith("image/"):
        return True
    return Path(attachment.filename or "").suffix.lower() in _IMAGE_SUFFIXES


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
        # NOTE (plan Phase 3, TASK-017): this class used to build its own
        # ``ModelRouter(config)`` here — a side door that bypassed the app
        # router, the resource lock and the capability resolver.  It was
        # never used (dead construction); document processing itself makes
        # no LLM calls.  Any future ingest LLM call must go through
        # ``llm_call`` with ``ingest_profile()`` + INGEST_CALL_DEFAULTS.
        self.doc_db = DocumentDB(config.metadata_db_path)
        self.vector_db = None  # Chroma, initialized separately
        self.plugin_registry = plugin_registry
        # Source types that have a matching plugin in the registry.
        # When a source_type has a plugin, files are routed through
        # the plugin's load_document() instead of generic text extraction.
        # plugin_type in ingestion_plugins.json = source_type in the KB dropdown.
        self._plugin_backed_types: set[str] = {"photo_album", "music_collection"}
        # Global image enrichment for LOOSE local files — images that are
        # not inside a registered photo_album root.  Installed by main.py
        # from app.yaml ``ingestion.images`` (most specific scope wins:
        # an album's own setting covers its own files, this covers the rest).
        self.image_enrich_options = ImageEnrichOptions()
        self._image_lock = None
        # Optional SubagentRunner.  When set, image enrichment runs as a
        # NEW subagent (fresh state, no memory writes) instead of a bare
        # llm_call.  None keeps the previous behaviour.
        self._subagents = None

    def set_image_enrichment(self, options: ImageEnrichOptions, lock=None,
                             subagents=None) -> None:
        """Install the global describe/OCR options, LLM lock, and subagent runner."""
        self.image_enrich_options = options
        self._image_lock = lock
        if subagents is not None:
            self._subagents = subagents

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
        keyed by ``new`` / ``changed`` / ``unchanged`` / ``skipped``
        (``skipped`` = explicit skips such as the email age gate).

        When the global shutdown flag is raised (SIGINT/SIGTERM), the
        sweep finishes the file it is on and stops; deferred documents
        are picked up by the next cycle after restart.
        """
        if self.plugin_registry is None:
            raise RuntimeError("plugin_registry must be assigned before processing plugins")

        plugin = self.plugin_registry.get_plugin(plugin_id)
        if plugin is None:
            raise ValueError(f"Plugin not found: {plugin_id}")

        counts: dict[str, int] = {"new": 0, "changed": 0, "unchanged": 0, "skipped": 0}
        for file_path in plugin.discover_documents():
            if is_shutdown_requested():
                logger.info(
                    "Shutdown requested — %s ingest stopped after %d document(s); "
                    "remainder deferred to next cycle",
                    plugin_id, sum(counts.values()),
                )
                break
            plugin_document = plugin.load_document(file_path)
            if isinstance(plugin_document, PluginSkip):
                # The plugin read/attempted the file but it cannot become
                # text (unsupported binary, failed conversion, …).  Count it
                # as skipped — never index a stub document.
                if plugin_document.reason:
                    logger.info(
                        "Skipping %s — %s",
                        file_path.name,
                        plugin_document.reason,
                    )
                counts["skipped"] += 1
                continue
            status = self._process_plugin_document(plugin_document, plugin_id)
            counts[status] = counts.get(status, 0) + 1
        return counts

    def reprocess_plugin_document(
        self, plugin_id: str, file_path: Path, *, force_refresh: bool = True
    ) -> str | None:
        """Reprocess a single document from a plugin, replacing old index entries.

        Returns the ingest status — ``"new"`` / ``"changed"`` /
        ``"unchanged"`` / ``"skipped"`` — or ``None`` when the plugin
        skipped the file outright.  Scheduled sweeps pass
        ``force_refresh=False`` to get content-hash dedupe (and use
        ``"new"`` to trigger side effects such as chat routing).

        ``force_refresh=True`` (default) always rewrites — what an explicit
        reprocess wants (e.g. chunking config changed since the last index).
        """
        if self.plugin_registry is None:
            raise RuntimeError("plugin_registry must be assigned before processing plugins")

        plugin = self.plugin_registry.get_plugin(plugin_id)
        if plugin is None:
            raise ValueError(f"Plugin not found: {plugin_id}")

        plugin_document = plugin.load_document(file_path)
        if isinstance(plugin_document, PluginSkip):
            logger.debug(
                "Not reprocessing %s — %s",
                file_path.name,
                plugin_document.reason or "plugin skipped file",
            )
            return None
        status = self._process_plugin_document(
            plugin_document, plugin_id, force_refresh=force_refresh
        )
        if status == "skipped":
            # Summaries already report the skipped total — keep the per-file
            # line quiet so a 90-day gate doesn't flood the console.
            logger.debug(
                "Not reprocessing %s — older than email.maximum_age_days=%d",
                file_path.name, self.config.email_max_age_days,
            )
        elif status in ("new", "changed"):
            logger.info(
                "%s %s from plugin %s",
                "Reprocessed" if force_refresh else "Ingested",
                file_path.name,
                plugin_id,
            )
        return status
    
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
        for current_dir, directory_names, file_names in os.walk(source_dir):
            directory_names[:] = [
                name for name in directory_names
                if name.casefold() != ".obsidian"
            ]
            for file_name in file_names:
                file_path = Path(current_dir) / file_name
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
        # plugin_type in ingestion_plugins.json = source_type in the KB dropdown
        if source_type in self._plugin_backed_types and self.plugin_registry is not None:
            plugin = self.plugin_registry.get_plugin(source_type)
            if plugin is not None and plugin.validate_config():
                return self._process_with_plugin(file_path, plugin, source_type, force_refresh, source_dir)

        return self._process_generic(file_path, source_type, force_refresh, source_dir)

    def _process_generic(self, file_path: Path, source_type: str, force_refresh: bool, source_dir: str = "") -> str:
        """Generic text extraction — fallback when no plugin handles the file."""
        # Email age gate for directory-synced .eml/.msg files (headers only)
        if classify_file_type(file_path) == "email" and self._is_email_file_too_old(file_path):
            logger.info(
                "Skipping %s — older than email.maximum_age_days=%d",
                file_path.name, self.config.email_max_age_days,
            )
            return "skipped"

        # 1. Extract text based on file type
        raw_text = self._extract_text(file_path)

        # 1b. Optional LLM describe/OCR for loose images (global scope —
        # collection plugins such as photo_album handle their own files).
        if (
            self.image_enrich_options.enabled
            and classify_file_type(file_path) == "image"
        ):
            enriched = enrich_image_markdown(
                raw_text or "",
                file_path,
                options=self.image_enrich_options,
                lock=self._image_lock,
                file_name=file_path.name,
                vision_allowed=True,
                subagents=getattr(self, "_subagents", None),
            )
            raw_text = enriched or raw_text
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
        # ── Email age gate (app.yaml: email.maximum_age_days) ───────────
        # Individual-message ingest: after MIME parse, before hashing,
        # chunking and embedding.  Every provider converges here — the
        # IMAP cache, Gmail and Outlook all produce .eml documents.
        if self._is_email_too_old(plugin_document):
            logger.debug(
                "Skipping %s — older than email.maximum_age_days=%d",
                plugin_document.file_name, self.config.email_max_age_days,
            )
            return "skipped"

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
        result = "changed" if existing else "new"

        # Attachments are handled after the parent email is stored so the
        # parent document id exists and can be recorded as provenance.
        if (
            classify_file_type(plugin_document.file_path) == "email"
            and self._attachments_enabled()
        ):
            try:
                self._ingest_attachments(plugin_document)
            except Exception as exc:  # never fail the email on attachments
                logger.warning(
                    "Attachment ingest failed for %s: %s",
                    plugin_document.file_path, exc,
                )
        return result

    # ── Email attachments ────────────────────────────────────────────────

    def _attachments_config(self):
        """The ``ingestion.email_attachments`` config, or ``None``."""
        return getattr(self.config, "email_attachments", None)

    def _attachments_enabled(self) -> bool:
        cfg = self._attachments_config()
        return bool(cfg is not None and getattr(cfg, "enabled", True))

    def _ingest_attachments(self, plugin_document: PluginDocument) -> dict[str, int]:
        """Extract, store and ingest the attachments of one email.

        Each attachment becomes its **own document**, routed through the
        same ``_process_generic`` path used by local folders, Google Drive
        and OneDrive.  That is deliberate: one conversion path means a new
        converter (or a policy fix) benefits every ingestion source at
        once, rather than email needing its own parallel parser.

        Provenance is carried in plugin metadata (``parent_email_*``) so a
        document can always be traced back to the message it arrived in,
        and revisions are linked through ``logical_doc_key`` +
        ``supersedes`` so an offer and its counter-offer stay related.
        """
        cfg = self._attachments_config()
        result = {"ingested": 0, "skipped": 0, "failed": 0, "superseded": 0}
        if cfg is None:
            return result

        eml_path = Path(plugin_document.file_path)
        max_bytes = int(getattr(cfg, "max_mb", 25) or 0) * 1024 * 1024
        attachments = extract_attachments(
            eml_path,
            max_bytes=max_bytes,
            include_inline=bool(getattr(cfg, "include_inline", True)),
        )
        if not attachments:
            return result

        parent = self._attachment_provenance(plugin_document)
        root = Path(getattr(cfg, "root", None) or "data/email_attachments")
        source_type = plugin_document.source_type
        image_cfg = getattr(cfg, "images", None)

        for attachment in attachments:
            if is_shutdown_requested():
                logger.debug("Shutdown requested — stopping attachment ingest")
                break
            try:
                status = self._ingest_one_attachment(
                    attachment,
                    root=root,
                    source_type=source_type,
                    parent=parent,
                    image_cfg=image_cfg,
                    versioning=bool(getattr(cfg, "versioning", True)),
                )
            except Exception as exc:
                logger.warning(
                    "Failed to ingest attachment %s: %s", attachment.filename, exc
                )
                result["failed"] += 1
                continue

            if status == "skipped":
                result["skipped"] += 1
            else:
                result["ingested"] += 1
                if status == "superseded":
                    result["superseded"] += 1

        logger.info(
            "Attachments for %s: %d ingested (%d superseded), %d skipped, %d failed",
            eml_path.name, result["ingested"], result["superseded"],
            result["skipped"], result["failed"],
        )
        return result

    def _attachment_provenance(self, plugin_document: PluginDocument) -> dict:
        """Parent-email fields recorded on every attachment document.

        Values are deliberately scalar so they survive the Chroma metadata
        filter in :meth:`_vector_metadata` and can be used to filter
        search results (e.g. "show me everything from this thread").
        """
        meta = plugin_document.plugin_metadata or {}
        return {
            "parent_email_path": str(plugin_document.file_path),
            "parent_email_message_id": str(
                meta.get("message_id") or meta.get("Message-ID") or ""
            ),
            "parent_email_subject": str(
                meta.get("subject") or plugin_document.file_name or ""
            ),
            "parent_email_sender": str(meta.get("sender") or meta.get("from") or ""),
            "parent_email_date": str(meta.get("date") or ""),
        }

    def _ingest_one_attachment(
        self,
        attachment,
        *,
        root: Path,
        source_type: str,
        parent: dict,
        image_cfg,
        versioning: bool,
    ) -> str:
        """Store and ingest a single attachment; return its status string.

        Returns ``"new"``, ``"unchanged"``, ``"superseded"``, or
        ``"skipped"``.  Images additionally pass the
        :mod:`src.ingestion.attachment_images` policy, which may reject the
        image outright as logo/spacer noise.
        """
        # ── Images: policy gate before any work ────────────────────────
        image_extra = ""
        if _is_image_attachment(attachment):
            decision = decide_image(
                attachment.payload,
                size_bytes=attachment.size_bytes,
                is_inline=attachment.is_inline,
                image_config=image_cfg,
            )
            if not decision.should_ingest:
                logger.debug(
                    "Skipping image attachment %s — %s",
                    attachment.filename, decision.reason,
                )
                return "skipped"
            image_extra = self._describe_image_attachment(attachment, decision)

        # ── Persist the original bytes (content-addressed) ─────────────
        stored = store_attachment(
            root, attachment.filename, attachment.payload, sha256=attachment.sha256
        )

        # ── Text extraction via the shared path ────────────────────────
        raw_text = self._extract_text(stored)
        if image_extra:
            raw_text = f"{raw_text}\n\n{image_extra}".strip() if raw_text else image_extra
        if not raw_text or len(raw_text.strip()) < 50:
            logger.debug(
                "Attachment %s produced no usable text — skipping", attachment.filename
            )
            return "skipped"

        cleaned = self._clean_text(raw_text)

        # ── Provenance + lineage metadata ──────────────────────────────
        metadata = dict(parent)
        metadata.update({
            "attachment_filename": attachment.filename,
            "attachment_mime": attachment.mime_type,
            "attachment_size_bytes": attachment.size_bytes,
            "content_sha256": attachment.sha256,
            "attachment_inline": 1 if attachment.is_inline else 0,
        })
        lineage_key = ""
        lineage_status = "new"
        if versioning:
            lineage_key = build_lineage_key(
                attachment.filename, parent.get("parent_email_sender", "")
            )
            metadata["logical_doc_key"] = lineage_key
        metadata["source_email_date"] = parent.get("parent_email_date", "")

        doc_metadata = {
            "file_path": str(stored),
            "file_name": attachment.filename,
            "file_size_bytes": attachment.size_bytes,
            "source_type": source_type,
            "source_dir": str(root),
            "file_type": classify_file_type(stored, attachment.mime_type),
            "detected_language": self._detect_language(cleaned[:500]),
            "file_hash": hashlib.md5(cleaned.encode()).hexdigest(),
            "processed_at": datetime.now().isoformat(),
            "plugin_id": "email_attachment",
        }

        existing = self.doc_db.get_document(str(stored))
        if (
            existing
            and existing["file_hash"] == doc_metadata["file_hash"]
            and self._has_vector_document(existing["id"])
        ):
            return "unchanged"

        # Siblings are read *before* this row is written, so the supersedes
        # pointer is known; the current/superseded flags are applied after,
        # once the document actually has a row to mark.
        previous_hash = ""
        if lineage_key:
            siblings = self.doc_db.find_lineage(lineage_key)
            if siblings:
                previous_hash = siblings[0].get("content_sha256", "")
                lineage_status = "superseded"
            if previous_hash:
                metadata[DocumentDB.SUPERSEDES_KEY] = previous_hash

        self._store_document(
            content=cleaned, doc_metadata=doc_metadata, plugin_metadata=metadata
        )

        if lineage_key:
            self._promote_revision(stored, lineage_key)
        return lineage_status

    def _promote_revision(self, stored: Path, lineage_key: str) -> None:
        """Mark the freshly stored attachment as the current revision.

        Must run *after* :meth:`_store_document` — the document row has to
        exist before its ``is_current`` flag can be written.  Every earlier
        revision in the family is demoted to ``is_current=0`` but stays
        indexed and searchable.
        """
        doc_id = self._document_id_for_path(str(stored))
        if doc_id is None:
            return
        self.doc_db.mark_lineage_current(lineage_key, doc_id)

    def _document_id_for_path(self, file_path: str) -> Optional[int]:
        ids = self.doc_db.get_document_by_path(file_path)
        return ids[0] if ids else None

    def _attachment_enrich_options(self):
        """Build enrichment options for email *attachments*.

        Attachments deliberately do NOT reuse ``self.image_enrich_options``.
        Those come from the global ``ingestion.images`` block, which is
        normally off (``describe: false``); reusing them would make
        ``email_attachments.images.describe_photos`` a silent no-op, because
        :func:`enrich_image_markdown` returns early when no enrichment is
        enabled.

        This resolves the attachment's own ``describe_photos`` / ``ocr``
        flags.  It does not carry a model: the describe call resolves
        ``models.vision_ingest`` like every other ingest vision call, so an
        attachment photo and a photo-album photo are described by the same
        model.  They used to be able to differ via ``vision_provider`` /
        ``vision_model`` here, but those keys were never read on the wired
        path — the route was hardcoded to ``vision`` — so the override
        existed only in the config.
        """
        cfg = self._attachments_config()
        image_cfg = getattr(cfg, "images", None)
        if image_cfg is None:
            return None

        return ImageEnrichOptions(
            # Only the *describe* path is a vision call; OCR uses the local
            # rapidocr engine, so it does not need the vision flags.
            describe=bool(getattr(image_cfg, "describe_photos", False)),
            ocr=bool(getattr(image_cfg, "ocr", False)),
            scope="email_attachment",
        )

    def _describe_image_attachment(self, attachment, decision) -> str:
        """Run OCR and/or a vision describe for one image attachment.

        OCR is cheap, local, and recovers text baked into images
        (screenshots of receipts, ad banners).  The vision call is the
        expensive one and only runs when :func:`decide_image` found
        photographic evidence, so ordinary corporate email never pays for it.

        Returns an empty string when nothing was produced, so the caller
        falls back to plain EXIF text.
        """
        sections: list[str] = []
        try:
            if decision.disposition in (
                ImageDisposition.OCR, ImageDisposition.DESCRIBE
            ):
                text = ocr_image(attachment.payload)
                if text:
                    sections.append(f"## OCR Text\n\n{text}")

            if decision.disposition is ImageDisposition.DESCRIBE:
                options = self._attachment_enrich_options()
                if options is None or not options.enabled:
                    logger.info(
                        "Image %s looks like a photo, but attachment vision "
                        "enrichment is off — set "
                        "ingestion.email_attachments.images.describe_photos "
                        "to true to describe attachment photos.",
                        attachment.filename,
                    )
                else:
                    described = enrich_image_markdown(
                        "", attachment.payload,
                        options=options,
                        lock=self._image_lock,
                        file_name=attachment.filename,
                        context=(
                            f"Email attachment. Subject: {attachment.filename}"
                        ),
                        vision_allowed=True,
                        subagents=getattr(self, "_subagents", None),
                    )
                    if described:
                        sections.append(described.strip())
        except Exception as exc:
            logger.debug("Image enrichment failed for %s: %s", attachment.filename, exc)
        return "\n\n".join(section for section in sections if section).strip()

    def _is_email_too_old(self, plugin_document: PluginDocument) -> bool:
        """True when an email document exceeds ``email.maximum_age_days``.

        Non-email documents and messages with a missing or unparseable
        Date header are never treated as too old (fail open: ingest
        rather than silently drop).
        """
        max_age = getattr(self.config, "email_max_age_days", 0) or 0
        if max_age <= 0:
            return False
        is_email = (
            classify_file_type(plugin_document.file_path) == "email"
            or plugin_document.source_type
            in ("email", "gmail", "outlook", "outlook_mail")
        )
        if not is_email:
            return False
        return is_email_too_old(
            plugin_document.plugin_metadata.get("date", ""), max_age
        )

    def _is_email_file_too_old(self, file_path: Path) -> bool:
        """Age gate for directory-synced ``.eml``/``.msg`` files.

        Reads only the Date header — no full MIME walk for files that
        are about to be skipped.
        """
        max_age = getattr(self.config, "email_max_age_days", 0) or 0
        if max_age <= 0:
            return False
        return is_email_too_old(peek_email_date(file_path), max_age)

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

        # Venue-extraction shadow queue (Phase 2 Tier 1): reached only for
        # documents this method actually stored — the callers' content-hash
        # dedupe returned "unchanged" before arriving here, so an unchanged
        # re-scan cannot re-enqueue. One INSERT, no embeddings, no LLM; a
        # queue problem must cost a missed extraction, never a failed ingest
        # (enqueue_document swallows its own errors).
        from src.ingestion.venue_extract import enqueue_document

        enqueue_document(
            getattr(self, "extract_queue", None),
            content=content,
            content_hash=str(doc_metadata.get("file_hash") or ""),
            doc_metadata=doc_metadata,
        )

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

    def purge_old_email_documents(
        self,
        max_age_days: int,
        cache_roots: list[str | Path] | tuple[str | Path, ...] = (),
    ) -> dict[str, int]:
        r"""Remove expired email from the RAG corpus (retention sweep).

        Idempotent two-pass purge, driven by the daily ``email-retention``
        task.  ``max_age <= 0`` disables it (zero counts).

        1. Unindex email documents whose Date header (plugin metadata,
           falling back to the file's mtime) exceeds ``max_age_days`` —
           vector chunks + SQLite rows are removed.
        2. Delete ``.eml`` files older than the same cutoff from
           *cache_roots*: both files belonging to removed documents and
           stale files the ingest age gate skipped (those would otherwise
           sit in the cache forever, never to be ingested).

        Files outside *cache_roots* (e.g. ``.eml`` in a user-managed KB
        folder) are unindexed but never deleted from disk.  Missing or
        unparseable dates fail open — the message is kept.
        """
        if max_age_days <= 0:
            return {"documents": 0, "files": 0}
        if self.vector_db is None:
            raise RuntimeError("vector_db must be assigned before purging documents")

        roots = [Path(root) for root in cache_roots]
        now = datetime.now()
        removed_docs = 0
        removed_files = 0

        # Pass 1 — unindex expired email documents
        for document in self.doc_db.list_email_documents():
            doc_id = document["id"]
            file_path = Path(document["file_path"])
            date_str = self.doc_db.get_plugin_metadata(doc_id).get("date", "")
            if not _email_age_exceeded(date_str, file_path, max_age_days, now):
                continue
            logger.info("Email retention: unindexing %s", document["file_path"])
            self._delete_document(doc_id)
            removed_docs += 1
            if file_path.suffix.lower() == ".eml" and _is_under(file_path, roots):
                removed_files += self._unlink_quietly(file_path)

        # Pass 2 — sweep the managed caches (covers never-indexed files)
        for root in roots:
            if not root.exists():
                continue
            for eml_file in root.rglob("*.eml"):
                if not eml_file.is_file():
                    continue
                if not _email_age_exceeded(
                    peek_email_date(eml_file), eml_file, max_age_days, now
                ):
                    continue
                logger.info("Email retention: deleting cached %s", eml_file)
                removed_files += self._unlink_quietly(eml_file)

        return {"documents": removed_docs, "files": removed_files}

    @staticmethod
    def _unlink_quietly(path: Path) -> int:
        """Delete *path*; returns 1 on success, 0 when absent or failed."""
        try:
            if not path.is_file():
                return 0
            path.unlink()
            return 1
        except OSError as exc:
            logger.warning("Email retention: could not delete %s: %s", path, exc)
            return 0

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
        """Extract text from a local file via the shared per-file dispatch.

        A local loose folder, a Google Drive folder and a OneDrive folder
        are the same problem — a directory of mixed files — so all three go
        through ``src/ingestion/content_extract.py`` (txt/md/csv, html→md,
        pdf→md, image→exif, audio→tags, eml→md; anything without a
        registered converter yields ``""`` and is dropped by the
        too-short gate below).
        """
        from src.ingestion.content_extract import extract_content

        return extract_content(file_path, file_name=file_path.name) or ""
    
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
        