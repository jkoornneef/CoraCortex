"""
Google Drive / Docs ingestion plugin.

Fetches files from Google Drive via the Drive API v3 and yields them as
:class:`PluginDocument` instances for the ingestion pipeline.  Supports:

- Google Docs → exported as HTML → converted to Markdown
- Google Sheets → exported as CSV → converted to Markdown tables
- Google Slides → exported as text → converted to Markdown
- PDFs in Drive → uses existing PDF converter
- Any file with a readable MIME type → exported as plain text or HTML

Parameters come from two places:

1. ``google_workspace.drive`` in ``app.yaml`` — the authoritative scope.
   It is injected at activation time in ``main.py`` and overrides the
   class defaults below (the same source as ``drive_enabled`` and
   ``sync_interval_minutes``).
2. ``ingestion_plugins.json`` — plugin identity only (``source_type``, ``tools``,
   ``model_requirements``).  Scope keys (``folder_ids``, ``file_types``,
   ``max_file_size_mb``) live solely in ``app.yaml``; the class defaults
   below cover anything ``app.yaml`` leaves empty.

.. code-block:: json

    {
        "google_drive": {
            "plugin_type": "google_drive",
            "enabled": true,
            "config": {
                "source_type": "google_drive"
            }
        }
    }

``file_types`` accepts ``document``, ``spreadsheet``, ``presentation``,
``pdf``, ``image`` and ``audio`` — a Drive folder is ingested like any
other loose folder of mixed files: each file goes through the shared
per-file dispatch in ``src/ingestion/content_extract.py`` (the same one
local folders and OneDrive use), and formats with no converter are
skipped rather than indexed as garbage.

``folder_ids`` accepts Drive folder IDs *or* folder display names;
names are resolved to IDs lazily on the first sync.
"""

from __future__ import annotations

import io
import json
import logging
import re
from pathlib import Path
from typing import Generator

from googleapiclient.discovery import Resource

from src.plugins.base import DocumentPlugin, PluginDocument, PluginSkip
from src.plugins.tool_policy import PluginToolPolicy
from src.core.shutdown import is_shutdown_requested
from src.ingestion.content_extract import extract_content, is_image
from src.ingestion.image_enrich import ImageEnrichmentMixin, enrich_image_markdown

logger = logging.getLogger(__name__)

# Google MIME types we support
SUPPORTED_MIME_TYPES: dict[str, str] = {
    "application/vnd.google-apps.document": "gdoc",
    "application/vnd.google-apps.spreadsheet": "gsheet",
    "application/vnd.google-apps.presentation": "gslide",
    "application/pdf": "pdf",
    "text/plain": "text",
    "text/markdown": "text",
    "text/html": "html",
}

# File type filter → MIME type prefixes
FILE_TYPE_FILTERS: dict[str, list[str]] = {
    "document": [
        "application/vnd.google-apps.document",
        "application/msword",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "text/plain",
        "text/markdown",
        "text/html",
    ],
    "spreadsheet": [
        "application/vnd.google-apps.spreadsheet",
        "application/vnd.ms-excel",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "text/csv",
    ],
    "presentation": [
        "application/vnd.google-apps.presentation",
        "application/vnd.ms-powerpoint",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ],
    "pdf": [
        "application/pdf",
    ],
    # Opt-in: loose folders of mixed files (images → exif, audio → tags)
    "image": [
        "image/jpeg",
        "image/png",
        "image/gif",
        "image/webp",
        "image/bmp",
        "image/tiff",
        "image/svg+xml",
    ],
    "audio": [
        "audio/mpeg",
        "audio/mp4",
        "audio/x-m4a",
        "audio/flac",
        "audio/wav",
        "audio/x-wav",
        "audio/ogg",
        "audio/aac",
        "audio/x-ms-wma",
    ],
}

_FOLDER_MIME = "application/vnd.google-apps.folder"
# Drive file IDs are 25+ chars of [A-Za-z0-9_-].  Used only as a caching
# hint — see _resolve_folder_ref(), which always tries a name lookup first.
_DRIVE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{25,}$")


def _looks_like_drive_id(value: str) -> bool:
    """Heuristic: *value* is probably a Drive file ID, not a folder name."""
    return bool(_DRIVE_ID_RE.match(value))


class GoogleDrivePlugin(ImageEnrichmentMixin, DocumentPlugin):
    """Plugin for ingesting Google Drive files via the Drive API.

    Parameters
    ----------
    config:
        Plugin configuration dict:

        - ``drive_service``: Authenticated Drive API Resource (injected)
        - ``folder_ids``: Drive folder IDs *or* folder names to sync
          (empty = entire Drive).  Names are resolved to IDs on first
          sync and cached.
        - ``file_types``: List of file type filters (default: all)
        - ``max_file_size_mb``: Skip files larger than this (default: 25)
        - ``query``: Additional Drive query string
        - ``source_type``: Source type label (default: "google_drive")
    tool_policy:
        Optional tool/capability restrictions.
    """

    name = "google_drive"
    version = "1.0.0"
    description = "Google Drive / Docs ingestion plugin"

    def __init__(self, config: dict, tool_policy: PluginToolPolicy | None = None):
        super().__init__(config, tool_policy=tool_policy)

        self._drive: Resource | None = config.get("drive_service")
        self.folder_ids: list[str] = config.get("folder_ids", [])
        self.file_types: list[str] = config.get("file_types", ["document", "spreadsheet", "presentation", "pdf"])
        self.max_file_size_bytes: int = config.get("max_file_size_mb", 25) * 1024 * 1024
        self.query: str = config.get("query", "")
        self.source_type: str = config.get("source_type", "google_drive")
        # Resolution state.  ``folder_ids`` stays as configured (raw refs)
        # so retries and get_sync_state() keep showing what the user wrote;
        # the resolved ID list is what _build_query() actually filters on.
        self._resolved_folder_ids: list[str] = []
        self._folder_id_cache: dict[str, list[str]] = {}

    def validate_config(self) -> bool:
        if self._drive is None:
            logger.warning(
                "GoogleDrivePlugin: no drive_service provided. "
                "Plugin will be inactive until a service is injected."
            )
            return False
        return True

    def _build_mime_query(self) -> str:
        """Build the MIME type filter portion of the Drive query."""
        mime_types: list[str] = []
        for ft in self.file_types:
            mime_types.extend(FILE_TYPE_FILTERS.get(ft, []))

        if not mime_types:
            return ""

        conditions = " or ".join(f"mimeType='{mt}'" for mt in mime_types)
        return f"({conditions})"

    def _build_query(self) -> str:
        """Build the full Drive API query string."""
        parts: list[str] = []

        # Always exclude trashed files
        parts.append("trashed = false")

        # MIME type filter
        mime_query = self._build_mime_query()
        if mime_query:
            parts.append(mime_query)

        # Folder filter — prefer resolved IDs, fall back to the raw refs so
        # a direct _build_query() (or an unresolved name) still scopes the
        # query instead of widening it to the whole Drive.
        folder_refs = self._resolved_folder_ids or self.folder_ids
        if folder_refs:
            folder_conditions = " or ".join(
                f"'{fid}' in parents" for fid in folder_refs
            )
            parts.append(f"({folder_conditions})")

        # Additional user query
        if self.query:
            parts.append(self.query)

        return " and ".join(parts)

    def resolve_folder_ids(self) -> list[str]:
        """Resolve every ``folder_ids`` entry to Drive folder ID(s).

        Idempotent: resolved references are cached, so repeat sync cycles
        do not re-query the Drive API.  Called from
        :meth:`discover_documents` before the query is built.
        """
        if not self.folder_ids or self._drive is None:
            return self._resolved_folder_ids

        resolved: list[str] = []
        for ref in self.folder_ids:
            resolved.extend(self._resolve_folder_ref(str(ref)))

        seen: set[str] = set()
        unique: list[str] = []
        for fid in resolved:
            if fid not in seen:
                seen.add(fid)
                unique.append(fid)

        if unique != self._resolved_folder_ids:
            if self._resolved_folder_ids:
                logger.info(
                    "Google Drive folder scope: %s -> %s",
                    self._resolved_folder_ids, unique,
                )
            self._resolved_folder_ids = unique
        return self._resolved_folder_ids

    def _resolve_folder_ref(self, ref: str) -> list[str]:
        """Resolve one configured folder reference to Drive folder ID(s).

        ``folder_ids`` entries may be raw Drive folder IDs *or* folder
        display names — app.yaml configs almost always use names 
        (e.g., ``stock_portfolio``), while the API query needs IDs.  Every
        reference is looked up by name first, so even a long spaceless
        name that resembles an ID still resolves correctly; a miss simply
        falls back to treating the value as an ID.

        Failures deliberately keep the original value in the query: a
        folder filter matching nothing ingests nothing (recoverable),
        whereas dropping the filter would silently index the entire Drive.
        """
        cached = self._folder_id_cache.get(ref)
        if cached is not None:
            return cached
        if self._drive is None:
            return [ref]

        escaped = ref.replace("\\", "\\\\").replace("'", "\\'")
        query = (
            f"name = '{escaped}' and mimeType = '{_FOLDER_MIME}' "
            "and trashed = false"
        )
        try:
            result = self._drive.files().list(
                q=query,
                fields="files(id, name)",
                pageSize=10,
                corpora="user",
            ).execute()
        except Exception as exc:
            logger.warning("Could not resolve Drive folder %r: %s", ref, exc)
            return [ref]

        ids = [f["id"] for f in result.get("files", []) if f.get("id")]
        if ids:
            if len(ids) > 1:
                logger.warning(
                    "Drive folder name %r matches %d folders — syncing all: %s",
                    ref, len(ids), ids,
                )
            self._folder_id_cache[ref] = ids
            return ids

        # No folder with that name: either an ID already, or stale config.
        if _looks_like_drive_id(ref):
            self._folder_id_cache[ref] = [ref]
            logger.debug("Drive folder ref %r treated as a folder ID", ref)
        else:
            # Not cached — retried next cycle so a typo or a folder created
            # later still gets picked up without a restart.
            logger.warning(
                "Drive folder %r not found — keeping it in the query so "
                "nothing outside it is ingested (0 results until fixed).",
                ref,
            )
        return [ref]

    def discover_documents(self) -> Generator[Path, None, None]:
        """Discover Google Drive files as virtual paths.

        Uses the scheme ``gdrive://<file_id>`` for virtual path resolution.
        """
        if self._drive is None:
            return

        if not self.folder_ids:
            logger.warning(
                "Google Drive: folder_ids is empty — scanning the ENTIRE Drive. "
                "Set google_workspace.drive.folder_ids in app.yaml to scope it."
            )
        else:
            self.resolve_folder_ids()

        query = self._build_query()
        page_token = None

        try:
            while True:
                if is_shutdown_requested():
                    # Discovery persists no page cursor — dropping out here
                    # just resumes next cycle from the first page.
                    logger.info("Google Drive discovery stopped — shutdown requested")
                    break
                kwargs: dict = {
                    "q": query,
                    "fields": "nextPageToken, files(id, name, mimeType, size, modifiedTime)",
                    "pageSize": 100,
                    "corpora": "user",
                }
                if page_token:
                    kwargs["pageToken"] = page_token

                result = self._drive.files().list(**kwargs).execute()

                for file_info in result.get("files", []):
                    file_id = file_info.get("id")
                    if not file_id:
                        continue

                    # Check file size
                    file_size = int(file_info.get("size", 0))
                    if file_size > self.max_file_size_bytes:
                        logger.debug(
                            "Skipping %s (%d bytes > limit)",
                            file_info.get("name"), file_size,
                        )
                        continue

                    yield Path(f"gdrive://{file_id}")

                page_token = result.get("nextPageToken")
                if not page_token:
                    break

        except Exception as exc:
            logger.error("Google Drive file discovery failed: %s", exc)

    def load_document(self, file_path: Path) -> PluginDocument | PluginSkip:
        """Load a Google Drive file as a :class:`PluginDocument`.

        Returns :class:`PluginSkip` when the payload cannot become text
        (unsupported format, failed conversion) so nothing is indexed.
        """
        file_id = file_path.name  # "gdrive://<id>" → "<id>"

        if self._drive is None:
            raise RuntimeError("Drive service not configured")

        # Get file metadata
        file_meta = (
            self._drive.files()
            .get(
                fileId=file_id,
                fields="id, name, mimeType, size, modifiedTime, createdTime",
            )
            .execute()
        )

        mime_type = file_meta.get("mimeType", "")
        file_name = file_meta.get("name", "unknown")
        modified = file_meta.get("modifiedTime", "")

        print(f"? Processing {file_name}...")

        # Export the file content based on type
        content = self._export_file(file_id, mime_type, file_name)
        if content is None or not content.strip():
            return PluginSkip(
                f"no readable text extracted ({mime_type or 'unknown type'})"
            )

        return PluginDocument(
            file_path=file_path,
            content=content,
            source_type=self.source_type,
            plugin_metadata={
                "file_id": file_id,
                "file_name": file_name,
                "mime_type": mime_type,
                "modified_time": modified,
                "created_time": file_meta.get("createdTime", ""),
                "file_size": file_meta.get("size", "0"),
            },
            file_name=file_name,
            file_size_bytes=int(file_meta.get("size", 0)),
            detected_language="en",
        )

    def _export_file(
        self, file_id: str, mime_type: str, file_name: str = "unknown"
    ) -> str | None:
        """Export a Google Drive file to readable text content.

        Google-native formats need the Drive export API; everything else
        (pdf, images, audio, text, …) goes through the same per-file
        dispatch as local folder and OneDrive ingest.  Returns ``None``
        when no text can be extracted.
        """
        # Google Workspace files need special export
        if mime_type == "application/vnd.google-apps.document":
            return self._export_gdoc(file_id)
        elif mime_type == "application/vnd.google-apps.spreadsheet":
            return self._export_gsheet(file_id)
        elif mime_type == "application/vnd.google-apps.presentation":
            return self._export_gslide(file_id)

        # Shared dispatch: txt/md/html, pdf→md, image→exif, audio→tags,
        # eml→md; unsupported formats come back as None → PluginSkip.
        try:
            payload = self._download_bytes(file_id)
        except Exception as exc:
            logger.warning("Failed to download %s: %s", file_name, exc)
            return None

        content = extract_content(
            payload, file_name=file_name, mime_type=mime_type
        )

        # Optional LLM describe/OCR for images (per-scope options from
        # app.yaml: ingestion.images + google_workspace.drive block).
        # Runs even when EXIF extraction was empty — a description alone
        # still makes the photo searchable.
        if is_image(mime_type, file_name) and self.enrich_options.enabled:
            content = enrich_image_markdown(
                content or "",
                payload,
                options=self.enrich_options,
                lock=self._resource_lock,
                file_name=file_name,
                context=f"Google Drive path: {file_name}",
                vision_allowed=self.tool_policy.model_vision,
                subagents=getattr(self, "_subagents", None),
            )

        if content is None or not content.strip():
            return None
        return content

    def _export_gdoc(self, file_id: str) -> str:
        """Export a Google Doc as HTML (will be converted to MD later)."""
        try:
            request = self._drive.files().export_media(
                fileId=file_id,
                mimeType="text/html",
            )
            content = io.BytesIO()
            downloader = _get_downloader(request, content)
            downloader.next_chunk()
            return content.getvalue().decode("utf-8", errors="replace")
        except Exception as exc:
            logger.warning("Failed to export Google Doc %s: %s", file_id, exc)
            return f"[Error exporting document: {exc}]"

    def _export_gsheet(self, file_id: str) -> str:
        """Export a Google Sheet as CSV."""
        try:
            request = self._drive.files().export_media(
                fileId=file_id,
                mimeType="text/csv",
            )
            content = io.BytesIO()
            downloader = _get_downloader(request, content)
            downloader.next_chunk()
            return content.getvalue().decode("utf-8", errors="replace")
        except Exception as exc:
            logger.warning("Failed to export Google Sheet %s: %s", file_id, exc)
            return f"[Error exporting spreadsheet: {exc}]"

    def _export_gslide(self, file_id: str) -> str:
        """Export a Google Slides presentation as plain text."""
        try:
            request = self._drive.files().export_media(
                fileId=file_id,
                mimeType="text/plain",
            )
            content = io.BytesIO()
            downloader = _get_downloader(request, content)
            downloader.next_chunk()
            return content.getvalue().decode("utf-8", errors="replace")
        except Exception as exc:
            logger.warning("Failed to export Google Slide %s: %s", file_id, exc)
            return f"[Error exporting presentation: {exc}]"

    def _download_bytes(self, file_id: str) -> bytes:
        """Download a Drive file without converting binary content to text."""
        request = self._drive.files().get_media(fileId=file_id)
        content = io.BytesIO()
        downloader = _get_downloader(request, content)
        downloader.next_chunk()
        return content.getvalue()

    def get_sync_state(self) -> dict:
        """Return current sync state for monitoring."""
        return {
            "plugin": self.name,
            "folder_ids": self._resolved_folder_ids or self.folder_ids,
            "file_types": self.file_types,
            "max_file_size_mb": self.max_file_size_bytes // (1024 * 1024),
        }


def _get_downloader(request: Any, content: io.BytesIO) -> Any:
    """Create a chunk-aware downloader for Drive file export/download."""
    from googleapiclient.http import MediaIoBaseDownload
    return MediaIoBaseDownload(content, request, chunksize=1024 * 1024)
