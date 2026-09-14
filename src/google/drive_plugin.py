"""
Google Drive / Docs ingestion plugin.

Fetches files from Google Drive via the Drive API v3 and yields them as
:class:`PluginDocument` instances for the ingestion pipeline.  Supports:

- Google Docs → exported as HTML → converted to Markdown
- Google Sheets → exported as CSV → converted to Markdown tables
- Google Slides → exported as text → converted to Markdown
- PDFs in Drive → uses existing PDF converter
- Any file with a readable MIME type → exported as plain text or HTML

Parameters are configured via ``plugins.json``:

.. code-block:: json

    {
        "google_drive": {
            "plugin_type": "google_drive",
            "enabled": true,
            "config": {
                "folder_ids": [],
                "file_types": ["document", "spreadsheet", "presentation", "pdf"],
                "max_file_size_mb": 25,
                "sync_enabled": true
            }
        }
    }
"""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Generator

from googleapiclient.discovery import Resource

from src.plugins.base import DocumentPlugin, PluginDocument
from src.plugins.tool_policy import PluginToolPolicy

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
}


class GoogleDrivePlugin(DocumentPlugin):
    """Plugin for ingesting Google Drive files via the Drive API.

    Parameters
    ----------
    config:
        Plugin configuration dict:

        - ``drive_service``: Authenticated Drive API Resource (injected)
        - ``folder_ids``: List of Drive folder IDs to sync (empty = all)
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

        # Folder filter
        if self.folder_ids:
            folder_conditions = " or ".join(
                f"'{fid}' in parents" for fid in self.folder_ids
            )
            parts.append(f"({folder_conditions})")

        # Additional user query
        if self.query:
            parts.append(self.query)

        return " and ".join(parts)

    def discover_documents(self) -> Generator[Path, None, None]:
        """Discover Google Drive files as virtual paths.

        Uses the scheme ``gdrive://<file_id>`` for virtual path resolution.
        """
        if self._drive is None:
            return

        query = self._build_query()
        page_token = None

        try:
            while True:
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

    def load_document(self, file_path: Path) -> PluginDocument:
        """Load a Google Drive file and return a PluginDocument."""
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

        # Export the file content based on type
        content = self._export_file(file_id, mime_type)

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

    def _export_file(self, file_id: str, mime_type: str) -> str:
        """Export a Google Drive file to readable text content."""
        # Google Workspace files need special export
        if mime_type == "application/vnd.google-apps.document":
            return self._export_gdoc(file_id)
        elif mime_type == "application/vnd.google-apps.spreadsheet":
            return self._export_gsheet(file_id)
        elif mime_type == "application/vnd.google-apps.presentation":
            return self._export_gslide(file_id)

        # For other files, try to download as text
        return self._download_as_text(file_id)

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

    def _download_as_text(self, file_id: str) -> str:
        """Download a file as text content."""
        try:
            request = self._drive.files().get_media(fileId=file_id)
            content = io.BytesIO()
            downloader = _get_downloader(request, content)
            downloader.next_chunk()
            return content.getvalue().decode("utf-8", errors="replace")
        except Exception as exc:
            logger.warning("Failed to download file %s: %s", file_id, exc)
            return f"[Error downloading file: {exc}]"

    def get_sync_state(self) -> dict:
        """Return current sync state for monitoring."""
        return {
            "plugin": self.name,
            "folder_ids": self.folder_ids,
            "file_types": self.file_types,
            "max_file_size_mb": self.max_file_size_bytes // (1024 * 1024),
        }


def _get_downloader(request: Any, content: io.BytesIO) -> Any:
    """Create a chunk-aware downloader for Drive file export/download."""
    from googleapiclient.http import MediaIoBaseDownload
    return MediaIoBaseDownload(content, request, chunksize=1024 * 1024)
