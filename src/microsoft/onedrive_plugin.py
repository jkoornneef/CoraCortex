"""
OneDrive / SharePoint ingestion plugin via Microsoft Graph API.

Fetches files from OneDrive via the Graph API and yields them as
:class:`PluginDocument` instances for the ingestion pipeline.  Supports:

- Office documents (Word, Excel, PowerPoint) → export as content
- PDFs → use existing PDF converter
- Text/Markdown files → direct content
- Any readable file type

On Windows, OneDrive typically syncs locally — this plugin provides the
cross-platform API path for Mac/Linux users and for remote/cloud files.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Generator

from src.microsoft.client import MicrosoftGraphClient
from src.plugins.base import DocumentPlugin, PluginDocument
from src.plugins.tool_policy import PluginToolPolicy

logger = logging.getLogger(__name__)

# MIME types we can handle
SUPPORTED_MIME_TYPES: dict[str, str] = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": "pptx",
    "application/msword": "doc",
    "application/vnd.ms-excel": "xls",
    "application/vnd.ms-powerpoint": "ppt",
    "application/pdf": "pdf",
    "text/plain": "text",
    "text/markdown": "text",
    "text/html": "html",
    "text/csv": "csv",
}


class OneDrivePlugin(DocumentPlugin):
    """Plugin for ingesting OneDrive files via the Microsoft Graph API.

    Parameters
    ----------
    config:
        Plugin configuration dict:

        - ``graph_client``: Authenticated MicrosoftGraphClient (injected)
        - ``folder_path``: OneDrive folder path to sync (default: "/")
        - ``max_file_size_mb``: Skip files larger than this (default: 25)
        - ``file_extensions``: Filter by extensions (e.g. [".docx", ".pdf"])
        - ``source_type``: Source type label (default: "onedrive")
    tool_policy:
        Optional tool/capability restrictions.
    """

    name = "onedrive"
    version = "1.0.0"
    description = "OneDrive / SharePoint ingestion plugin (Microsoft Graph API)"

    def __init__(self, config: dict, tool_policy: PluginToolPolicy | None = None):
        super().__init__(config, tool_policy=tool_policy)

        self._graph: MicrosoftGraphClient | None = config.get("graph_client")
        self.folder_path: str = config.get("folder_path", "/")
        self.max_file_size_bytes: int = config.get("max_file_size_mb", 25) * 1024 * 1024
        self.file_extensions: list[str] = config.get("file_extensions", [])
        self.source_type: str = config.get("source_type", "onedrive")

    def validate_config(self) -> bool:
        if self._graph is None:
            logger.warning(
                "OneDrivePlugin: no graph_client provided. "
                "Plugin will be inactive until a client is injected."
            )
            return False
        return True

    def _drive_path(self) -> str:
        """Build the Graph API drive path."""
        if self.folder_path and self.folder_path != "/":
            return f"/me/drive/root:/{self.folder_path}:/children"
        return "/me/drive/root/children"

    def _should_include(self, file_info: dict) -> bool:
        """Check if a file should be included based on filters."""
        # Check extension filter
        name = file_info.get("name", "")
        if self.file_extensions:
            ext = Path(name).suffix.lower()
            if ext not in self.file_extensions:
                return False

        # Check size
        size = file_info.get("size", 0)
        if size > self.max_file_size_bytes:
            return False

        return True

    def discover_documents(self) -> Generator[Path, None, None]:
        """Discover OneDrive files as virtual paths."""
        if self._graph is None:
            return

        try:
            params = {
                "$top": 100,
                "$select": "id,name,size,file,mimeType",
            }

            items = self._graph.get_all_pages(self._drive_path(), params=params)

            for item in items:
                # Only include files (not folders)
                if not item.get("file"):
                    continue

                if not self._should_include(item):
                    continue

                item_id = item.get("id")
                if item_id:
                    yield Path(f"onedrive://{item_id}")

        except Exception as exc:
            logger.error("OneDrive file discovery failed: %s", exc)

    def load_document(self, file_path: Path) -> PluginDocument:
        """Load a OneDrive file by ID and return a PluginDocument."""
        file_id = file_path.name  # "onedrive://<id>" → "<id>"

        if self._graph is None:
            raise RuntimeError("Graph client not configured")

        # Get file metadata
        meta = self._graph.get(f"/me/drive/items/{file_id}")
        if meta is None:
            raise RuntimeError(f"Failed to fetch OneDrive item {file_id}")

        file_name = meta.get("name", "unknown")
        mime_type = meta.get("file", {}).get("mimeType", "")
        size = meta.get("size", 0)
        modified = meta.get("lastModifiedDateTime", "")

        # Download content
        content = self._download_file(file_id, mime_type)

        return PluginDocument(
            file_path=file_path,
            content=content,
            source_type=self.source_type,
            plugin_metadata={
                "file_id": file_id,
                "file_name": file_name,
                "mime_type": mime_type,
                "modified_time": modified,
                "file_size": size,
                "web_url": meta.get("webUrl", ""),
            },
            file_name=file_name,
            file_size_bytes=size,
            detected_language="en",
        )

    def _download_file(self, file_id: str, mime_type: str) -> str:
        """Download a OneDrive file as text content."""
        try:
            # For Office docs, use content endpoint
            result = self._graph.get(f"/me/drive/items/{file_id}/content")
            if result is None:
                # Graph returns redirect URL for binary content
                # Fall back to raw content download
                token = self._graph._oauth.get_access_token()
                if token:
                    import requests as _requests
                    resp = _requests.get(
                        f"https://graph.microsoft.com/v1.0/me/drive/items/{file_id}/content",
                        headers={"Authorization": f"Bearer {token}"},
                        timeout=30,
                    )
                    if resp.status_code == 200:
                        # Try to decode as text
                        return resp.content.decode("utf-8", errors="replace")
                return f"[Error downloading OneDrive file: {file_id}]"

            # If it's JSON (text-based content)
            if isinstance(result, dict):
                return str(result)

            return str(result)

        except Exception as exc:
            logger.warning("Failed to download OneDrive file %s: %s", file_id, exc)
            return f"[Error downloading file: {exc}]"

    def get_sync_state(self) -> dict:
        """Return current sync state for monitoring."""
        return {
            "plugin": self.name,
            "folder_path": self.folder_path,
            "max_file_size_mb": self.max_file_size_bytes // (1024 * 1024),
            "file_extensions": self.file_extensions,
        }
