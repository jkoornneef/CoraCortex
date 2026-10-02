"""
OneDrive / SharePoint ingestion plugin via Microsoft Graph API.

Fetches files from OneDrive via the Graph API and yields them as
:class:`PluginDocument` instances for the ingestion pipeline.  Content
extraction goes through the shared per-file dispatch
(:mod:`src.ingestion.content_extract`) — identical to local folder and
Google Drive ingest:

- Text/Markdown/CSV/HTML — decoded directly (also unknown payloads that
  are plainly text: no NUL bytes)
- PDF → ``pdf_to_md`` (embedded text, plus OCR when the text layer is
  thin or absent)
- Images → ``exif_to_md`` (camera/date/GPS metadata as Markdown)
- Audio → ``audio_tags_to_md``
- Email (``.eml``) → ``email_to_md``
- Formats with **no** registered converter — Office documents, OneNote
  ``.one``, video, unknown binaries — are *skipped*, never indexed as
  replacement-character garbage

Skipped files are counted as ``skipped`` by the scheduled
``onedrive_sync`` job.

On Windows, OneDrive typically syncs locally — this plugin provides the
cross-platform API path for Mac/Linux users and for remote/cloud files.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Generator

from src.core.shutdown import is_shutdown_requested
from src.ingestion.content_extract import extract_content, is_image
from src.ingestion.image_enrich import ImageEnrichmentMixin, enrich_image_markdown
from src.microsoft.client import MicrosoftGraphClient
from src.plugins.base import DocumentPlugin, PluginDocument, PluginSkip
from src.plugins.tool_policy import PluginToolPolicy

logger = logging.getLogger(__name__)


class OneDrivePlugin(ImageEnrichmentMixin, DocumentPlugin):
    """Plugin for ingesting OneDrive files via the Microsoft Graph API.

    Parameters come from two places:

    1. ``microsoft_graph.onedrive`` in ``app.yaml`` — the authoritative
       scope (folder, size cap, extensions, cadence).  Injected at
       activation time in ``main.py``: the same source as
       ``onedrive_enabled`` and the scheduled ``onedrive_sync`` job.
    2. ``ingestion_plugins.json`` — plugin identity only (``source_type``,
       ``tools``, ``model_requirements``).

    Parameters
    ----------
    config:
        Plugin configuration dict:

        - ``graph_client``: Authenticated MicrosoftGraphClient (injected
          at activation in ``main.py``)
        - ``folder_path``: OneDrive folder path to sync (default: "/")
        - ``max_file_size_mb``: Skip files larger than this (default: 25)
        - ``file_extensions``: Filter by extension — ``"txt"`` and
          ``".txt"`` are both accepted (default: [] = every file)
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

    @property
    def allowed_extensions(self) -> set[str]:
        """``file_extensions`` normalised to dotted, lower-case suffixes.

        Config may spell an extension either way (``"txt"`` or
        ``".txt"``); ``Path.suffix`` always yields the dotted form, so a
        bare entry would otherwise match nothing and silently drop every
        file.
        """
        return {
            (ext if ext.startswith(".") else f".{ext}").lower()
            for ext in self.file_extensions
        }

    def _should_include(self, file_info: dict) -> bool:
        """Check if a file should be included based on filters."""
        # Check extension filter
        name = file_info.get("name", "")
        if self.file_extensions:
            ext = Path(name).suffix.lower()
            if ext not in self.allowed_extensions:
                return False

        # Check size
        size = file_info.get("size", 0)
        if size > self.max_file_size_bytes:
            return False

        return True

    def discover_documents(self) -> Generator[Path, None, None]:
        """Discover OneDrive files as virtual paths.

        Walks ``folder_path`` recursively — Graph's ``/children``
        endpoint returns only one level, so sub-folders are queued and
        visited explicitly.
        """
        if self._graph is None:
            return

        try:
            params = {
                "$top": 100,
                "$select": "id,name,size,file,folder,mimeType",
            }

            # Breadth-first over folder children, starting at folder_path.
            queue: list[str] = [self._drive_path()]
            while queue:
                if is_shutdown_requested():
                    logger.info(
                        "OneDrive discovery stopped by shutdown — "
                        "%d folder(s) left unvisited",
                        len(queue),
                    )
                    return
                children_path = queue.pop()
                items = self._graph.get_all_pages(children_path, params=params)

                for item in items:
                    # Folders carry a ``folder`` facet (files carry
                    # ``file``).  Test for key presence — the facet value
                    # is not always truthy-parsed by callers/mocks.
                    if "folder" in item and "file" not in item:
                        child_id = item.get("id")
                        if child_id:
                            queue.append(f"/me/drive/items/{child_id}/children")
                        continue

                    # Only include real files
                    if not item.get("file"):
                        continue

                    if not self._should_include(item):
                        continue

                    item_id = item.get("id")
                    if item_id:
                        yield Path(f"onedrive://{item_id}")

        except Exception as exc:
            logger.error("OneDrive file discovery failed: %s", exc)

    def load_document(self, file_path: Path) -> PluginDocument | PluginSkip:
        """Load a OneDrive file by ID as a :class:`PluginDocument`.

        Returns :class:`PluginSkip` when the payload cannot be turned into
        readable text (unsupported format, failed conversion, HTTP error)
        so the sweep counts it as ``skipped`` instead of indexing a stub.
        """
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

        # Download + extract content
        content = self._download_file(file_id, mime_type, file_name)
        if content is None:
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
                "file_size": size,
                "web_url": meta.get("webUrl", ""),
            },
            file_name=file_name,
            file_size_bytes=size,
            detected_language="en",
        )

    def _download_file(
        self, file_id: str, mime_type: str, file_name: str = ""
    ) -> str | None:
        """Download a OneDrive file and extract readable text.

        The ``/content`` endpoint streams raw bytes (Graph 302s to a
        pre-authenticated URL), so it is fetched directly with a Bearer
        token instead of going through :meth:`MicrosoftGraphClient.get`,
        which expects JSON and would log a spurious parse error for every
        file.

        Returns ``None`` when the payload cannot become text — unknown /
        Office / OneNote / video binaries, a failed conversion, or an HTTP
        error — so :meth:`load_document` can report ``PluginSkip`` and the
        file is never indexed.
        """
        if self._graph is None:
            logger.warning("Graph client not configured — cannot download %s", file_id)
            return None

        name = file_name or file_id
        try:
            token = self._graph._oauth.get_access_token()
            if not token:
                logger.warning("No access token — cannot download OneDrive file %s", name)
                return None

            import requests as _requests

            resp = _requests.get(
                f"https://graph.microsoft.com/v1.0/me/drive/items/{file_id}/content",
                headers={"Authorization": f"Bearer {token}"},
                timeout=30,
            )
            if resp.status_code != 200:
                logger.warning(
                    "OneDrive download %s → HTTP %d", name, resp.status_code
                )
                return None
            payload = resp.content

            # Same per-file dispatch as local folder ingest (txt/md/html,
            # pdf→md, image→exif, audio→tags, eml→md); unsupported formats
            # come back as None and are skipped by load_document().
            content = extract_content(
                payload, file_name=file_name, mime_type=mime_type
            )

            # Optional LLM describe/OCR for images (per-scope options,
            # resolved from app.yaml: ingestion.images + onedrive block).
            # Runs even when EXIF extraction was empty — a description
            # alone still makes the photo searchable.
            if is_image(mime_type, file_name) and self.enrich_options.enabled:
                content = enrich_image_markdown(
                    content or "",
                    payload,
                    options=self.enrich_options,
                    lock=self._resource_lock,
                    file_name=name,
                    context=f"OneDrive folder: {self.folder_path}",
                    vision_allowed=self.tool_policy.model_vision,
                    subagents=getattr(self, "_subagents", None),
                )

            if content is None or not content.strip():
                logger.info(
                    "Skipping OneDrive file %s — no readable text (%s)",
                    name,
                    mime_type or "unknown type",
                )
                return None
            return content

        except Exception as exc:
            logger.warning("Failed to download OneDrive file %s: %s", name, exc)
            return None

    def get_sync_state(self) -> dict:
        """Return current sync state for monitoring."""
        return {
            "plugin": self.name,
            "folder_path": self.folder_path,
            "max_file_size_mb": self.max_file_size_bytes // (1024 * 1024),
            "file_extensions": self.file_extensions,
        }
