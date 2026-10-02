# src/plugins/base.py

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Generator
from dataclasses import dataclass, field
from datetime import datetime

from src.plugins.tool_policy import PluginToolPolicy


@dataclass
class PluginDocument:
    """Standardized document format from plugins"""
    file_path: Path
    content: str
    source_type: str
    plugin_metadata: dict  # Plugin-specific context
    file_name: str
    file_size_bytes: int
    detected_language: str = "en"
    processed_at: datetime = None
    
    def __post_init__(self):
        if self.processed_at is None:
            self.processed_at = datetime.now()


@dataclass(frozen=True)
class PluginSkip:
    """Explicitly skip a path without falling back to generic ingestion."""

    reason: str = "plugin skipped file"

class DocumentPlugin(ABC):
    """Abstract base for all document source plugins.
    
    Each plugin carries a :class:`PluginToolPolicy` that controls which
    LLM tools the plugin may request and what model capabilities it
    requires.  The policy is loaded from the ``tools`` and
    ``model_requirements`` blocks in ``ingestion_plugins.json``.
    
    Subclasses that make LLM calls should use
    :meth:`tool_policy.to_permission_request` to build an
    ``LLMPermissionRequest`` and pass it to
    :func:`src.llm.llm_call.llm_call`.  The policy's ``disallowed`` and
    ``requested_tools`` are carried ON the request, so the single
    entry point enforces them — there is no separate wrapper.
    """
    
    name: str  # e.g., "onenote", "obsidian", "google_workspace"
    version: str = "1.0.0"
    description: str = ""
    
    def __init__(self, config: dict, tool_policy: PluginToolPolicy | None = None):
        """
        config: Plugin-specific configuration
        Example for OneNote:
        {
            "export_path": "c:/export/onenote/md",
            "clean_html": True,
            "extract_path_metadata": True
        }
        tool_policy: Optional tool/capability restrictions from ingestion_plugins.json.
            When *None*, a fully permissive default policy is created.
        """
        self.config = config
        self.tool_policy = tool_policy or PluginToolPolicy()
    
    @abstractmethod
    def discover_documents(self) -> Generator[Path, None, None]:
        """
        Yield all document paths found by this plugin.
        Generator for memory efficiency with large collections.
        """
        pass
    
    @abstractmethod
    def load_document(self, file_path: Path) -> PluginDocument:
        """
        Load and parse a single document.
        Return standardized PluginDocument.
        """
        pass

    def process_file(self, file_path: Path) -> PluginDocument | PluginSkip | None:
        """Return a document, explicit skip, or ``None`` for generic fallback.

        Plugins with companion-file or file-type rules can override this
        method while keeping ``load_document`` focused on handled files.
        """
        return self.load_document(file_path)
    
    def validate_config(self) -> bool:
        """Validate plugin configuration"""
        return True
    
    def get_metadata(self) -> dict:
        """Return plugin info"""
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description
        }
    