# src/plugins/base.py

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Generator
from dataclasses import dataclass
from datetime import datetime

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

class DocumentPlugin(ABC):
    """Abstract base for all document source plugins"""
    
    name: str  # e.g., "onenote", "obsidian", "google_workspace"
    version: str = "1.0.0"
    description: str = ""
    
    def __init__(self, config: dict):
        """
        config: Plugin-specific configuration
        Example for OneNote:
        {
            "export_path": "c:/export/onenote/md",
            "clean_html": True,
            "extract_path_metadata": True
        }
        """
        self.config = config
    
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
    