# src/plugins/onenote/plugin.py

from pathlib import Path
from typing import Generator, Optional
import re
from datetime import datetime
from src.plugins.base import DocumentPlugin, PluginDocument
from src.plugins.tool_policy import PluginToolPolicy
from src.plugins.onenote.parser import OneNoteExportParser
from src.plugins.onenote.html_cleaner import OneNoteHTMLCleaner
from src.plugins.onenote.metadata_extractor import OneNoteMetadataExtractor

class OneNotePlugin(DocumentPlugin):
    """
    Plugin for OneNote exports in markdown format.
    
    Expected structure:
    /md/Notebook - version/Notebook/Section/Page.md
    /md/Notebook - version/resources/*
    """
    
    name = "onenote"
    version = "1.0.0"
    description = "OneNote markdown export plugin with path-based metadata extraction"
    
    def __init__(self, config: dict, tool_policy: PluginToolPolicy | None = None):
        super().__init__(config, tool_policy=tool_policy)
        self.export_path = Path(config.get("export_path"))
        self.clean_html = config.get("clean_html", True)
        self.extract_path_metadata = config.get("extract_path_metadata", True)
        
        # Initialize sub-components
        self.parser = OneNoteExportParser(self.export_path)
        self.html_cleaner = OneNoteHTMLCleaner() if self.clean_html else None
        self.metadata_extractor = OneNoteMetadataExtractor()
        
        self._validate_export_path()
    
    def validate_config(self) -> bool:
        """Ensure export path exists"""
        return self.export_path.exists()
    
    def _validate_export_path(self):
        if not self.export_path.exists():
            raise ValueError(f"OneNote export path not found: {self.export_path}")
        
        md_dir = self.export_path / "md"
        if not md_dir.exists():
            raise ValueError(f"No 'md' directory in {self.export_path}")
    
    def discover_documents(self) -> Generator[Path, None, None]:
        """
        Yield all markdown files in OneNote export.
        Respects the directory structure for metadata.
        """
        md_root = self.export_path / "md"
        
        for md_file in md_root.rglob("*.md"):
            # Skip if it's a top-level notebook directory marker
            if md_file.name == "readme.md" or md_file.name == "_":
                continue
            
            yield md_file
    
    def load_document(self, file_path: Path) -> PluginDocument:
        """
        Load a single OneNote markdown file.
        Extract and clean content.
        Add path-based metadata.
        """
        
        # 1. Read raw markdown
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_content = f.read()
        
        # 2. Clean HTML if present
        cleaned_content = raw_content
        if self.clean_html and self.html_cleaner:
            cleaned_content = self.html_cleaner.clean(raw_content)
        
        # 3. Extract metadata from file path
        path_metadata = {}
        if self.extract_path_metadata:
            path_metadata = self.metadata_extractor.extract_from_path(
                file_path, 
                self.export_path
            )
        
        # 4. Find associated resources
        resources = self._get_resources_for_file(file_path)
        
        # 5. Create standardized document
        doc = PluginDocument(
            file_path=file_path,
            content=cleaned_content,
            source_type="onenote",
            plugin_metadata={
                "notebook": path_metadata.get("notebook"),
                "section": path_metadata.get("section"),
                "page": path_metadata.get("page"),
                "export_version": path_metadata.get("export_version"),
                "resources": resources,
                "original_path_hierarchy": path_metadata.get("hierarchy"),
            },
            file_name=file_path.name,
            file_size_bytes=file_path.stat().st_size,
            detected_language="en"  # Could detect, but OneNote is usually English
        )
        
        return doc
    
    def _get_resources_for_file(self, md_file_path: Path) -> dict:
        """
        Find images/PDFs referenced in this markdown file.
        Returns mapping of resource name to path.
        """
        resources = {}
        
        # Pattern: ../../resources/UUID.ext
        with open(md_file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        resource_pattern = r'src="\.\.\/\.\.\/resources\/([^"]+)"'
        matches = re.findall(resource_pattern, content)
        
        # Find resources directory
        notebook_dir = md_file_path.parent.parent.parent
        resources_dir = notebook_dir / "resources"
        
        for resource_name in set(matches):
            resource_path = resources_dir / resource_name
            if resource_path.exists():
                resources[resource_name] = str(resource_path)
        
        return resources
    