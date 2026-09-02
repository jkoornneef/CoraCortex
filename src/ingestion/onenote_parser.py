# src/ingestion/onenote_parser.py

from pathlib import Path
import re
from datetime import datetime

class OneNoteExportParser:
    """
    Parses OneNote export structure:
    /md/Notebook - version/Notebook/Section/Page.md
    Resources: /md/Notebook - version/resources/*
    """
    
    EXPORT_PATTERN = r"(?P<notebook>[^-]+)\s*-\s*(?P<version>\d+)"
    
    def __init__(self, export_root: Path):
        self.export_root = Path(export_root)
    
    def parse_directory_structure(self) -> dict:
        """
        Returns:
        {
            "Cruise Feb 2026 CCL Norfolk": {
                "version": "20260831 19-16",
                "path": Path(...),
                "sections": {
                    "Cruise": {
                        "pages": [
                            {
                                "name": "All Aboard! Your Carnival Cruise Booking Confirmat",
                                "path": Path(...),
                                "resources": [Path(...), ...]
                            }
                        ]
                    }
                }
            }
        }
        """
        structure = {}
        md_root = self.export_root / "md"
        
        if not md_root.exists():
            raise ValueError(f"No 'md' directory in {self.export_root}")
        
        # Iterate notebooks
        for notebook_dir in md_root.iterdir():
            if not notebook_dir.is_dir():
                continue
            
            match = re.match(self.EXPORT_PATTERN, notebook_dir.name)
            if not match:
                continue
            
            notebook_name = match.group("notebook")
            version = match.group("version")
            
            structure[notebook_name] = {
                "version": version,
                "path": notebook_dir,
                "sections": self._parse_sections(notebook_dir),
                "resources": self._get_resources(notebook_dir)
            }
        
        return structure
    
    def _parse_sections(self, notebook_path: Path) -> dict:
        """Parse sections and pages within a notebook"""
        sections = {}
        
        for section_dir in notebook_path.iterdir():
            if not section_dir.is_dir() or section_dir.name == "resources":
                continue
            
            section_name = section_dir.name
            pages = []
            
            for md_file in section_dir.glob("*.md"):
                pages.append({
                    "name": md_file.stem,
                    "path": md_file,
                    "resources": self._get_page_resources(md_file)
                })
            
            if pages:
                sections[section_name] = {"pages": pages}
        
        return sections
    
    def _get_resources(self, notebook_path: Path) -> list:
        """Get all resources in notebook"""
        resources_dir = notebook_path / "resources"
        if resources_dir.exists():
            return list(resources_dir.glob("*"))
        return []
    
    def _get_page_resources(self, md_file: Path) -> list:
        """Extract referenced resources from markdown file"""
        with open(md_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Find image references: ../../resources/UUID.ext
        resource_pattern = r'src="\.\.\/\.\.\/resources\/([^"]+)"'
        matches = re.findall(resource_pattern, content)
        
        resources_dir = md_file.parent.parent.parent / "resources"
        return [resources_dir / match for match in matches if (resources_dir / match).exists()]

    