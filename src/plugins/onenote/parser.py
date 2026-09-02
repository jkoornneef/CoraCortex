# src/plugins/onenote/parser.py

from pathlib import Path
import re
from typing import Optional

class OneNoteExportParser:
    """
    Parse OneNote export directory structure.
    
    Structure:
    /md/Notebook - version/Notebook/Section/Page.md
    
    Example:
    /md/Cruise Feb 2026 CCL Norfolk-20260831 19-16/
        Cruise Feb 2026 CCL Norfolk/
            Cruise/
                All Aboard! Your Carnival Cruise Booking Confirmat.md
                Day 1 - At Sea.md
            Expenses/
                Costs.md
            resources/
                image1.png
    """
    
    NOTEBOOK_PATTERN = r"^(?P<name>.+?)\s*-\s*(?P<version>\d+)$"
    
    def __init__(self, export_root: Path):
        self.export_root = Path(export_root)
        self.md_root = self.export_root / "md"
    
    def parse_notebook_directory(self, notebook_dir: Path) -> dict:
        """
        Parse a single notebook directory.
        
        Returns:
        {
            "notebook_name": "Cruise Feb 2026 CCL Norfolk",
            "export_version": "20260831 19-16",
            "sections": {
                "Cruise": ["All Aboard!...", "Day 1 - At Sea.md", ...],
                "Expenses": [...]
            }
        }
        """
        
        match = re.match(self.NOTEBOOK_PATTERN, notebook_dir.name)
        if not match:
            return None
        
        notebook_name = match.group("name")
        export_version = match.group("version")
        
        # Find actual notebook subdirectory
        notebook_subdirs = list(notebook_dir.glob(notebook_name))
        if not notebook_subdirs:
            return None
        
        notebook_subdir = notebook_subdirs[0]
        
        sections = {}
        for section_dir in notebook_subdir.iterdir():
            if section_dir.is_dir() and section_dir.name != "resources":
                section_name = section_dir.name
                pages = [f.name for f in section_dir.glob("*.md")]
                sections[section_name] = pages
        
        return {
            "notebook_name": notebook_name,
            "export_version": export_version,
            "path": notebook_dir,
            "sections": sections
        }

    