# src/plugins/onenote/metadata_extractor.py

from pathlib import Path
import re
from typing import Dict

class OneNoteMetadataExtractor:
    """
    Extract structured metadata from OneNote file paths.
    
    Path hierarchy provides context without AI:
    - Notebook name often indicates topic (Cruise, Receipts, Birthdays, etc.)
    - Section name provides category
    - Page title is the specific page
    
    Example:
    /md/Cruise Feb 2026 CCL Norfolk-20260831 19-16/
        Cruise Feb 2026 CCL Norfolk/
            Cruise/                          <- Section
                All Aboard! Booking.md        <- Page
    
    Extracted:
    {
        "notebook": "Cruise Feb 2026 CCL Norfolk",
        "section": "Cruise",
        "page": "All Aboard! Booking",
        "export_version": "20260831 19-16",
        "hierarchy": ["Cruise Feb 2026 CCL Norfolk", "Cruise", "All Aboard! Booking"]
    }
    """
    
    def extract_from_path(self, file_path: Path, export_root: Path) -> dict:
        """
        Extract metadata from file path.
        Returns dict with structured context.
        """
        
        # Get relative path from export root
        relative_path = file_path.relative_to(export_root)
        parts = relative_path.parts
        
        # Structure: md/Notebook - version/Notebook/Section/Page.md
        # parts[0] == "md"
        # parts[1] == "Notebook - version"
        # parts[2] == "Notebook"
        # parts[3] == "Section"
        # parts[4:] == "Page.md"
        
        if len(parts) < 4:
            return {}
        
        # Parse notebook directory name
        notebook_dir_name = parts[1]
        match = re.match(r"^(.+?)\s*-\s*(\d+)$", notebook_dir_name)
        
        if not match:
            return {}
        
        notebook_name = match.group(1).strip()
        export_version = match.group(2)
        
        # Section is the directory containing the .md file
        section_name = parts[3] if len(parts) > 3 else ""
        
        # Page is the filename without extension
        page_name = file_path.stem
        
        return {
            "notebook": notebook_name,
            "export_version": export_version,
            "section": section_name,
            "page": page_name,
            "hierarchy": [notebook_name, section_name, page_name],
            "full_path": str(relative_path)
        }
    
    def infer_document_category(self, metadata: dict) -> str:
        """
        Heuristic to guess document category from path.
        Could later feed into RAG metadata.
        
        Examples:
        "Cruise Feb 2026" -> "travel"
        "Receipts" -> "expense"
        "Birthdays" -> "personal"
        "Code Snippets" -> "code"
        """
        
        notebook = metadata.get("notebook", "").lower()
        section = metadata.get("section", "").lower()
        
        keywords = {
            "travel": ["cruise", "flight", "hotel", "vacation", "trip", "travel", "aruba", "caribbean"],
            "expense": ["receipt", "invoice", "bill", "cost", "expense", "purchase"],
            "personal": ["birthday", "anniversary", "event", "contact", "personal"],
            "code": ["code", "snippet", "programming", "python", "javascript", "sql"],
            "recipe": ["recipe", "cook", "food", "meal", "ingredient"],
            "health": ["doctor", "medical", "health", "prescription", "appointment"]
        }
        
        full_text = f"{notebook} {section}".lower()
        
        for category, keywords_list in keywords.items():
            for keyword in keywords_list:
                if keyword in full_text:
                    return category
        
        return "general"

    