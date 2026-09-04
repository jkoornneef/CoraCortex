# src/config.py (updated)

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, Literal
import yaml


class TaskCategory(str, Enum):
    INTENT_DETECTION = "intent_detection"
    ENTITY_EXTRACTION = "entity_extraction"
    SUMMARIZATION = "summarization"
    OCR = "ocr"

@dataclass
class LocaleConfig:
    country: str = "CA"
    province: str = "ON"
    language: str = "en"
    currency: str = "CAD"
    
    def get_locale_context(self) -> str:
        return f"{self.language}-{self.country}"

@dataclass
class AppConfig:
    kb_root: Path = Path("./kb")
    data_root: Path = Path("./data")
    vector_db_path: Path = Path("./data/chroma.db")
    metadata_db_path: Path = Path("./data/metadata.db")
    
    locale: LocaleConfig = None
    
    def __post_init__(self):
        if self.locale is None:
            self.locale = LocaleConfig()
    
    @classmethod
    def from_file(cls, config_path: str = "./config/app.yaml") -> "AppConfig":
        """Load config from YAML file"""
        
        config_path = Path(config_path)
        if not config_path.exists():
            print(f"Config not found, using defaults: {config_path}")
            return cls()
        
        with open(config_path, 'r') as f:
            data = yaml.safe_load(f)
        
        storage = data.get("storage", {})
        locale_data = data.get("locale", {})
        
        return cls(
            kb_root=Path(storage.get("kb_root", "./kb")),
            data_root=Path(storage.get("data_root", "./data")),
            vector_db_path=Path(storage.get("vector_db_path", "./data/chroma.db")),
            metadata_db_path=Path(storage.get("metadata_db_path", "./data/metadata.db")),
            locale=LocaleConfig(
                country=locale_data.get("country", "CA"),
                province=locale_data.get("province", "ON"),
                language=locale_data.get("language", "en"),
                currency=locale_data.get("currency", "CAD")
            )
        )
    
    def ensure_directories(self):
        """Create necessary directories"""
        self.data_root.mkdir(parents=True, exist_ok=True)
        Path("./config").mkdir(parents=True, exist_ok=True)

        