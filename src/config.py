# src/config.py (updated)

from dataclasses import dataclass
from enum import Enum
import os
from pathlib import Path
from typing import Dict, Literal
import yaml
from src.llm.modality import ModelRoute, ProcessingTier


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
class WebSearchConfig:
    """Configuration for the web search skill."""
    enabled: bool = True
    engine: str = "duckduckgo"
    engines: dict = None
    locale_aware: bool = True
    max_results: int = 5
    timeout: int = 10

    def __post_init__(self):
        if self.engines is None:
            self.engines = {"duckduckgo": {}}

@dataclass
class WebServerConfig:
    """Configuration for the HTTP web server."""
    host: str = "127.0.0.1"
    port: int = 8765
    api_key: str = ""                          # empty = no auth required
    max_body_bytes: int = 4 * 1024 * 1024      # 4 MB
    rate_limit: int = 30                       # requests per window
    rate_window: int = 60                      # seconds

@dataclass
class DataRetentionConfig:
    """Configuration for data retention policies."""
    conversation_days: int = 0                 # 0 = keep forever
    task_log_days: int = 90

@dataclass
class AppConfig:
    kb_root: Path = Path("./kb")
    wiki_root: Path = Path("./wiki")
    data_root: Path = Path("./data")
    vector_db_path: Path = Path("./data/chroma.db")
    metadata_db_path: Path = Path("./data/metadata.db")
    conversation_db_path: Path = Path("./data/conversations.db")
    task_root: Path = Path("./tasks")
    auto_wiki_write: bool = False
    
    locale: LocaleConfig = None
    model_routes: dict[str, ModelRoute] = None
    web_search: WebSearchConfig = None
    web_server: WebServerConfig = None
    data_retention: DataRetentionConfig = None
    
    def __post_init__(self):
        if self.locale is None:
            self.locale = LocaleConfig()
        if self.model_routes is None:
            self.model_routes = {
                "analysis": ModelRoute("ollama", "llama3.1", ProcessingTier.FAST),
                "synthesis": ModelRoute("ollama", "llama3.1", ProcessingTier.STANDARD),
                "vision": ModelRoute("ollama", "llama3.1", ProcessingTier.COMPLEX),
                "speech": ModelRoute("ollama", "llama3.1", ProcessingTier.COMPLEX),
                "video": ModelRoute("ollama", "llama3.1", ProcessingTier.COMPLEX),
            }
        if self.web_search is None:
            self.web_search = WebSearchConfig()
        if self.web_server is None:
            self.web_server = WebServerConfig()
        if self.data_retention is None:
            self.data_retention = DataRetentionConfig()
    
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
        models = data.get("models", {})
        skills_data = data.get("skills", {})
        web_search_data = skills_data.get("web_search", {})
        web_server_data = data.get("web_server", {})
        retention_data = data.get("data_retention", {})

        def route(name: str, *legacy_names: str) -> ModelRoute:
            values = models.get(name)
            if values is None:
                for legacy_name in legacy_names:
                    values = models.get(legacy_name)
                    if values is not None:
                        break
            values = values or {}
            tier = values.get("tier", "standard")
            if tier == "simple":
                tier = ProcessingTier.FAST.value
            return ModelRoute(
                provider=values.get("provider", "ollama"),
                model=values.get("model", "llama3.1"),
                tier=ProcessingTier(tier),
            )
        
        return cls(
            kb_root=Path(storage.get("kb_root", "./kb")),
            wiki_root=Path(storage.get("wiki_root", "./wiki")),
            data_root=Path(storage.get("data_root", "./data")),
            vector_db_path=Path(storage.get("vector_db_path", "./data/chroma.db")),
            metadata_db_path=Path(storage.get("metadata_db_path", "./data/metadata.db")),
            conversation_db_path=Path(storage.get("conversation_db_path", "./data/conversations.db")),
            task_root=Path(storage.get("task_root", "./tasks")),
            auto_wiki_write=_env_bool(
                "CORA_AUTO_WIKI_WRITE",
                bool(storage.get("auto_wiki_write", False)),
            ),
            locale=LocaleConfig(
                country=locale_data.get("country", "CA"),
                province=locale_data.get("province", "ON"),
                language=locale_data.get("language", "en"),
                currency=locale_data.get("currency", "CAD")
            ),
            model_routes={
                "analysis": route("analysis", "intent_detection"),
                "synthesis": route("synthesis", "summarization", "entity_extraction"),
                "vision": route("vision", "ocr"),
                "speech": route("speech"),
                "video": route("video"),
            },
            web_search=WebSearchConfig(
                enabled=web_search_data.get("enabled", True),
                engine=web_search_data.get("engine", "duckduckgo"),
                engines=web_search_data.get("engines", {"duckduckgo": {}}),
                locale_aware=web_search_data.get("locale_aware", True),
                max_results=web_search_data.get("max_results", 5),
                timeout=web_search_data.get("timeout", 10),
            ),
            web_server=WebServerConfig(
                host=web_server_data.get("host", "127.0.0.1"),
                port=web_server_data.get("port", 8765),
                api_key=_env_or(web_server_data, "api_key", "CORA_API_KEY", ""),
                max_body_bytes=web_server_data.get("max_body_bytes", 4 * 1024 * 1024),
                rate_limit=web_server_data.get("rate_limit", 30),
                rate_window=web_server_data.get("rate_window", 60),
            ),
            data_retention=DataRetentionConfig(
                conversation_days=retention_data.get("conversation_days", 0),
                task_log_days=retention_data.get("task_log_days", 90),
            ),
        )
    
    def ensure_directories(self):
        """Create necessary directories"""
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.kb_root.mkdir(parents=True, exist_ok=True)
        self.wiki_root.mkdir(parents=True, exist_ok=True)
        self.task_root.mkdir(parents=True, exist_ok=True)
        Path("./config").mkdir(parents=True, exist_ok=True)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_or(data: dict, key: str, env_name: str, default: str) -> str:
    """Return ``data[key]`` if present, else ``os.getenv(env_name)``, else *default*."""
    value = data.get(key)
    if value:
        return str(value)
    env_val = os.getenv(env_name)
    return env_val if env_val is not None else default

        