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
class ConversionHandlerConfig:
    """Configuration for a single conversion handler."""
    input_type: str = ""
    output_type: str = ""
    enabled: bool = True


@dataclass
class PluginGlobalConfig:
    """Global default settings for a plugin type (e.g. onenote, pdf)."""
    clean_html: bool = True
    extract_path_metadata: bool = True
    ocr_enabled: bool = False
    # Extensible — add fields as new plugin types need global config.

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
    logging_level: str = "INFO"
    
    locale: LocaleConfig = None
    model_routes: dict[str, ModelRoute] = None
    web_search: WebSearchConfig = None
    web_server: WebServerConfig = None
    data_retention: DataRetentionConfig = None
    conversions: dict[str, ConversionHandlerConfig] = None
    plugin_defaults: dict[str, PluginGlobalConfig] = None
    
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
        if self.conversions is None:
            self.conversions = {}
        if self.plugin_defaults is None:
            self.plugin_defaults = {}
    
    @classmethod
    def from_file(cls, config_path: str = None) -> "AppConfig":
        """Load config from YAML file.

        Searches for the config file in this order:
        1. Explicit ``config_path`` argument
        2. ``CORA_CONFIG`` environment variable
        3. ``./config/app.yaml`` (project root)
        4. ``~/.coracortex/app.yaml`` (user home)
        5. Fall back to defaults
        """
        
        resolved = _resolve_config_path(config_path)
        if resolved is None:
            print("No config file found; using defaults.")
            return cls()
        
        print(f"Loading config from: {resolved}")
        with open(resolved, 'r') as f:
            data = yaml.safe_load(f)
        
        app_data = data.get("app", {})
        storage = data.get("storage", {})
        locale_data = data.get("locale", {})
        models = data.get("models", {})
        skills_data = data.get("skills", {})
        web_search_data = skills_data.get("web_search", {})
        web_server_data = data.get("web_server", {})
        retention_data = data.get("data_retention", {})
        conversions_data = data.get("conversions", {})
        plugins_data = data.get("plugins", {})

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
            logging_level=app_data.get("logging_level", "INFO"),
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
            conversions={
                name: ConversionHandlerConfig(
                    input_type=cfg.get("input", ""),
                    output_type=cfg.get("output", ""),
                    enabled=cfg.get("enabled", True),
                )
                for name, cfg in conversions_data.items()
            },
            plugin_defaults={
                name: PluginGlobalConfig(
                    clean_html=cfg.get("clean_html", True),
                    extract_path_metadata=cfg.get("extract_path_metadata", True),
                    ocr_enabled=cfg.get("ocr_enabled", False),
                )
                for name, cfg in plugins_data.items()
            },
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


def _resolve_config_path(explicit: str = None) -> Path | None:
    """Find the config file by searching multiple locations.

    Order:
    1. Explicit path (from argument or ``CORA_CONFIG`` env var)
    2. ``./config/app.yaml`` (project root)
    3. ``~/.coracortex/app.yaml`` (user home)
    """
    # 1. Explicit / env var
    candidate = explicit or os.getenv("CORA_CONFIG")
    if candidate:
        p = Path(candidate)
        if p.exists():
            return p
        return None  # explicit path specified but not found

    # 2. Project root
    project_root = Path("./config/app.yaml")
    if project_root.exists():
        return project_root

    # 3. User home
    home_config = Path.home() / ".coracortex" / "app.yaml"
    if home_config.exists():
        return home_config

    return None


def _env_or(data: dict, key: str, env_name: str, default: str) -> str:
    """Return ``data[key]`` if present, else ``os.getenv(env_name)``, else *default*."""
    value = data.get(key)
    if value:
        return str(value)
    env_val = os.getenv(env_name)
    return env_val if env_val is not None else default

        