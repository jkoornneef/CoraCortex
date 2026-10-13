"""Plugin host: config contract, shared deps, launch-time registration.

Code-first, LLM second.  Soft-coding here means *how plugins are found,
configured, and registered* — not how they decide or execute.  Orchestrators
own the turn after activation; SkillPlugins stay LLM-invoked tools.

Config layout (per plugin):
    config/<plugin_name>.yaml   preferred
    config/<plugin_name>.json   alternative
    legacy multi-plugin files   fallback so existing installs keep working
        - config/orchestrator_plugins.json[name]
        - config/capabilities_plugins.yaml → capabilities_plugins[name]

A missing or malformed file degrades to defaults; a bad plugin config must
never stop the app from booting.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_DIR = Path("./config")

PluginFactory = Callable[["PluginDeps", "PluginConfig"], Any]


class SupportsPluginConfig(Protocol):
    """What every host-loaded plugin factory returns after construction."""

    # Plugins may be SkillPlugin or OrchestratorPlugin; typing stays Any.


# ---------------------------------------------------------------------------
# Config contract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PluginConfig:
    """Common config returned by the host for any plugin family.

    ``is_enabled`` is the only key every plugin must honour.  ``settings``
    holds the raw mapping from the dedicated file (or the legacy block);
    plugins keep any extended shape private to their own code.
    """

    name: str
    is_enabled: bool = True
    settings: Mapping[str, Any] = field(default_factory=dict)
    #: "file" when config/<name>.yaml|.json existed; else "legacy" | "default"
    source: str = "default"

    def get(self, key: str, default: Any = None) -> Any:
        return self.settings.get(key, default)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.settings)


def _as_bool(value: Any, default: bool = False) -> bool:
    """Coerce YAML/JSON values to bool, tolerating strings and junk."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    return default


# ---------------------------------------------------------------------------
# File readers
# ---------------------------------------------------------------------------


def _read_yaml(path: Path) -> dict[str, Any] | None:
    try:
        import yaml
    except ImportError:  # pragma: no cover - yaml is a hard dep in practice
        logger.warning("PyYAML unavailable; cannot read %s", path)
        return None
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 — degrade, never block boot
        logger.warning("Could not read %s (%s) — ignoring", path, exc)
        return None
    return loaded if isinstance(loaded, dict) else None


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read %s (%s) — ignoring", path, exc)
        return None
    return loaded if isinstance(loaded, dict) else None


def load_dedicated_settings(
    name: str, config_dir: Path | None = None
) -> dict[str, Any] | None:
    """Load ``config/<name>.yaml|.yml|.json`` if present.  ``None`` if not."""
    root = Path(config_dir) if config_dir is not None else DEFAULT_CONFIG_DIR
    for suffix, reader in (
        (".yaml", _read_yaml),
        (".yml", _read_yaml),
        (".json", _read_json),
    ):
        path = root / f"{name}{suffix}"
        if path.exists():
            data = reader(path)
            if data is not None:
                return data
    return None


def load_legacy_orchestrator_settings(
    name: str, config_dir: Path | None = None
) -> dict[str, Any] | None:
    """Fallback: ``orchestrator_plugins.json[name]``."""
    root = Path(config_dir) if config_dir is not None else DEFAULT_CONFIG_DIR
    path = root / "orchestrator_plugins.json"
    if not path.exists():
        return None
    data = _read_json(path)
    if not data:
        return None
    entry = data.get(name)
    return dict(entry) if isinstance(entry, dict) else None


def load_legacy_capability_settings(
    name: str, config_dir: Path | None = None
) -> dict[str, Any] | None:
    """Fallback: ``capabilities_plugins.yaml`` → ``capabilities_plugins[name]``."""
    root = Path(config_dir) if config_dir is not None else DEFAULT_CONFIG_DIR
    path = root / "capabilities_plugins.yaml"
    if not path.exists():
        return None
    data = _read_yaml(path)
    if not data:
        return None
    block = data.get("capabilities_plugins")
    if not isinstance(block, dict):
        return None
    entry = block.get(name)
    return dict(entry) if isinstance(entry, dict) else None


def resolve_plugin_config(
    name: str,
    config_dir: Path | None = None,
    *,
    family: str = "capability",
) -> PluginConfig:
    """Build a :class:`PluginConfig` for *name*.

    Order: dedicated file → legacy multi-plugin block → defaults.
    ``is_enabled`` defaults to True (historical behaviour).
    """
    root = Path(config_dir) if config_dir is not None else DEFAULT_CONFIG_DIR

    dedicated = load_dedicated_settings(name, root)
    if dedicated is not None:
        settings = dedicated
        source = "file"
    else:
        settings = None
        if family == "orchestrator":
            settings = load_legacy_orchestrator_settings(name, root)
        elif family == "capability":
            settings = load_legacy_capability_settings(name, root)
        if settings is None:
            settings = {}
            source = "default"
        else:
            source = "legacy"

    enabled = _as_bool(settings.get("enabled", True), True)
    return PluginConfig(
        name=name,
        is_enabled=enabled,
        settings=settings,
        source=source,
    )


# ---------------------------------------------------------------------------
# Shared dependencies
# ---------------------------------------------------------------------------


@dataclass
class PluginDeps:
    """Bag of host services factories may pull from.

    Plugins must not reach into ``PersonalAssistant``.  Anything a factory
    needs should ride here (or in :attr:`extras`).
    """

    #: AppConfig (locale, data_root, chat_email, …)
    app: Any
    #: AppRegistry (skill_registry + orchestrator_registry)
    registry: Any
    config_dir: Path = DEFAULT_CONFIG_DIR
    model_router: Any = None
    #: Orchestrator-style ``(prompt, system=...) -> str`` helper
    llm_call: Callable[..., str] | None = None
    calendar_store: Any = None
    todo_store: Any = None
    extras: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Host
# ---------------------------------------------------------------------------


class PluginHost:
    """Registers capability and orchestrator plugins at launch.

    ``main.py`` builds one :class:`PluginDeps`, iterates the built-in
    factory lists, and never hand-wires individual plugins again.
    """

    def __init__(self, deps: PluginDeps) -> None:
        self.deps = deps
        #: name → constructed plugin (only when enabled and created)
        self.capabilities: dict[str, Any] = {}
        self.orchestrators: dict[str, Any] = {}
        self.configs: dict[str, PluginConfig] = {}

    # -- capabilities ----------------------------------------------------

    def register_capability(
        self, name: str, factory: PluginFactory
    ) -> Any | None:
        """Load *name* config, call *factory*, register on the skill registry.

        Returns the instance (or ``None`` when disabled / factory refused).
        """
        cfg = resolve_plugin_config(
            name, self.deps.config_dir, family="capability"
        )
        self.configs[name] = cfg
        if not cfg.is_enabled:
            logger.info(
                "Capability plugin %s disabled (config source=%s)",
                name, cfg.source,
            )
            return None
        try:
            plugin = factory(self.deps, cfg)
        except Exception as exc:  # noqa: BLE001 — one bad plugin ≠ dead boot
            logger.error("Capability plugin %s failed to create: %s", name, exc)
            return None
        if plugin is None:
            logger.info(
                "Capability plugin %s not registered (factory returned None)",
                name,
            )
            return None
        self.deps.registry.register_skill(name, plugin)
        if self.deps.model_router is not None and hasattr(
            plugin, "set_model_router"
        ):
            plugin.set_model_router(self.deps.model_router)
        self.capabilities[name] = plugin
        return plugin

    # -- orchestrators ---------------------------------------------------

    def register_orchestrator(
        self, name: str, factory: PluginFactory
    ) -> Any | None:
        """Load *name* config, call *factory*, register on the orchestrator registry."""
        cfg = resolve_plugin_config(
            name, self.deps.config_dir, family="orchestrator"
        )
        self.configs[name] = cfg
        if not cfg.is_enabled:
            logger.info(
                "Orchestrator plugin %s disabled (config source=%s)",
                name, cfg.source,
            )
            return None
        try:
            plugin = factory(self.deps, cfg)
        except Exception as exc:  # noqa: BLE001
            logger.error("Orchestrator plugin %s failed to create: %s", name, exc)
            return None
        if plugin is None:
            logger.info(
                "Orchestrator plugin %s not registered (factory returned None)",
                name,
            )
            return None
        self.deps.registry.orchestrator_registry.register(plugin)
        self.orchestrators[name] = plugin
        logger.info("Registered orchestrator: %s", name)
        return plugin
