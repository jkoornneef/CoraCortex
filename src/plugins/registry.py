# src/plugins/registry.py

from pathlib import Path
from typing import Dict, Optional
from src.plugins.base import DocumentPlugin
from src.plugins.tool_policy import PluginToolPolicy
from src.plugins.onenote.plugin import OneNotePlugin
from src.plugins.email.plugin import EmailPlugin
from src.plugins.music.plugin import MusicPlugin
from src.plugins.photos.plugin import PhotoAlbumPlugin
from src.google.gmail_plugin import GmailIngestionPlugin
from src.google.drive_plugin import GoogleDrivePlugin
from src.microsoft.outlook_plugin import OutlookIngestionPlugin
from src.microsoft.onedrive_plugin import OneDrivePlugin
from src.mailcraft.email_plugin import MailCraftEmailPlugin
import json
import logging

logger = logging.getLogger(__name__)

class PluginRegistry:
    """
    Manage plugin discovery and instantiation.
    
    Each plugin entry in ``ingestion_plugins.json`` may include optional ``tools``
    and ``model_requirements`` blocks that are parsed into a
    :class:`PluginToolPolicy`.  The policy controls which LLM tools the
    plugin may request and what model capabilities it requires.
    
    Example ``ingestion_plugins.json`` entry with tool policy::
    
        {
            "music_collection": {
                "plugin_type": "music",
                "enabled": true,
                "config": {
                    "root_path": "G:/Music",
                    "source_type": "music"
                },
                "tools": {
                    "enabled": true,
                    "disallowed": ["write_file", "clipboard"]
                },
                "model_requirements": {
                    "vision": false,
                    "tools": true
                }
            }
        }
    """
    
    BUILT_IN_PLUGINS = {
        "onenote": OneNotePlugin,
        "email": EmailPlugin,
        "music_collection": MusicPlugin,
        "photo_album": PhotoAlbumPlugin,
        "gmail": GmailIngestionPlugin,
        "google_drive": GoogleDrivePlugin,
        "outlook_mail": OutlookIngestionPlugin,
        "mailcraft_email": MailCraftEmailPlugin,
        "onedrive": OneDrivePlugin,
        # "obsidian": ObsidianPlugin,  # Later
    }
    
    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = config_path or Path("./config/ingestion_plugins.json")
        self.plugins: Dict[str, DocumentPlugin] = {}
        self.plugin_configs: Dict[str, dict] = {}
        self.tool_policies: Dict[str, PluginToolPolicy] = {}
        
        self._load_configs()
    
    def _load_configs(self):
        """
        Load plugin configurations from file.
        
        Each entry is parsed for ``tools`` and ``model_requirements``
        blocks via :meth:`PluginToolPolicy.from_config`.
        """
        
        if not self.config_path.exists():
            return
        
        with open(self.config_path, 'r') as f:
            configs = json.load(f)
        
        for plugin_id, plugin_config in configs.items():
            if plugin_config.get("enabled", False):
                self.register_plugin_config(plugin_id, plugin_config)
    
    def register_plugin_config(self, plugin_id: str, config: dict):
        """
        Register a plugin configuration.
        
        Parameters
        ----------
        plugin_id:
            Unique identifier for this plugin instance.
        config:
            Full ``ingestion_plugins.json`` entry.  Recognised top-level keys:
            
            - ``plugin_type`` — plugin class key (required)
            - ``enabled`` — whether to load this plugin
            - ``config`` — plugin-specific settings (passed to the class)
            - ``tools`` — tool permission overrides (optional)
            - ``model_requirements`` — capability requirements (optional)
        """
        
        plugin_type = config.get("plugin_type")
        plugin_config = config.get("config", {})
        
        if plugin_type not in self.BUILT_IN_PLUGINS:
            raise ValueError(f"Unknown plugin type: {plugin_type}")
        
        self.plugin_configs[plugin_id] = config
        
        # Parse tool policy from ingestion_plugins.json
        policy = PluginToolPolicy.from_config(config)
        self.tool_policies[plugin_id] = policy
        
        if policy.tools_disallowed:
            logger.info(
                "Plugin %s: disallowed tools = %s",
                plugin_id, policy.tools_disallowed,
            )
        if not policy.tools_enabled:
            logger.info("Plugin %s: tools DISABLED (master kill switch)", plugin_id)
        
        # Instantiate plugin — pass tool_policy if the class accepts it
        plugin_class = self.BUILT_IN_PLUGINS[plugin_type]
        try:
            plugin = plugin_class(plugin_config, tool_policy=policy)
        except TypeError:
            # Backward compat: older plugins that don't accept tool_policy
            plugin = plugin_class(plugin_config)
            plugin.tool_policy = policy
        
        if not plugin.validate_config():
            # Expected — root_path is set dynamically when the user
            # registers a directory via the KB tab.
            logger.debug(
                "Plugin %s: root_path not yet set (will be updated by KB tab)",
                plugin_id,
            )
        
        self.plugins[plugin_id] = plugin
        print(f"✓ Registered plugin: {plugin_id} ({plugin_type})")
        if policy.tools_disallowed or not policy.tools_enabled:
            print(f"  └─ Tool policy: enabled={policy.tools_enabled}, "
                  f"disallowed={policy.tools_disallowed}")
    
    def get_tool_policy(self, plugin_id: str) -> PluginToolPolicy:
        """Return the tool policy for a registered plugin.
        
        Returns a fully permissive default policy if the plugin is
        not found or was registered without an explicit policy.
        """
        return self.tool_policies.get(plugin_id, PluginToolPolicy())
    
    def get_plugin(self, plugin_id: str) -> Optional[DocumentPlugin]:
        """Get a specific plugin by ID"""
        plugin = self.plugins.get(plugin_id)
        if plugin is None:
            # debug: this fires several times per message per sweep —
            # at INFO it drowned out the sync summaries.
            logger.debug("get_plugin(%s) -> None (registered plugins: %s)", plugin_id, list(self.plugins.keys()))
        else:
            logger.debug("get_plugin(%s) -> %s", plugin_id, type(plugin).__name__)
        return plugin
    
    def get_all_plugins(self) -> Dict[str, DocumentPlugin]:
        """Get all registered plugins"""
        return self.plugins
    
    def save_configs(self):
        """Save current plugin configs to file"""
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(self.config_path, 'w') as f:
            json.dump(self.plugin_configs, f, indent=2)

            