# src/plugins/registry.py

from pathlib import Path
from typing import Dict, Optional
from src.plugins.base import DocumentPlugin
from src.plugins.onenote.plugin import OneNotePlugin
from src.plugins.email.plugin import EmailPlugin
from src.plugins.music.plugin import MusicPlugin
from src.plugins.photos.plugin import PhotoAlbumPlugin
import json

class PluginRegistry:
    """
    Manage plugin discovery and instantiation.
    """
    
    BUILT_IN_PLUGINS = {
        "onenote": OneNotePlugin,
        "email": EmailPlugin,
        "music": MusicPlugin,
        "photo_album": PhotoAlbumPlugin,
        # "obsidian": ObsidianPlugin,  # Later
        # "google_workspace": GoogleWorkspacePlugin,  # Later
    }
    
    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = config_path or Path("./config/plugins.json")
        self.plugins: Dict[str, DocumentPlugin] = {}
        self.plugin_configs: Dict[str, dict] = {}
        
        self._load_configs()
    
    def _load_configs(self):
        """
        Load plugin configurations from file.
        
        Example config/plugins.json:
        {
            "onenote_exports": {
                "plugin_type": "onenote",
                "enabled": true,
                "config": {
                    "export_path": "c:/export/onenote/md",
                    "clean_html": true,
                    "extract_path_metadata": true
                }
            }
        }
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
        
        plugin_id: unique identifier for this plugin instance
        config: {
            "plugin_type": "onenote",
            "config": { ... }
        }
        """
        
        plugin_type = config.get("plugin_type")
        plugin_config = config.get("config", {})
        
        if plugin_type not in self.BUILT_IN_PLUGINS:
            raise ValueError(f"Unknown plugin type: {plugin_type}")
        
        self.plugin_configs[plugin_id] = config
        
        # Instantiate plugin
        plugin_class = self.BUILT_IN_PLUGINS[plugin_type]
        plugin = plugin_class(plugin_config)
        
        if not plugin.validate_config():
            raise ValueError(f"Invalid config for {plugin_id}")
        
        self.plugins[plugin_id] = plugin
        print(f"✓ Registered plugin: {plugin_id} ({plugin_type})")
    
    def get_plugin(self, plugin_id: str) -> Optional[DocumentPlugin]:
        """Get a specific plugin by ID"""
        return self.plugins.get(plugin_id)
    
    def get_all_plugins(self) -> Dict[str, DocumentPlugin]:
        """Get all registered plugins"""
        return self.plugins
    
    def save_configs(self):
        """Save current plugin configs to file"""
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(self.config_path, 'w') as f:
            json.dump(self.plugin_configs, f, indent=2)

            