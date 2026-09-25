"""Tests for MemoryConfig (memory.json/memory.md sync settings)."""

from src.config import AppConfig, MemoryConfig


class TestMemoryConfigDefaults:
    def test_default_config_has_memory(self):
        config = AppConfig()
        assert config.memory is not None
        assert config.memory.enabled is True
        assert config.memory.sync_interval_minutes == 5
        assert config.memory.sync_on_shutdown is True


class TestMemoryConfigYaml:
    def test_yaml_memory_section(self, tmp_path):
        config_file = tmp_path / "app.yaml"
        config_file.write_text(
            "memory:\n"
            "  enabled: false\n"
            "  sync_interval_minutes: 10\n"
            "  sync_on_shutdown: false\n",
            encoding="utf-8",
        )
        config = AppConfig.from_file(str(config_file))
        assert config.memory.enabled is False
        assert config.memory.sync_interval_minutes == 10
        assert config.memory.sync_on_shutdown is False

    def test_env_override_for_shutdown_sync(self, tmp_path, monkeypatch):
        config_file = tmp_path / "app.yaml"
        config_file.write_text(
            "memory:\n"
            "  sync_on_shutdown: true\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("CORA_MEMORY_SYNC_ON_SHUTDOWN", "false")
        config = AppConfig.from_file(str(config_file))
        assert config.memory.sync_on_shutdown is False

    def test_memory_config_direct_construction(self):
        cfg = MemoryConfig(enabled=False, sync_interval_minutes=15, sync_on_shutdown=False)
        assert cfg.enabled is False
        assert cfg.sync_interval_minutes == 15
        assert cfg.sync_on_shutdown is False
