from src.config import AppConfig
from src.wiki import WikiStore


def test_app_config_creates_wiki_runtime_directory(tmp_path):
    config = AppConfig(
        data_root=tmp_path / "data",
        kb_root=tmp_path / "kb",
        wiki_root=tmp_path / "wiki",
        task_root=tmp_path / "tasks",
    )

    config.ensure_directories()
    WikiStore(config.wiki_root).initialize()

    assert config.wiki_root.is_dir()
    assert (config.wiki_root / "index.md").exists()
    assert (config.wiki_root / "log.md").exists()


def test_auto_wiki_write_can_be_enabled_by_environment(tmp_path, monkeypatch):
    config_file = tmp_path / "app.yaml"
    config_file.write_text(
        "storage:\n"
        "  wiki_root: ./wiki\n"
        "  auto_wiki_write: false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CORA_AUTO_WIKI_WRITE", "true")

    config = AppConfig.from_file(str(config_file))

    assert config.auto_wiki_write is True
