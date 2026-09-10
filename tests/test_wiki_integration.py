import json
from unittest.mock import MagicMock

from src.config import AppConfig, WikiAutoPromoteConfig
from src.response.generator import ResponseGenerator, WikiWriteProposal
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


# ---------------------------------------------------------------------------
# Tests: WikiAutoPromoteConfig
# ---------------------------------------------------------------------------

class TestWikiAutoPromoteConfig:
    """Test WikiAutoPromoteConfig dataclass."""

    def test_defaults(self):
        cfg = WikiAutoPromoteConfig()
        assert cfg.enabled is False
        assert cfg.min_confidence == 0.7
        assert cfg.page_types == []
        assert cfg.tags == []

    def test_custom_values(self):
        cfg = WikiAutoPromoteConfig(
            enabled=True,
            min_confidence=0.9,
            page_types=["travel", "reference"],
            tags=["important"],
        )
        assert cfg.enabled is True
        assert cfg.min_confidence == 0.9
        assert cfg.page_types == ["travel", "reference"]
        assert cfg.tags == ["important"]


# ---------------------------------------------------------------------------
# Tests: AppConfig wiki_auto_promote parsing
# ---------------------------------------------------------------------------

class TestAppConfigWikiPromote:
    """Test that AppConfig loads wiki auto-promote settings."""

    def test_default_config_has_wiki_auto_promote(self):
        config = AppConfig()
        assert config.wiki_auto_promote is not None
        assert config.wiki_auto_promote.enabled is False
        assert config.wiki_auto_promote.min_confidence == 0.7

    def test_yaml_wiki_auto_promote(self, tmp_path):
        config_file = tmp_path / "app.yaml"
        config_file.write_text(
            "wiki:\n"
            "  auto_promote:\n"
            "    enabled: true\n"
            "    min_confidence: 0.85\n"
            "    page_types:\n"
            "      - travel\n"
            "      - reference\n"
            "    tags:\n"
            "      - verified\n",
            encoding="utf-8",
        )
        config = AppConfig.from_file(str(config_file))
        assert config.wiki_auto_promote.enabled is True
        assert config.wiki_auto_promote.min_confidence == 0.85
        assert config.wiki_auto_promote.page_types == ["travel", "reference"]
        assert config.wiki_auto_promote.tags == ["verified"]

    def test_env_override_enables_auto_promote(self, tmp_path, monkeypatch):
        config_file = tmp_path / "app.yaml"
        config_file.write_text(
            "wiki:\n"
            "  auto_promote:\n"
            "    enabled: false\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("CORA_WIKI_AUTO_PROMOTE", "true")
        config = AppConfig.from_file(str(config_file))
        assert config.wiki_auto_promote.enabled is True

    def test_env_override_disables_auto_promote(self, tmp_path, monkeypatch):
        config_file = tmp_path / "app.yaml"
        config_file.write_text(
            "wiki:\n"
            "  auto_promote:\n"
            "    enabled: true\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("CORA_WIKI_AUTO_PROMOTE", "false")
        config = AppConfig.from_file(str(config_file))
        assert config.wiki_auto_promote.enabled is False


# ---------------------------------------------------------------------------
# Tests: _should_auto_promote logic
# ---------------------------------------------------------------------------

class TestShouldAutoPromote:
    """Test the auto-promotion gating logic."""

    def _make_assistant(self, **promote_kwargs):
        """Create a minimal assistant mock with _should_auto_promote."""
        from src.main import PersonalAssistant
        from src.config import AppConfig, WikiAutoPromoteConfig
        # We only need the config and the method, not a full assistant
        config = AppConfig(
            wiki_auto_promote=WikiAutoPromoteConfig(**promote_kwargs),
        )
        # Create a minimal object that has the config and the method
        class _MinAssistant:
            pass
        obj = _MinAssistant()
        obj.config = config
        obj._should_auto_promote = PersonalAssistant._should_auto_promote.__get__(obj)
        return obj

    def test_legacy_auto_wiki_write_unconditional(self):
        """Legacy auto_wiki_write flag promotes unconditionally."""
        asst = self._make_assistant(enabled=False)
        asst.config = AppConfig(
            auto_wiki_write=True,
            wiki_auto_promote=WikiAutoPromoteConfig(enabled=False),
        )
        proposal = WikiWriteProposal(
            page_type="test", slug="t", title="T", content="C",
            sources=("s",), confidence=0.1,
        )
        assert asst._should_auto_promote(proposal) is True

    def test_disabled_config_rejects(self):
        asst = self._make_assistant(enabled=False)
        proposal = WikiWriteProposal(
            page_type="test", slug="t", title="T", content="C",
            sources=("s",), confidence=0.99,
        )
        assert asst._should_auto_promote(proposal) is False

    def test_enabled_below_confidence_rejects(self):
        asst = self._make_assistant(enabled=True, min_confidence=0.7)
        proposal = WikiWriteProposal(
            page_type="test", slug="t", title="T", content="C",
            sources=("s",), confidence=0.5,
        )
        assert asst._should_auto_promote(proposal) is False

    def test_enabled_above_confidence_accepts(self):
        asst = self._make_assistant(enabled=True, min_confidence=0.7)
        proposal = WikiWriteProposal(
            page_type="test", slug="t", title="T", content="C",
            sources=("s",), confidence=0.85,
        )
        assert asst._should_auto_promote(proposal) is True

    def test_exact_confidence_boundary_accepts(self):
        asst = self._make_assistant(enabled=True, min_confidence=0.7)
        proposal = WikiWriteProposal(
            page_type="test", slug="t", title="T", content="C",
            sources=("s",), confidence=0.7,
        )
        assert asst._should_auto_promote(proposal) is True

    def test_page_type_filter_allows_matching(self):
        asst = self._make_assistant(enabled=True, page_types=["travel", "reference"])
        proposal = WikiWriteProposal(
            page_type="travel", slug="t", title="T", content="C",
            sources=("s",), confidence=0.9,
        )
        assert asst._should_auto_promote(proposal) is True

    def test_page_type_filter_rejects_non_matching(self):
        asst = self._make_assistant(enabled=True, page_types=["travel"])
        proposal = WikiWriteProposal(
            page_type="recipe", slug="t", title="T", content="C",
            sources=("s",), confidence=0.9,
        )
        assert asst._should_auto_promote(proposal) is False

    def test_page_type_empty_list_allows_all(self):
        asst = self._make_assistant(enabled=True, page_types=[])
        proposal = WikiWriteProposal(
            page_type="anything", slug="t", title="T", content="C",
            sources=("s",), confidence=0.9,
        )
        assert asst._should_auto_promote(proposal) is True

    def test_tag_filter_allows_matching(self):
        asst = self._make_assistant(enabled=True, tags=["verified", "important"])
        proposal = WikiWriteProposal(
            page_type="test", slug="t", title="T", content="C",
            sources=("s",), confidence=0.9, tags=("verified",),
        )
        assert asst._should_auto_promote(proposal) is True

    def test_tag_filter_rejects_non_matching(self):
        asst = self._make_assistant(enabled=True, tags=["verified"])
        proposal = WikiWriteProposal(
            page_type="test", slug="t", title="T", content="C",
            sources=("s",), confidence=0.9, tags=("unverified",),
        )
        assert asst._should_auto_promote(proposal) is False

    def test_tag_empty_list_allows_all(self):
        asst = self._make_assistant(enabled=True, tags=[])
        proposal = WikiWriteProposal(
            page_type="test", slug="t", title="T", content="C",
            sources=("s",), confidence=0.9, tags=("anything",),
        )
        assert asst._should_auto_promote(proposal) is True

    def test_all_filters_combined(self):
        """All filters must pass for promotion."""
        asst = self._make_assistant(
            enabled=True,
            min_confidence=0.7,
            page_types=["travel"],
            tags=["verified"],
        )
        # Passes all
        good = WikiWriteProposal(
            page_type="travel", slug="t", title="T", content="C",
            sources=("s",), confidence=0.9, tags=("verified",),
        )
        assert asst._should_auto_promote(good) is True

        # Fails confidence
        low_conf = WikiWriteProposal(
            page_type="travel", slug="t", title="T", content="C",
            sources=("s",), confidence=0.3, tags=("verified",),
        )
        assert asst._should_auto_promote(low_conf) is False

        # Fails page type
        wrong_type = WikiWriteProposal(
            page_type="recipe", slug="t", title="T", content="C",
            sources=("s",), confidence=0.9, tags=("verified",),
        )
        assert asst._should_auto_promote(wrong_type) is False

        # Fails tag
        wrong_tag = WikiWriteProposal(
            page_type="travel", slug="t", title="T", content="C",
            sources=("s",), confidence=0.9, tags=("unverified",),
        )
        assert asst._should_auto_promote(wrong_tag) is False
