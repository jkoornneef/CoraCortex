"""
Tests for LLM provider configuration.

Covers:
- LLMProviderConfig dataclass and resolve_api_key()
- Provider parsing from YAML (built-in defaults, overrides, custom providers)
- Dynamic provider resolution in ChatAgent
- Health reporting of configured providers
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from src.config import AppConfig, LLMProviderConfig, _default_providers, _parse_providers
from src.llm.modality import ModelRoute, ProcessingTier
from src.llm.llmrequest import (
    ChatAgent,
    ProviderConfig,
    _built_in_providers,
    _resolve_providers,
)


# ---------------------------------------------------------------------------
# Tests: LLMProviderConfig
# ---------------------------------------------------------------------------

class TestLLMProviderConfig:
    """Test LLMProviderConfig dataclass."""

    def test_defaults(self):
        cfg = LLMProviderConfig()
        assert cfg.base_url == ""
        assert cfg.api_key == ""
        assert cfg.default_model == ""
        assert cfg.api_key_env == ""

    def test_resolve_api_key_from_field(self):
        cfg = LLMProviderConfig(api_key="sk-test")
        assert cfg.resolve_api_key() == "sk-test"

    def test_resolve_api_key_from_env(self):
        cfg = LLMProviderConfig(api_key="fallback", api_key_env="TEST_PROVIDER_KEY_12345")
        with patch.dict("os.environ", {"TEST_PROVIDER_KEY_12345": "env-key"}):
            assert cfg.resolve_api_key() == "env-key"

    def test_resolve_api_key_env_takes_precedence(self):
        cfg = LLMProviderConfig(api_key="field-key", api_key_env="TEST_PROVIDER_KEY_67890")
        with patch.dict("os.environ", {"TEST_PROVIDER_KEY_67890": "env-key"}):
            assert cfg.resolve_api_key() == "env-key"

    def test_resolve_api_key_env_not_set_falls_back(self):
        cfg = LLMProviderConfig(api_key="fallback", api_key_env="NONEXISTENT_VAR_XYZ")
        assert cfg.resolve_api_key() == "fallback"

    def test_to_dict_redacts_api_key(self):
        cfg = LLMProviderConfig(
            base_url="http://localhost:11434/v1",
            api_key="secret",
            default_model="llama3.1",
            api_key_env="MY_KEY",
        )
        d = cfg.to_dict()
        assert d["base_url"] == "http://localhost:11434/v1"
        assert d["default_model"] == "llama3.1"
        assert d["api_key_env"] == "MY_KEY"
        assert "secret" not in str(d)


# ---------------------------------------------------------------------------
# Tests: Default providers
# ---------------------------------------------------------------------------

class TestDefaultProviders:
    """Test built-in provider defaults."""

    def test_has_ollama(self):
        providers = _default_providers()
        assert "ollama" in providers
        assert providers["ollama"].base_url == "http://localhost:11434/v1"
        assert providers["ollama"].default_model == "llama3.1"

    def test_has_openai(self):
        providers = _default_providers()
        assert "openai" in providers
        assert providers["openai"].default_model == "gpt-4o"

    def test_has_google(self):
        providers = _default_providers()
        assert "google" in providers
        assert providers["google"].default_model == "gemini-2.0-flash"


# ---------------------------------------------------------------------------
# Tests: _parse_providers
# ---------------------------------------------------------------------------

class TestParseProviders:
    """Test provider parsing from YAML data."""

    def test_empty_data_returns_defaults(self):
        providers = _parse_providers({})
        assert "ollama" in providers
        assert "openai" in providers
        assert "google" in providers

    def test_override_builtin_field(self):
        providers = _parse_providers({
            "ollama": {"base_url": "http://custom:11434/v1", "default_model": "mixtral"},
        })
        assert providers["ollama"].base_url == "http://custom:11434/v1"
        assert providers["ollama"].default_model == "mixtral"
        # Other fields preserved from defaults
        assert providers["ollama"].api_key == "ollama"

    def test_add_custom_provider(self):
        providers = _parse_providers({
            "openrouter": {
                "base_url": "https://openrouter.ai/api/v1",
                "api_key": "",
                "api_key_env": "OPENROUTER_API_KEY",
                "default_model": "mistralai/mixtral-8x7b-instruct",
            },
        })
        assert "openrouter" in providers
        assert providers["openrouter"].base_url == "https://openrouter.ai/api/v1"
        assert providers["openrouter"].default_model == "mistralai/mixtral-8x7b-instruct"
        assert providers["openrouter"].api_key_env == "OPENROUTER_API_KEY"
        # Built-ins still present
        assert "ollama" in providers

    def test_disable_builtin_provider(self):
        providers = _parse_providers({
            "google": {"enabled": False},
        })
        assert "google" not in providers
        assert "ollama" in providers

    def test_multiple_custom_providers(self):
        providers = _parse_providers({
            "openrouter": {"base_url": "https://openrouter.ai/api/v1", "default_model": "mixtral"},
            "mimo": {"base_url": "https://api.mimo.xiaomi.com/v1", "default_model": "mimo-7b"},
        })
        assert "openrouter" in providers
        assert "mimo" in providers
        assert providers["mimo"].default_model == "mimo-7b"

    def test_non_dict_entries_ignored(self):
        providers = _parse_providers({"ollama": "not-a-dict"})
        assert providers["ollama"].base_url == "http://localhost:11434/v1"


# ---------------------------------------------------------------------------
# Tests: _resolve_providers (llmrequest.py)
# ---------------------------------------------------------------------------

class TestResolveProviders:
    """Test provider resolution from LLMProviderConfig → ProviderConfig."""

    def test_none_returns_builtins(self):
        result = _resolve_providers(None)
        assert "ollama" in result
        assert isinstance(result["ollama"], ProviderConfig)

    def test_from_config_providers(self):
        configs = {
            "ollama": LLMProviderConfig(
                base_url="http://custom:11434/v1",
                api_key="test",
                default_model="mixtral",
            ),
            "my_provider": LLMProviderConfig(
                base_url="https://my-api.com/v1",
                api_key="key123",
                default_model="my-model",
            ),
        }
        result = _resolve_providers(configs)
        assert result["ollama"].base_url == "http://custom:11434/v1"
        assert result["ollama"].default_model == "mixtral"
        assert result["my_provider"].base_url == "https://my-api.com/v1"
        assert result["my_provider"].default_model == "my-model"


# ---------------------------------------------------------------------------
# Tests: ChatAgent dynamic provider lookup
# ---------------------------------------------------------------------------

class TestChatAgentProviders:
    """Test ChatAgent with dynamic provider configs."""

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="Unknown provider"):
            ChatAgent(provider="nonexistent_xyz")

    def test_unknown_provider_lists_available(self):
        with pytest.raises(ValueError, match="Available:"):
            ChatAgent(provider="nonexistent_xyz")

    def test_custom_provider_accepted(self):
        """A custom provider from config should be usable."""
        configs = {
            "custom_llm": LLMProviderConfig(
                base_url="https://api.custom.com/v1",
                api_key="test-key",
                default_model="custom-model",
            ),
        }
        # This should NOT raise — the provider is known
        agent = ChatAgent(provider="custom_llm", provider_configs=configs)
        assert agent.model == "custom-model"

    def test_builtin_provider_still_works(self):
        """Built-in ollama should work without any config."""
        agent = ChatAgent(provider="ollama")
        assert agent.model == "llama3.1"


# ---------------------------------------------------------------------------
# Tests: AppConfig providers integration
# ---------------------------------------------------------------------------

class TestAppConfigProviders:
    """Test that AppConfig loads providers correctly."""

    def test_default_config_has_providers(self):
        config = AppConfig()
        assert config.providers is not None
        assert "ollama" in config.providers
        assert "openai" in config.providers
        assert "google" in config.providers

    def test_yaml_providers_override(self, tmp_path: Path):
        yaml_content = """
providers:
  ollama:
    base_url: "http://custom:11434/v1"
    default_model: "mixtral"
  openrouter:
    base_url: "https://openrouter.ai/api/v1"
    api_key_env: "OPENROUTER_API_KEY"
    default_model: "mistralai/mixtral-8x7b-instruct"
"""
        config_path = tmp_path / "app.yaml"
        config_path.write_text(yaml_content, encoding="utf-8")
        config = AppConfig.from_file(str(config_path))

        assert config.providers["ollama"].base_url == "http://custom:11434/v1"
        assert config.providers["ollama"].default_model == "mixtral"
        assert "openrouter" in config.providers
        assert config.providers["openrouter"].default_model == "mistralai/mixtral-8x7b-instruct"

    def test_yaml_disable_provider(self, tmp_path: Path):
        yaml_content = """
providers:
  google:
    enabled: false
"""
        config_path = tmp_path / "app.yaml"
        config_path.write_text(yaml_content, encoding="utf-8")
        config = AppConfig.from_file(str(config_path))

        assert "google" not in config.providers
        assert "ollama" in config.providers

    def test_model_routes_still_work_with_providers(self, tmp_path: Path):
        yaml_content = """
models:
  analysis:
    provider: "ollama"
    model: "mixtral"
    tier: "fast"
providers:
  ollama:
    base_url: "http://custom:11434/v1"
    default_model: "mixtral"
"""
        config_path = tmp_path / "app.yaml"
        config_path.write_text(yaml_content, encoding="utf-8")
        config = AppConfig.from_file(str(config_path))

        # Model routes are independent of provider configs
        assert config.model_routes["analysis"].provider == "ollama"
        assert config.model_routes["analysis"].model == "mixtral"
        # Provider config is also updated
        assert config.providers["ollama"].base_url == "http://custom:11434/v1"


# ---------------------------------------------------------------------------
# Tests: Health reporting with providers
# ---------------------------------------------------------------------------

class TestHealthProviders:
    """Test that health check reports provider details."""

    def test_reports_available_providers(self):
        from src.health import check_llm_providers
        config = AppConfig()
        status = check_llm_providers(config)
        assert status.state.value == "ok"
        assert "available_providers" in status.details
        assert "ollama" in status.details["available_providers"]
        assert "routes" in status.details
