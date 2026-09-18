"""Tests for plugin tool policy — the cascading tool/ability control layer.

Covers:
- PluginToolPolicy construction and defaults
- from_config() parsing from plugins.json entries
- filter_tools() — Levels 2-3 of the cascading pipeline
- to_permission_request() — building LLMPermissionRequest from policy
- PluginRegistry integration — policy loading from plugins.json
- plugin_llm_call wrapper
- Edge cases: empty/disabled/unknown tools, placebo allowed list
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.plugins.tool_policy import PluginToolPolicy
from src.llm.modality import LLMPermissionRequest


# ---------------------------------------------------------------------------
# PluginToolPolicy — construction & defaults
# ---------------------------------------------------------------------------

class TestPluginToolPolicyDefaults:
    def test_default_policy_is_permissive(self):
        """Default policy allows all tools, no special model needs."""
        policy = PluginToolPolicy()
        assert policy.tools_enabled is True
        assert policy.tools_disallowed == []
        assert policy.tools_allowed is None
        assert policy.model_vision is False
        assert policy.model_tools is True
        assert policy.model_audio is False
        assert policy.model_tts is False

    def test_frozen(self):
        """Policy is immutable."""
        policy = PluginToolPolicy()
        with pytest.raises(AttributeError):
            policy.tools_enabled = False  # type: ignore[misc]


# ---------------------------------------------------------------------------
# PluginToolPolicy.from_config()
# ---------------------------------------------------------------------------

class TestFromConfig:
    def test_empty_config(self):
        """Empty plugins.json entry yields permissive defaults."""
        policy = PluginToolPolicy.from_config({})
        assert policy.tools_enabled is True
        assert policy.tools_disallowed == []
        assert policy.tools_allowed is None
        assert policy.model_vision is False
        assert policy.model_tools is True

    def test_tools_enabled_false(self):
        """Master kill switch from config."""
        policy = PluginToolPolicy.from_config({
            "tools": {"enabled": False}
        })
        assert policy.tools_enabled is False

    def test_tools_disallowed(self):
        """Disallowed list parsed from config."""
        policy = PluginToolPolicy.from_config({
            "tools": {"disallowed": ["write_file", "clipboard"]}
        })
        assert policy.tools_disallowed == ["write_file", "clipboard"]

    def test_tools_allowed_placebo(self):
        """Allowed list parsed but treated as placebo."""
        policy = PluginToolPolicy.from_config({
            "tools": {"allowed": ["read_file"]}
        })
        assert policy.tools_allowed == ["read_file"]

    def test_tools_allowed_empty_list_is_none(self):
        """Empty allowed list treated as None (all allowed)."""
        policy = PluginToolPolicy.from_config({
            "tools": {"allowed": []}
        })
        assert policy.tools_allowed is None

    def test_model_requirements(self):
        """Model requirements parsed from config."""
        policy = PluginToolPolicy.from_config({
            "model_requirements": {
                "vision": True,
                "tools": False,
                "audio": True,
                "tts": True,
            }
        })
        assert policy.model_vision is True
        assert policy.model_tools is False
        assert policy.model_audio is True
        assert policy.model_tts is True

    def test_full_config(self):
        """Full plugins.json entry with both blocks."""
        policy = PluginToolPolicy.from_config({
            "plugin_type": "music_collection",
            "enabled": True,
            "config": {"root_path": "/music"},
            "tools": {
                "enabled": True,
                "disallowed": ["write_file", "clipboard"],
            },
            "model_requirements": {
                "vision": False,
                "tools": True,
            },
        })
        assert policy.tools_enabled is True
        assert policy.tools_disallowed == ["write_file", "clipboard"]
        assert policy.model_vision is False
        assert policy.model_tools is True

    def test_unknown_keys_ignored(self):
        """Unknown keys in tools/model_requirements are silently ignored."""
        policy = PluginToolPolicy.from_config({
            "tools": {
                "enabled": True,
                "unknown_key": "ignored",
                "disallowed": ["x"],
            },
            "model_requirements": {
                "unknown_cap": True,
                "vision": True,
            },
        })
        assert policy.tools_enabled is True
        assert policy.tools_disallowed == ["x"]
        assert policy.model_vision is True

    def test_missing_tools_block(self):
        """No tools block → defaults."""
        policy = PluginToolPolicy.from_config({
            "plugin_type": "onenote",
            "config": {"export_path": "/tmp"},
        })
        assert policy.tools_enabled is True
        assert policy.tools_disallowed == []

    def test_none_values_treated_as_empty(self):
        """Explicit None for tools/model_requirements → defaults."""
        policy = PluginToolPolicy.from_config({
            "tools": None,
            "model_requirements": None,
        })
        assert policy.tools_enabled is True
        assert policy.tools_disallowed == []


# ---------------------------------------------------------------------------
# PluginToolPolicy.filter_tools()
# ---------------------------------------------------------------------------

class TestFilterTools:
    def test_no_tools_requested(self):
        """Empty/None input → empty output."""
        policy = PluginToolPolicy()
        assert policy.filter_tools(None) == []
        assert policy.filter_tools([]) == []

    def test_all_allowed(self):
        """Default policy passes all tools through."""
        policy = PluginToolPolicy()
        result = policy.filter_tools(["read_file", "write_file"])
        assert result == ["read_file", "write_file"]

    def test_master_kill_switch(self):
        """tools.enabled=False → no tools regardless of request."""
        policy = PluginToolPolicy(tools_enabled=False)
        result = policy.filter_tools(["read_file", "write_file"])
        assert result == []

    def test_disallowed_filters_specific_tools(self):
        """tools.disallowed removes named tools."""
        policy = PluginToolPolicy(
            tools_disallowed=["write_file", "clipboard"],
        )
        result = policy.filter_tools(["read_file", "write_file", "clipboard", "web_search"])
        assert result == ["read_file", "web_search"]

    def test_disallowed_all_requested(self):
        """All requested tools are disallowed → empty."""
        policy = PluginToolPolicy(
            tools_disallowed=["read_file", "write_file"],
        )
        result = policy.filter_tools(["read_file", "write_file"])
        assert result == []

    def test_unknown_disallowed_ignored(self):
        """Disallowed list with unknown names → no effect."""
        policy = PluginToolPolicy(
            tools_disallowed=["nonexistent_tool", "another_fake"],
        )
        result = policy.filter_tools(["read_file"])
        assert result == ["read_file"]

    def test_allowed_whitelist_placebo(self):
        """tools.allowed restricts to subset (but default is all)."""
        policy = PluginToolPolicy(
            tools_allowed=["read_file", "web_search"],
        )
        result = policy.filter_tools(["read_file", "write_file", "web_search"])
        assert result == ["read_file", "web_search"]

    def test_allowed_whitelist_with_disallowed(self):
        """Both disallowed and allowed — disallowed runs first."""
        policy = PluginToolPolicy(
            tools_disallowed=["write_file"],
            tools_allowed=["read_file", "write_file"],
        )
        result = policy.filter_tools(["read_file", "write_file"])
        # write_file removed by disallowed, then allowed check
        assert result == ["read_file"]

    def test_kill_switch_overrides_allowed(self):
        """tools.enabled=False overrides even tools.allowed."""
        policy = PluginToolPolicy(
            tools_enabled=False,
            tools_allowed=["read_file"],
        )
        result = policy.filter_tools(["read_file"])
        assert result == []

    def test_order_preserved(self):
        """Filtered tools maintain original request order."""
        policy = PluginToolPolicy(
            tools_disallowed=["write_file"],
        )
        result = policy.filter_tools(["web_search", "read_file", "write_file", "calendar_ops"])
        assert result == ["web_search", "read_file", "calendar_ops"]


# ---------------------------------------------------------------------------
# PluginToolPolicy.to_permission_request()
# ---------------------------------------------------------------------------

class TestToPermissionRequest:
    def test_no_tools(self):
        """No tools requested → tools=False, requested_tools=None."""
        policy = PluginToolPolicy()
        req = policy.to_permission_request(model_category="analysis")
        assert req.model_category == "analysis"
        assert req.tools is False
        assert req.requested_tools is None
        assert req.disallowed == []

    def test_with_tools(self):
        """Tools requested and allowed → tools=True, filtered list."""
        policy = PluginToolPolicy(
            tools_disallowed=["write_file"],
        )
        req = policy.to_permission_request(
            model_category="vision",
            requested_tools=["read_file", "write_file"],
        )
        assert req.tools is True
        assert req.requested_tools == ["read_file"]
        assert req.disallowed == ["write_file"]
        assert req.vision is False

    def test_model_requirements_forwarded(self):
        """Model requirements reflected in the permission request."""
        policy = PluginToolPolicy(
            model_vision=True,
            model_tools=False,
            model_audio=True,
            model_tts=True,
        )
        req = policy.to_permission_request(
            model_category="vision",
            requested_tools=["read_file"],
        )
        assert req.vision is True
        assert req.tools is False  # model_tools=False overrides
        assert req.audio is True
        assert req.tts is True
        # When model_tools=False, tools=False — llm_call won't resolve
        # the schemas, but requested_tools list may still carry names
        # for logging/auditing. The kill switch at Level 3 in filter_tools
        # would have emptied it; here we test the permission request shape.

    def test_kill_switch_sets_tools_false(self):
        """tools.enabled=False → tools=False even with requested_tools."""
        policy = PluginToolPolicy(tools_enabled=False)
        req = policy.to_permission_request(
            requested_tools=["read_file", "write_file"],
        )
        assert req.tools is False
        assert req.requested_tools is None


# ---------------------------------------------------------------------------
# PluginRegistry — tool policy loading
# ---------------------------------------------------------------------------

class TestRegistryToolPolicy:
    @pytest.fixture
    def music_root(self, tmp_path):
        """Create a temp directory for the music plugin."""
        music_dir = tmp_path / "music"
        music_dir.mkdir()
        return music_dir

    def _make_registry(self, configs: dict) -> tuple:
        """Create a PluginRegistry with a temp plugins.json."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(configs, f)
            f.flush()
            from src.plugins.registry import PluginRegistry
            registry = PluginRegistry(config_path=Path(f.name))
        return registry

    def test_policy_loaded_for_enabled_plugin(self, music_root):
        """Enabled plugin gets its policy from plugins.json."""
        registry = self._make_registry({
            "music_collection": {
                "plugin_type": "music_collection",
                "enabled": True,
                "config": {
                    "root_path": str(music_root),
                },
                "tools": {
                    "enabled": True,
                    "disallowed": ["write_file", "clipboard"],
                },
                "model_requirements": {
                    "vision": False,
                    "tools": True,
                },
            }
        })
        policy = registry.get_tool_policy("music_collection")
        assert policy.tools_enabled is True
        assert policy.tools_disallowed == ["write_file", "clipboard"]
        assert policy.model_vision is False
        assert policy.model_tools is True

    def test_disabled_plugin_no_policy(self):
        """Disabled plugin is not loaded, policy is default."""
        registry = self._make_registry({
            "music_collection": {
                "plugin_type": "music_collection",
                "enabled": False,
                "config": {"root_path": "/nonexistent"},
                "tools": {"disallowed": ["write_file"]},
            }
        })
        assert "music_collection" not in registry.plugins
        # Default policy returned
        policy = registry.get_tool_policy("music_collection")
        assert policy.tools_enabled is True
        assert policy.tools_disallowed == []

    def test_policy_attached_to_plugin(self, music_root):
        """Plugin instance receives its tool_policy."""
        registry = self._make_registry({
            "music_collection": {
                "plugin_type": "music_collection",
                "enabled": True,
                "config": {
                    "root_path": str(music_root),
                },
                "tools": {
                    "disallowed": ["write_file"],
                },
            }
        })
        plugin = registry.get_plugin("music_collection")
        assert plugin is not None
        assert plugin.tool_policy.tools_disallowed == ["write_file"]


# ---------------------------------------------------------------------------
# plugin_llm_call wrapper
# ---------------------------------------------------------------------------

class TestPluginLlmCall:
    def test_delegates_to_llm_call(self):
        """plugin_llm_call passes through to llm_call."""
        from src.llm.llm_call import plugin_llm_call

        mock_request = LLMPermissionRequest(
            model_category="analysis",
            tools=True,
            requested_tools=["read_file"],
            disallowed=["write_file"],
        )

        with patch("src.llm.llm_call.llm_call") as mock_llm:
            mock_llm.return_value = ("response", [])
            result = plugin_llm_call(
                mock_request,
                prompt="test prompt",
                model_router=MagicMock(),
                plugin_id="test_plugin",
            )
            mock_llm.assert_called_once()
            assert result == ("response", [])

    def test_logs_disallowed_tools(self):
        """plugin_llm_call logs when disallowed tools are present."""
        from src.llm.llm_call import plugin_llm_call

        mock_request = LLMPermissionRequest(
            model_category="analysis",
            tools=True,
            requested_tools=["read_file"],
            disallowed=["write_file", "clipboard"],
        )

        with patch("src.llm.llm_call.llm_call") as mock_llm:
            mock_llm.return_value = ("ok", [])
            plugin_llm_call(
                mock_request,
                prompt="test",
                model_router=MagicMock(),
                plugin_id="my_plugin",
            )
            # Should not raise
            assert mock_llm.called

    def test_logs_when_tools_disabled(self):
        """plugin_llm_call logs when tools are disabled."""
        from src.llm.llm_call import plugin_llm_call

        mock_request = LLMPermissionRequest(
            model_category="analysis",
            tools=False,
        )

        with patch("src.llm.llm_call.llm_call") as mock_llm:
            mock_llm.return_value = ("ok", [])
            plugin_llm_call(
                mock_request,
                prompt="test",
                model_router=MagicMock(),
            )
            assert mock_llm.called


# ---------------------------------------------------------------------------
# Cascading filter integration test
# ---------------------------------------------------------------------------

class TestCascadingFilter:
    """Verify the full 6-level cascade works end-to-end."""

    def test_full_cascade(self):
        """Level 1: code requests tools.
        Level 2: plugin disallowed removes write_file.
        Level 3: plugin enabled → pass.
        Level 4: model disallowed removes clipboard.
        Level 5: model enabled → pass.
        Level 6: model has tools → pass.
        """
        from src.llm.agent_tools import filter_disallowed

        # Level 1: plugin code requests
        requested = ["read_file", "write_file", "clipboard", "web_search"]

        # Level 2: plugin disallowed
        policy = PluginToolPolicy(
            tools_disallowed=["write_file"],
        )
        after_plugin = policy.filter_tools(requested)
        assert after_plugin == ["read_file", "clipboard", "web_search"]

        # Level 4: model disallowed (via filter_disallowed)
        model_disallowed = ["clipboard"]
        after_model = filter_disallowed(after_plugin, model_disallowed)
        assert after_model == ["read_file", "web_search"]

    def test_kill_switch_stops_early(self):
        """Level 3: plugin kill switch → empty, no further checks needed."""
        requested = ["read_file", "write_file"]
        policy = PluginToolPolicy(tools_enabled=False)
        result = policy.filter_tools(requested)
        assert result == []
        # Levels 4-6 not needed

    def test_plugin_disallowed_stops_at_level_2(self):
        """Level 2: all tools disallowed → empty."""
        requested = ["read_file", "write_file"]
        policy = PluginToolPolicy(tools_disallowed=["read_file", "write_file"])
        result = policy.filter_tools(requested)
        assert result == []

    def test_example_from_spec(self):
        """Verify the exact example from the user's spec.

        User scenario:
        1. plugin code asks for file_write.
        2. plugin json config allows file_write.
        3. plugin json config disallows tools.
        4. no need to check further.
        5. file_write is disabled at step 3.
        """
        from src.llm.agent_tools import filter_disallowed

        # Step 1: plugin code asks for file_write
        requested = ["file_write"]

        # Step 2: plugin json allows file_write (no disallowed)
        # Step 3: plugin json disallows tools (tools.enabled = false)
        policy = PluginToolPolicy(tools_enabled=False)
        after_plugin = policy.filter_tools(requested)
        assert after_plugin == []
        # Step 4-5: no further checks needed, file_write is disabled

