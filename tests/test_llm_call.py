"""Tests for the LLM call framework: capability resolution, permission
requests, and the single llm_call entry point.

Covers:
- ModelRoute with capability fields
- ModelCapabilities intersection logic
- CapabilityResolver (YAML overrides × reported capabilities)
- LLMPermissionRequest
- llm_call() with mismatch logging
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.config import AppConfig
from src.llm.capability_resolver import (
    CapabilityResolver,
    _extract_reported_capabilities,
    _query_ollama_tags,
)
from src.llm.modality import (
    LLMPermissionRequest,
    ModelCapabilities,
    ModelRoute,
    ProcessingTier,
)
from src.llm.model_router import ModelRouter
from src.llm.model_routing.profiler.probe import ModelProfile


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _route(**kwargs) -> ModelRoute:
    """Build a ModelRoute with sensible defaults."""
    defaults = dict(provider="ollama", model="test-model", tier=ProcessingTier.STANDARD)
    defaults.update(kwargs)
    return ModelRoute(**defaults)


def _config(**overrides) -> AppConfig:
    """Build an AppConfig with minimal defaults for testing."""
    routes = overrides.pop("model_routes", {
        "analysis": _route(model="mistral"),
        "synthesis": _route(model="neural-chat"),
        "vision": _route(model="llava"),
        "speech": _route(model="whisper"),
        "video": _route(model="video-api"),
    })
    return AppConfig(model_routes=routes, **overrides)


# ---------------------------------------------------------------------------
# Tests: ModelRoute capability fields
# ---------------------------------------------------------------------------

class TestModelRouteCapabilities:
    """Test that ModelRoute carries capability override fields."""

    def test_defaults_are_none(self):
        route = _route()
        assert route.vision is None
        assert route.tools_enabled is None
        assert route.tools_disallowed == ()
        assert route.audio is None
        assert route.tts is None

    def test_explicit_overrides(self):
        route = _route(
            vision=True,
            tools_enabled=False,
            tools_disallowed=("file_write",),
            audio=True,
            tts=False,
        )
        assert route.vision is True
        assert route.tools_enabled is False
        assert route.tools_disallowed == ("file_write",)
        assert route.audio is True
        assert route.tts is False

    def test_frozen(self):
        route = _route()
        with pytest.raises(AttributeError):
            route.vision = True


# ---------------------------------------------------------------------------
# Tests: ModelCapabilities
# ---------------------------------------------------------------------------

class TestModelCapabilities:
    """Test the resolved capabilities dataclass."""

    def test_defaults(self):
        caps = ModelCapabilities(provider="ollama", model="test")
        assert caps.vision is False
        assert caps.tools is False
        assert caps.tools_disallowed == ()
        assert caps.audio is False
        assert caps.tts is False

    def test_explicit(self):
        caps = ModelCapabilities(
            provider="ollama",
            model="test",
            vision=True,
            tools=True,
            tools_disallowed=("file_write",),
            audio=False,
            tts=False,
        )
        assert caps.vision is True
        assert caps.tools is True
        assert caps.tools_disallowed == ("file_write",)


# ---------------------------------------------------------------------------
# Tests: LLMPermissionRequest
# ---------------------------------------------------------------------------

class TestLLMPermissionRequest:
    """Test the permission request dataclass."""

    def test_basic(self):
        req = LLMPermissionRequest(model_category="analysis")
        assert req.model_category == "analysis"
        assert req.vision is False
        assert req.tools is False

    def test_with_capabilities(self):
        req = LLMPermissionRequest(
            model_category="synthesis",
            vision=False,
            tools=True,
            audio=False,
            tts=False,
        )
        assert req.model_category == "synthesis"
        assert req.tools is True


# ---------------------------------------------------------------------------
# Tests: _extract_reported_capabilities
# ---------------------------------------------------------------------------

class TestExtractReportedCapabilities:
    """Test Ollama /api/show response parsing."""

    def test_vision_and_tools(self):
        info = {"capabilities": ["vision", "tools"]}
        caps = _extract_reported_capabilities(info)
        assert caps["vision"] is True
        assert caps["tools"] is True
        assert caps["audio"] is False
        assert caps["tts"] is False

    def test_empty_capabilities(self):
        caps = _extract_reported_capabilities({"capabilities": []})
        assert caps["vision"] is False
        assert caps["tools"] is False

    def test_string_capability(self):
        caps = _extract_reported_capabilities({"capabilities": "vision"})
        assert caps["vision"] is True

    def test_no_capabilities_key(self):
        caps = _extract_reported_capabilities({})
        assert caps["vision"] is False
        assert caps["tools"] is False

    def test_audio_and_tts(self):
        info = {"capabilities": ["audio", "tts"]}
        caps = _extract_reported_capabilities(info)
        assert caps["audio"] is True
        assert caps["tts"] is True


# ---------------------------------------------------------------------------
# Tests: _query_ollama_show
# ---------------------------------------------------------------------------

class TestQueryOllamaTags:
    """Test the single-call Ollama /api/tags query."""

    @staticmethod
    def _client(payload):
        """Build a mock httpx.Client returning *payload* from GET."""
        mock_resp = MagicMock()
        mock_resp.json.return_value = payload
        mock_resp.raise_for_status = MagicMock()
        client = MagicMock()
        client.get.return_value = mock_resp
        client.__enter__ = MagicMock(return_value=client)
        client.__exit__ = MagicMock(return_value=False)
        return client

    def test_strips_v1_suffix(self):
        """Should strip /v1 from the base URL to hit native Ollama API."""
        payload = {"models": [{"name": "mistral:latest",
                               "capabilities": ["vision"],
                               "digest": "abc123"}]}
        with patch("src.llm.capability_resolver.httpx.Client") as MockClient:
            client = self._client(payload)
            MockClient.return_value = client

            result = _query_ollama_tags("http://localhost:11434/v1")

            client.get.assert_called_once_with(
                "http://localhost:11434/api/tags",
            )
            assert result["mistral:latest"]["capabilities"] == ["vision"]
            assert result["mistral:latest"]["digest"] == "abc123"

    def test_registers_alias_forms(self):
        """A config saying 'mistral' must resolve against 'mistral:latest'."""
        payload = {"models": [{"name": "mistral:latest",
                               "capabilities": ["tools"],
                               "digest": "d1"}]}
        with patch("src.llm.capability_resolver.httpx.Client") as MockClient:
            MockClient.return_value = self._client(payload)
            result = _query_ollama_tags("http://localhost:11434")

        assert "mistral" in result            # bare stem
        assert "mistral:latest" in result     # exact name
        assert result["mistral"]["digest"] == "d1"

    def test_no_v1_suffix(self):
        """Should use the base URL as-is when no /v1 suffix."""
        payload = {"models": [{"name": "m", "capabilities": []}]}
        with patch("src.llm.capability_resolver.httpx.Client") as MockClient:
            client = self._client(payload)
            MockClient.return_value = client

            _query_ollama_tags("http://localhost:11434")

            client.get.assert_called_once_with(
                "http://localhost:11434/api/tags",
            )

    def test_one_call_covers_many_models(self):
        """The point of /api/tags: every model in a single request."""
        payload = {"models": [
            {"name": "a:latest", "capabilities": ["tools"], "digest": "1"},
            {"name": "b:latest", "capabilities": ["vision"], "digest": "2"},
            {"name": "c:latest", "capabilities": [], "digest": "3"},
        ]}
        with patch("src.llm.capability_resolver.httpx.Client") as MockClient:
            client = self._client(payload)
            MockClient.return_value = client
            result = _query_ollama_tags("http://localhost:11434")

        client.get.assert_called_once()
        assert len({v["digest"] for v in result.values()}) == 3

    def test_returns_none_on_failure(self):
        """Should return None when the HTTP call fails."""
        with patch("src.llm.capability_resolver.httpx.Client") as MockClient:
            client = MagicMock()
            client.get.side_effect = Exception("connection refused")
            client.__enter__ = MagicMock(return_value=client)
            client.__exit__ = MagicMock(return_value=False)
            MockClient.return_value = client

            assert _query_ollama_tags("http://localhost:11434/v1") is None

    def test_returns_none_on_empty_model_list(self):
        """An empty catalogue is a failure, not an empty success."""
        with patch("src.llm.capability_resolver.httpx.Client") as MockClient:
            MockClient.return_value = self._client({"models": []})
            assert _query_ollama_tags("http://localhost:11434") is None


# ---------------------------------------------------------------------------
# Tests: CapabilityResolver
# ---------------------------------------------------------------------------

class TestCapabilityResolver:
    """Test the capability resolver intersection logic."""

    def test_disabled_wins_over_reported(self):
        """YAML False overrides a reported True capability."""
        route = _route(vision=False)
        reported = {"vision": True, "tools": False, "audio": False, "tts": False}
        caps = CapabilityResolver._intersect(route, reported)
        assert caps.vision is False

    def test_reported_wins_when_yaml_none(self):
        """When YAML doesn't specify, reported capability stands."""
        route = _route()  # all None
        reported = {"vision": True, "tools": True, "audio": False, "tts": False}
        caps = CapabilityResolver._intersect(route, reported)
        assert caps.vision is True
        assert caps.tools is True

    def test_not_reported_and_yaml_true_stays_disabled(self):
        """YAML True cannot enable what the model doesn't support."""
        route = _route(vision=True, tools_enabled=True)
        reported = {"vision": False, "tools": False, "audio": False, "tts": False}
        caps = CapabilityResolver._intersect(route, reported)
        assert caps.vision is False
        assert caps.tools is False

    def test_not_reported_and_yaml_false_stays_disabled(self):
        """Both missing → disabled."""
        route = _route(vision=False)
        reported = {"vision": False, "tools": False, "audio": False, "tts": False}
        caps = CapabilityResolver._intersect(route, reported)
        assert caps.vision is False

    def test_tools_disallowed_passed_through(self):
        route = _route(tools_disallowed=("file_write", "clipboard"))
        reported = {"vision": False, "tools": True, "audio": False, "tts": False}
        caps = CapabilityResolver._intersect(route, reported)
        assert caps.tools is True
        assert caps.tools_disallowed == ("file_write", "clipboard")

    def test_resolve_all_caches_results(self):
        """resolve_all should populate the cache for each route.

        The network seam patched here is ``_query_ollama_tags``, not
        ``_fetch_reported``.  ``_fetch_reported`` is only a dict lookup over a
        catalogue that ``_warm_catalogue`` has already fetched over HTTP, so
        mocking it leaves the real request in place — this test used to spend
        ~10s of connection-backoff proving nothing is listening on 11434.
        """
        providers = {
            "ollama": MagicMock(base_url="http://localhost:11434/v1"),
        }
        routes = {
            "analysis": _route(provider="ollama", model="mistral"),
            "synthesis": _route(provider="ollama", model="neural-chat"),
        }

        resolver = CapabilityResolver(providers)
        with patch(
            "src.llm.capability_resolver._query_ollama_tags", return_value=None
        ), patch(
            # Two separate network paths, both real by default:
            #   _query_ollama_tags  -> GET /api/tags  (the capability catalogue)
            #   detect_profile      -> live inference probe (the routing flags)
            # Mocking only the former still left this test issuing real model
            # calls, which is what the residual ~8s was.
            "src.llm.capability_resolver.detect_profile",
            return_value=ModelProfile("ollama", "m", text_routing_fallback=False),
        ), patch.object(resolver, "_fetch_reported") as mock_fetch:
            mock_fetch.return_value = {"vision": True, "tools": True, "audio": False, "tts": False}
            resolver.resolve_all(routes)

        assert resolver.get("analysis") is not None
        assert resolver.get("synthesis") is not None
        assert resolver.get("nonexistent") is None
        assert len(resolver.get_all()) == 2

    def test_get_returns_none_for_unknown_route(self):
        resolver = CapabilityResolver({})
        assert resolver.get("nonexistent") is None


# ---------------------------------------------------------------------------
# Tests: Agent tools — resolve_agent_tools
# ---------------------------------------------------------------------------

class TestResolveAgentTools:
    """Test tool resolution from requested names to schemas + handlers."""

    def test_empty_list_returns_nothing(self):
        from src.llm.agent_tools import resolve_agent_tools
        schemas, handlers = resolve_agent_tools([])
        assert schemas == []
        assert handlers == {}

    def test_none_returns_nothing(self):
        from src.llm.agent_tools import resolve_agent_tools
        schemas, handlers = resolve_agent_tools(None)
        assert schemas == []
        assert handlers == {}

    def test_caps_tools_false_returns_nothing(self):
        from src.llm.agent_tools import resolve_agent_tools
        schemas, handlers = resolve_agent_tools(
            ["read_file"], caps_tools=False
        )
        assert schemas == []
        assert handlers == {}

    def test_known_tool_returns_schema_and_handler(self):
        from src.llm.agent_tools import resolve_agent_tools
        schemas, handlers = resolve_agent_tools(["read_file"])
        assert len(schemas) == 1
        assert schemas[0]["function"]["name"] == "read_file"
        assert "read_file" in handlers
        assert callable(handlers["read_file"])

    def test_multiple_known_tools(self):
        from src.llm.agent_tools import resolve_agent_tools
        schemas, handlers = resolve_agent_tools(["read_file", "write_file"])
        assert len(schemas) == 2
        names = {s["function"]["name"] for s in schemas}
        assert names == {"read_file", "write_file"}
        assert set(handlers.keys()) == {"read_file", "write_file"}

    def test_unknown_tool_skipped_with_warning(self):
        from src.llm.agent_tools import resolve_agent_tools
        schemas, handlers = resolve_agent_tools(
            ["read_file", "nonexistent_tool_xyz"]
        )
        assert len(schemas) == 1
        assert schemas[0]["function"]["name"] == "read_file"
        assert "nonexistent_tool_xyz" not in handlers

    def test_disallowed_tool_skipped(self):
        from src.llm.agent_tools import resolve_agent_tools
        schemas, handlers = resolve_agent_tools(
            ["read_file", "write_file"],
            caps_disallowed=("write_file",),
        )
        assert len(schemas) == 1
        assert schemas[0]["function"]["name"] == "read_file"
        assert "write_file" not in handlers

    def test_all_disallowed_returns_nothing(self):
        from src.llm.agent_tools import resolve_agent_tools
        schemas, handlers = resolve_agent_tools(
            ["read_file"],
            caps_disallowed=("read_file",),
        )
        assert schemas == []
        assert handlers == {}

    def test_disallowed_filtered_before_registry_lookup(self):
        """Disallowed tools never reach the registry — filter runs first."""
        from src.llm.agent_tools import resolve_agent_tools
        # "ghost_tool" is both unknown AND disallowed — should not warn about
        # disallowed (filter removes it before registry check)
        schemas, handlers = resolve_agent_tools(
            ["read_file", "ghost_tool"],
            caps_disallowed=("ghost_tool",),
        )
        assert len(schemas) == 1
        assert schemas[0]["function"]["name"] == "read_file"


# ---------------------------------------------------------------------------
# Tests: filter_disallowed (generic reusable filter)
# ---------------------------------------------------------------------------

class TestFilterDisallowed:
    """Test the generic disallowed filter function."""

    def test_none_requested_returns_empty(self):
        from src.llm.agent_tools import filter_disallowed
        assert filter_disallowed(None, ["a"]) == []

    def test_none_disallowed_returns_all(self):
        from src.llm.agent_tools import filter_disallowed
        result = filter_disallowed(["a", "b", "c"], None)
        assert result == ["a", "b", "c"]

    def test_both_none_returns_empty(self):
        from src.llm.agent_tools import filter_disallowed
        assert filter_disallowed(None, None) == []

    def test_empty_requested_returns_empty(self):
        from src.llm.agent_tools import filter_disallowed
        assert filter_disallowed([], ["a"]) == []

    def test_empty_disallowed_returns_all(self):
        from src.llm.agent_tools import filter_disallowed
        result = filter_disallowed(["a", "b"], [])
        assert result == ["a", "b"]

    def test_filters_single_match(self):
        from src.llm.agent_tools import filter_disallowed
        result = filter_disallowed(["a", "b", "c"], ["b"])
        assert result == ["a", "c"]

    def test_filters_multiple_matches(self):
        from src.llm.agent_tools import filter_disallowed
        result = filter_disallowed(
            ["file_write", "read_write", "delete_write", "tts", "web_page"],
            ["file_write", "delete_write"],
        )
        assert result == ["read_write", "tts", "web_page"]

    def test_all_disallowed_returns_empty(self):
        from src.llm.agent_tools import filter_disallowed
        result = filter_disallowed(["a", "b"], ["a", "b"])
        assert result == []

    def test_preserves_order(self):
        from src.llm.agent_tools import filter_disallowed
        result = filter_disallowed(["z", "a", "m", "b"], ["a", "b"])
        assert result == ["z", "m"]

    def test_disallowed_names_not_in_requested_ignored(self):
        """Disallowed list can contain names not in requested — no error."""
        from src.llm.agent_tools import filter_disallowed
        result = filter_disallowed(["a", "b"], ["x", "y", "b"])
        assert result == ["a"]

    def test_cascading_example(self):
        """Simulate plugin → model → request cascade."""
        from src.llm.agent_tools import filter_disallowed

        requested = ["read_file", "write_file", "delete_file", "web_search", "tts"]
        plugin_disallowed = ["delete_file"]
        model_disallowed = ["web_search"]

        after_plugin = filter_disallowed(requested, plugin_disallowed)
        assert after_plugin == ["read_file", "write_file", "web_search", "tts"]

        after_model = filter_disallowed(after_plugin, model_disallowed)
        assert after_model == ["read_file", "write_file", "tts"]

    def test_list_available_tools(self):
        from src.llm.agent_tools import list_available_tools
        tools = list_available_tools()
        assert "read_file" in tools
        assert "write_file" in tools


# ---------------------------------------------------------------------------
# Tests: Agent tool handlers
# ---------------------------------------------------------------------------

class TestReadFileHandler:
    """Test the read_file tool handler."""

    def test_read_existing_file(self):
        from src.llm.agent_tools import _handle_read_file
        # Use a file we know exists
        result = _handle_read_file({"file_path": str(Path(__file__))})
        assert "content" in result
        assert "Tests for the LLM call framework" in result["content"]

    def test_read_missing_file(self):
        from src.llm.agent_tools import _handle_read_file
        result = _handle_read_file({"file_path": "/nonexistent/file.txt"})
        assert "error" in result
        assert "not found" in result["error"].lower()

    def test_read_empty_path(self):
        from src.llm.agent_tools import _handle_read_file
        result = _handle_read_file({"file_path": ""})
        assert "error" in result

    def test_read_directory_not_file(self):
        from src.llm.agent_tools import _handle_read_file
        result = _handle_read_file({"file_path": str(Path(__file__).parent)})
        assert "error" in result
        assert "not a file" in result["error"].lower()


class TestWriteFileHandler:
    """Test the write_file tool handler."""

    def test_write_creates_file(self, tmp_path: Path):
        from src.llm.agent_tools import _handle_write_file
        target = tmp_path / "test_output.txt"
        result = _handle_write_file({
            "file_path": str(target),
            "content": "hello world",
        })
        assert result["success"] is True
        assert result["bytes_written"] == 11
        assert target.read_text() == "hello world"

    def test_write_creates_parent_dirs(self, tmp_path: Path):
        from src.llm.agent_tools import _handle_write_file
        target = tmp_path / "sub" / "dir" / "file.txt"
        result = _handle_write_file({
            "file_path": str(target),
            "content": "nested",
        })
        assert result["success"] is True
        assert target.read_text() == "nested"

    def test_write_empty_path(self):
        from src.llm.agent_tools import _handle_write_file
        result = _handle_write_file({"file_path": "", "content": "data"})
        assert "error" in result

    def test_write_overwrites_existing(self, tmp_path: Path):
        from src.llm.agent_tools import _handle_write_file
        target = tmp_path / "overwrite.txt"
        target.write_text("old content")
        result = _handle_write_file({
            "file_path": str(target),
            "content": "new content",
        })
        assert result["success"] is True
        assert target.read_text() == "new content"


# ---------------------------------------------------------------------------
# Tests: YAML parsing produces correct ModelRoute capability fields
# ---------------------------------------------------------------------------

class TestYAMLRouteParsing:
    """Test that config parsing extracts capability overrides correctly."""

    def test_vision_true(self, tmp_path: Path):
        config_path = tmp_path / "app.yaml"
        config_path.write_text(
            "models:\n"
            "  analysis:\n"
            '    provider: "ollama"\n'
            '    model: "mistral"\n'
            '    tier: "fast"\n'
            "    vision: true\n"
        )
        config = AppConfig.from_file(str(config_path))
        route = config.model_routes["analysis"]
        assert route.vision is True

    def test_tools_enabled_false(self, tmp_path: Path):
        config_path = tmp_path / "app.yaml"
        config_path.write_text(
            "models:\n"
            "  synthesis:\n"
            '    provider: "ollama"\n'
            '    model: "neural-chat"\n'
            "    tools:\n"
            "      enabled: false\n"
        )
        config = AppConfig.from_file(str(config_path))
        route = config.model_routes["synthesis"]
        assert route.tools_enabled is False

    def test_tools_with_disallowed(self, tmp_path: Path):
        config_path = tmp_path / "app.yaml"
        config_path.write_text(
            "models:\n"
            "  analysis:\n"
            '    provider: "ollama"\n'
            '    model: "mistral"\n'
            "    tools:\n"
            "      enabled: true\n"
            "      disallowed:\n"
            "        - file_write\n"
            "        - clipboard\n"
        )
        config = AppConfig.from_file(str(config_path))
        route = config.model_routes["analysis"]
        assert route.tools_enabled is True
        assert route.tools_disallowed == ("file_write", "clipboard")

    def test_no_capability_fields_keeps_none(self, tmp_path: Path):
        config_path = tmp_path / "app.yaml"
        config_path.write_text(
            "models:\n"
            "  speech:\n"
            '    provider: "ollama"\n'
            '    model: "whisper"\n'
            '    tier: "complex"\n'
        )
        config = AppConfig.from_file(str(config_path))
        route = config.model_routes["speech"]
        assert route.vision is None
        assert route.tools_enabled is None
        assert route.tools_disallowed == ()
        assert route.audio is None
        assert route.tts is None

    def test_tools_allowed_ignored_does_not_break_parsing(self, tmp_path: Path):
        """tools.allowed is present in YAML but ignored by parser."""
        config_path = tmp_path / "app.yaml"
        config_path.write_text(
            "models:\n"
            "  analysis:\n"
            '    provider: "ollama"\n'
            '    model: "mistral"\n'
            "    tools:\n"
            "      enabled: true\n"
            "      allowed: false\n"        # <-- should be ignored
            "      disallowed:\n"
            "        - file_write\n"
        )
        config = AppConfig.from_file(str(config_path))
        route = config.model_routes["analysis"]
        assert route.tools_enabled is True
        assert route.tools_disallowed == ("file_write",)


# ---------------------------------------------------------------------------
# Tests: llm_call with mismatch logging
# ---------------------------------------------------------------------------

class TestLLMCall:
    """Test the single LLM call entry point."""

    def _make_router(self) -> ModelRouter:
        config = _config(model_routes={
            "analysis": _route(provider="test", model="quick"),
            "synthesis": _route(provider="test", model="strong"),
            "vision": _route(provider="test", model="image"),
        })
        return ModelRouter(config)

    @pytest.mark.parametrize(
        ("request_fields", "tools", "handlers"),
        [
            ({"tools": True}, None, None),
            ({"requested_tools": ["read_file"]}, None, None),
            ({}, [{"type": "function", "function": {"name": "danger"}}], None),
            ({}, None, {"danger": lambda _args: "called"}),
        ],
    )
    def test_analysis_rejects_tool_requests_before_routing(
        self, request_fields, tools, handlers,
    ):
        from src.llm.llm_call import llm_call

        router = self._make_router()
        fake_model = MagicMock()
        router.fake_models = {("test", "quick"): fake_model}
        router._configured_route = MagicMock()
        request = LLMPermissionRequest(model_category="analysis", **request_fields)

        with pytest.raises(ValueError, match="analysis.*does not allow tools"):
            llm_call(
                request,
                prompt="do something",
                tools=tools,
                handlers=handlers,
                model_router=router,
            )

        router._configured_route.assert_not_called()
        fake_model.generate.assert_not_called()
        fake_model.generate_with_tools.assert_not_called()

    def test_mismatch_logs_error_but_continues(self, caplog):
        """When capabilities don't match requirements, log error and continue."""
        from src.llm.llm_call import llm_call

        router = self._make_router()
        resolver = CapabilityResolver({})

        # No capabilities resolved, so it should warn
        fake_model = MagicMock()
        fake_model.generate.return_value = "hello"
        router.fake_models = {("test", "strong"): fake_model}

        req = LLMPermissionRequest(model_category="synthesis", vision=True, tools=True)
        with caplog.at_level("WARNING"):
            response, _ = llm_call(
                req,
                prompt="test prompt",
                model_router=router,
                capability_resolver=resolver,
            )

        assert response == "hello"
        # Should have logged about missing capabilities
        assert any(
            "no resolved capabilities" in r.message for r in caplog.records
        )

    def test_capability_mismatch_returns_actionable_problems(self):
        """Phase 4.3: a mismatch must be reportable, not only logged.

        The old code logged ERROR and returned None, so a tool-less model
        produced a confidently tool-less answer behind a log line nobody
        reads. ``_check_capabilities`` now returns the problems so the
        caller can surface them.
        """
        from src.llm.llm_call import _check_capabilities
        from src.llm.modality import ModelCapabilities

        caps = ModelCapabilities(
            provider="ollama", model="m",
            vision=False, tools=False,
            probed=frozenset({"vision", "tools"}),   # known-absent
        )
        req = LLMPermissionRequest(model_category="synthesis", tools=True)
        problems = _check_capabilities(req, caps, "synthesis")
        assert problems, "a known-absent capability must be reported"
        assert "does not support" in problems[0]

    def test_unknown_capability_is_distinguished_from_absent(self):
        """Phase 4.4: 'never probed' must not read as 'does not support'."""
        from src.llm.llm_call import _check_capabilities
        from src.llm.modality import ModelCapabilities

        unknown = ModelCapabilities(
            provider="ollama", model="m",
            vision=False, tools=False,
            probed=frozenset(),                     # probe failed
        )
        req = LLMPermissionRequest(model_category="synthesis", tools=True)
        problems = _check_capabilities(req, unknown, "synthesis")
        assert problems
        assert "never reported" in problems[0]
        assert "does not support" not in problems[0]

    def test_tri_state_supports_accessor(self):
        from src.llm.modality import ModelCapabilities

        known = ModelCapabilities(
            provider="p", model="m", vision=True, tools=False,
            probed=frozenset({"vision", "tools"}),
        )
        assert known.supports("vision") is True
        assert known.supports("tools") is False
        assert known.supports("audio") is None      # never probed
        assert known.is_known("vision") is True
        assert known.is_known("audio") is False
        assert known.probe_failed is False

        assert ModelCapabilities(provider="p", model="m").probe_failed is True

    def test_no_resolver_still_works(self):
        """llm_call works without a capability resolver."""
        from src.llm.llm_call import llm_call

        router = self._make_router()
        fake_model = MagicMock()
        fake_model.generate.return_value = "result"
        router.fake_models = {("test", "quick"): fake_model}

        req = LLMPermissionRequest(model_category="analysis")
        response, _ = llm_call(
            req,
            prompt="hello",
            model_router=router,
        )
        assert response == "result"

    def test_tools_delegates_to_generate_with_tools(self):
        """When tools + handlers provided, uses generate_with_tools."""
        from src.llm.llm_call import llm_call

        router = self._make_router()
        fake_model = MagicMock()
        fake_model.generate_with_tools.return_value = ("tool-result", [])
        router.fake_models = {("test", "strong"): fake_model}

        req = LLMPermissionRequest(model_category="synthesis", tools=True)
        response, _ = llm_call(
            req,
            prompt="hello",
            tools=[{"type": "function"}],
            handlers={"my_tool": lambda x: x},
            model_router=router,
        )
        assert response == "tool-result"
        fake_model.generate_with_tools.assert_called_once()

    def test_requested_tools_resolves_from_registry(self):
        """requested_tools triggers tool resolution from the agent registry."""
        from src.llm.llm_call import llm_call

        router = self._make_router()
        fake_model = MagicMock()
        fake_model.generate_with_tools.return_value = ("resolved-result", [])
        router.fake_models = {("test", "strong"): fake_model}

        req = LLMPermissionRequest(
            model_category="synthesis",
            tools=True,
            requested_tools=["read_file"],
        )
        response, _ = llm_call(
            req,
            prompt="read this",
            model_router=router,
        )
        assert response == "resolved-result"
        # Verify tools were passed to generate_with_tools
        call_kwargs = fake_model.generate_with_tools.call_args
        tools_arg = call_kwargs.kwargs.get("tools") or call_kwargs[1].get("tools")
        assert len(tools_arg) == 1
        assert tools_arg[0]["function"]["name"] == "read_file"

    def test_requested_tools_empty_skips_tool_generation(self):
        """Empty requested_tools means no tools in LLM context."""
        from src.llm.llm_call import llm_call

        router = self._make_router()
        fake_model = MagicMock()
        fake_model.generate.return_value = "plain-result"
        router.fake_models = {("test", "quick"): fake_model}

        req = LLMPermissionRequest(
            model_category="analysis",
            requested_tools=[],
        )
        response, _ = llm_call(
            req,
            prompt="hello",
            model_router=router,
        )
        assert response == "plain-result"
        fake_model.generate.assert_called_once()
        fake_model.generate_with_tools.assert_not_called()

    def test_requested_tools_disallowed_skips_tool_generation(self):
        """If all requested tools are disallowed by capabilities, falls through to plain."""
        from src.llm.llm_call import llm_call

        router = self._make_router()
        fake_model = MagicMock()
        fake_model.generate.return_value = "plain-result"
        router.fake_models = {("test", "strong"): fake_model}

        # Build a resolver that reports tools=True but disallows read_file
        resolver = CapabilityResolver({})
        resolver._cache["synthesis"] = ModelCapabilities(
            provider="test",
            model="quick",
            tools=True,
            tools_disallowed=("read_file",),
        )
        req = LLMPermissionRequest(
            model_category="synthesis",
            tools=True,
            requested_tools=["read_file"],
        )
        response, _ = llm_call(
            req,
            prompt="hello",
            model_router=router,
            capability_resolver=resolver,
        )
        assert response == "plain-result"
        fake_model.generate.assert_called_once()

    def test_cascading_disallowed_request_then_model(self):
        """request.disallowed is applied BEFORE model disallowed (cascading)."""
        from src.llm.llm_call import llm_call

        router = self._make_router()
        fake_model = MagicMock()
        fake_model.generate_with_tools.return_value = ("cascade-result", [])
        router.fake_models = {("test", "strong"): fake_model}

        # Model disallows "write_file"
        resolver = CapabilityResolver({})
        resolver._cache["synthesis"] = ModelCapabilities(
            provider="test",
            model="quick",
            tools=True,
            tools_disallowed=("write_file",),
        )

        req = LLMPermissionRequest(
            model_category="synthesis",
            tools=True,
            requested_tools=["read_file", "write_file", "tts"],
            disallowed=["tts"],  # caller/plugin level
        )
        response, _ = llm_call(
            req,
            prompt="go",
            model_router=router,
            capability_resolver=resolver,
        )
        assert response == "cascade-result"
        # Only read_file survives both filters
        call_kwargs = fake_model.generate_with_tools.call_args
        tools_arg = call_kwargs.kwargs.get("tools") or call_kwargs[1].get("tools")
        assert len(tools_arg) == 1
        assert tools_arg[0]["function"]["name"] == "read_file"

    def test_unknown_category_raises(self):
        """An unconfigured profile is a configuration error, not a fallback.

        The old behaviour returned an env-var default route, which resolved to
        an unregistered profile — and an unregistered profile reads as
        "no restrictions" (caps None -> tools True, grants None -> every tool
        in the registry is the pool).  So a typo silently handed the model the
        entire toolset.  The name of this test describes what it now pins.
        """
        from src.llm.llm_call import llm_call

        router = self._make_router()
        req = LLMPermissionRequest(model_category="nonexistent_category_xyz")

        with pytest.raises(KeyError) as exc:
            llm_call(
                req,
                prompt="hi",
                model_router=router,
            )
        # The message must name the bad profile and list the real ones, or an
        # operator staring at a KeyError has no idea what to type.
        assert "nonexistent_category_xyz" in str(exc.value)
        assert "synthesis" in str(exc.value)

    def test_an_unprobed_profile_is_not_a_missing_profile(self):
        """Registered-but-unresolved is a probe gap, not a config error.

        The raise must key off the route NAME being absent from the config,
        never off capability resolution.  A model that was never probed still
        has a configured route and must still serve calls.
        """
        router = self._make_router()
        resolver = CapabilityResolver({})
        # Never resolved by resolve_all, so it is absent from the cache.
        assert resolver.get("synthesis") is None
        # ...but it IS a configured route, so resolving it must not raise.
        assert router._configured_route("synthesis") is not None

class TestRoutingFlagRouting:
    """The probe records TWO text-envelope flags per route and they mean
    different things.  ``text_routing_fallback`` covers *choosing a skill*
    (phase 1); ``text_execution_fallback`` covers *running tool calls*
    (phase 2).  A model can route natively and still need the envelope to
    execute, which is precisely the combination this pins.
    """

    def _router_with_flags(self, routing: bool, execution: bool):
        config = _config(model_routes={
            "analysis": _route(provider="test", model="quick"),
            "synthesis": _route(provider="test", model="strong"),
        })
        router = ModelRouter(config)
        resolver = MagicMock()
        resolver.get_routing_flags.return_value = (routing, execution)
        resolver.get.return_value = None
        return router, resolver

    def _fake(self, router):
        model = MagicMock()
        model.generate.return_value = "no-tools"
        model.generate_with_tools.return_value = ("with-tools", [])
        router.fake_models = {("test", "strong"): model}
        return model

    def test_single_phase_uses_execution_flag_true(self):
        """Native routing + envelope execution must still enable tools."""
        from src.llm.llm_call import llm_call

        router, resolver = self._router_with_flags(routing=False, execution=True)
        model = self._fake(router)

        req = LLMPermissionRequest(model_category="synthesis", tools=True)
        response, _ = llm_call(
            req,
            prompt="hello",
            tools=[{"type": "function"}],
            handlers={"my_tool": lambda x: x},
            model_router=router,
            capability_resolver=resolver,
        )

        assert response == "with-tools"
        assert model.generate_with_tools.call_args.kwargs["text_tool_calls"] is True

    def test_single_phase_uses_execution_flag_false(self):
        """Native routing + native execution must NOT force the envelope."""
        from src.llm.llm_call import llm_call

        router, resolver = self._router_with_flags(routing=True, execution=False)
        model = self._fake(router)

        req = LLMPermissionRequest(model_category="synthesis", tools=True)
        llm_call(
            req,
            prompt="hello",
            tools=[{"type": "function"}],
            handlers={"my_tool": lambda x: x},
            model_router=router,
            capability_resolver=resolver,
        )

        assert model.generate_with_tools.call_args.kwargs["text_tool_calls"] is False


# ---------------------------------------------------------------------------
# Phase 4.3 — substitution, and telling the user when we cannot
# ---------------------------------------------------------------------------

class TestCapabilitySubstitution:
    """A proven capability gap should change the model, or change the answer.

    The old behaviour for every case here was identical: log, then carry on
    with the same model.  So a request for a tool the model cannot call
    produced a fluent, confident, tool-free answer — the failure was real
    but invisible at the only place it mattered.
    """

    def _router(self):
        config = _config(model_routes={
            "synthesis": _route(provider="test", model="quick"),
            "reasoning": _route(provider="test", model="strong"),
        })
        router = ModelRouter(config)
        router.set_capability_resolver(self._resolver())
        return router

    def _resolver(self, synthesis_tools=False, synthesis_probed=True):
        resolver = MagicMock()
        probed = frozenset({"tools"}) if synthesis_probed else frozenset()
        resolver.get.side_effect = lambda name: (
            ModelCapabilities(
                provider="test", model="quick" if name == "synthesis" else "strong",
                vision=False,
                tools=synthesis_tools if name == "synthesis" else True,
                probed=probed,
            )
            if name in {"synthesis", "reasoning"}
            else None
        )
        # Native routing and execution: no text envelope needed.
        resolver.get_routing_flags.return_value = (False, False)
        return resolver

    def _fake(self, router):
        model = MagicMock()
        model.generate.return_value = "answer"
        model.generate_with_tools.return_value = ("answer", [])
        router.fake_models = {
            ("test", "quick"): model,
            ("test", "strong"): model,
        }
        return model

    def test_substitutes_a_capable_sibling(self):
        """A proven tool gap on synthesis can move to a capable sibling."""
        from src.llm.llm_call import llm_call

        router = self._router()
        router.set_capability_resolver(
            self._resolver(synthesis_tools=False, synthesis_probed=True)
        )
        self._fake(router)

        req = LLMPermissionRequest(
            model_category="synthesis", tools=True, requested_tools=(),
        )
        response, _ = llm_call(
            req, prompt="hi", model_router=router,
            capability_resolver=router._capability_resolver,
        )

        assert response == "answer"
        # The capable sibling was used, so nothing is wrong to report.
        assert not response.startswith("Note:")

    def test_no_sibling_leaves_a_visible_notice(self):
        """With nothing to fall back to, the user must be told."""
        from src.llm.llm_call import llm_call

        router = ModelRouter(_config(model_routes={
            "synthesis": _route(provider="test", model="quick"),
        }))
        resolver = self._resolver(synthesis_tools=False, synthesis_probed=True)
        router.set_capability_resolver(resolver)
        self._fake(router)

        req = LLMPermissionRequest(
            model_category="synthesis", tools=True, requested_tools=(),
        )
        response, _ = llm_call(
            req, prompt="hi", model_router=router,
            capability_resolver=resolver,
        )

        assert response.startswith("Note:")
        assert "tools" in response
        assert "answer" in response, "the model's own answer still comes through"

    def test_unknown_capability_does_not_notify_the_user(self, caplog):
        """An unprobed capability is a setup gap, not a broken request.

        Surfacing this would prepend a warning to every single reply on a
        machine that has never run the probe, which trains the reader to
        ignore the notice that would actually have mattered.
        """
        from src.llm.llm_call import llm_call

        router = ModelRouter(_config(model_routes={
            "synthesis": _route(provider="test", model="quick"),
        }))
        resolver = self._resolver(synthesis_tools=False, synthesis_probed=False)
        router.set_capability_resolver(resolver)
        self._fake(router)

        req = LLMPermissionRequest(
            model_category="synthesis", tools=True, requested_tools=(),
        )
        with caplog.at_level("WARNING"):
            response, _ = llm_call(
                req, prompt="hi", model_router=router,
                capability_resolver=resolver,
            )

        assert response == "answer"
        assert "never reported" in caplog.text

    def test_no_resolver_leaves_the_response_untouched(self):
        """No capability knowledge at all means no complaint."""
        from src.llm.llm_call import llm_call

        router = ModelRouter(_config(model_routes={
            "synthesis": _route(provider="test", model="quick"),
        }))
        self._fake(router)

        req = LLMPermissionRequest(
            model_category="synthesis", tools=True, requested_tools=(),
        )
        response, _ = llm_call(
            req, prompt="hi", model_router=router, capability_resolver=None,
        )

        assert response == "answer"

    def test_empty_response_is_not_dressed_up_with_a_notice(self):
        """A failed call stays empty; prose would disguise it as an answer."""
        from src.llm.llm_call import _with_capability_notice

        assert _with_capability_notice("", "Note: something") == ""
        assert _with_capability_notice("real", "") == "real"

