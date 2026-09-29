"""Offline tests for model routing profiles (native vs. text-envelope tools).

The inference probe is always mocked — these tests never touch a provider.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.llm.capability_resolver import CapabilityResolver
from src.llm.modality import ModelRoute
from src.llm.model_profiles import (
    ModelProfile,
    ModelProfileStore,
    _parse_text_tool_call,
    detect_profile,
)

ALL_FALSE = {"vision": False, "tools": False, "audio": False, "tts": False}


def _route(model: str = "mistral", provider: str = "ollama") -> ModelRoute:
    return ModelRoute(provider=provider, model=model)


# ---------------------------------------------------------------------------
# Envelope parsing
# ---------------------------------------------------------------------------

class TestEnvelopeParser:
    def test_accepts_complete_envelope(self):
        assert _parse_text_tool_call(
            '{"tool_name":"load_skill","arguments":{"name":"calculator"}}'
        ) == ("load_skill", {"name": "calculator"})

    @pytest.mark.parametrize(
        "content",
        [
            None,
            "",
            "Call load_skill now",
            '{"tool_name":"load_skill"}',              # missing arguments
            '{"arguments":{}}',                        # missing tool_name
            '{"tool_name":"x","arguments":{},"z":1}',  # extra key
            '{"tool_name":1,"arguments":{}}',          # non-str name
            '{"tool_name":"x","arguments":"nope"}',     # non-dict args
            '{"tool_name":"x","arguments":[]} ',       # list args
            '{"tool_name":"x",',                       # truncated JSON
            "ACKNOWLEDGED: schedule updated",          # the format-response contract
        ],
    )
    def test_rejects_anything_else(self, content):
        assert _parse_text_tool_call(content) is None


# ---------------------------------------------------------------------------
# Store persistence
# ---------------------------------------------------------------------------

class TestStore:
    def test_round_trip(self, tmp_path):
        path = tmp_path / "model_profiles.json"
        store = ModelProfileStore(path)
        store.set(ModelProfile("ollama", "llama3.1:8b", text_routing_fallback=True))
        store.save()

        reloaded = ModelProfileStore(path)
        reloaded.load()
        got = reloaded.get("ollama/llama3.1:8b")
        assert got is not None
        assert got.text_routing_fallback is True
        assert got.text_execution_fallback is False

    def test_missing_file_is_not_an_error(self, tmp_path):
        store = ModelProfileStore(tmp_path / "nope.json")
        store.load()
        assert store.get("ollama/x") is None

    def test_corrupt_file_is_not_fatal(self, tmp_path):
        path = tmp_path / "model_profiles.json"
        path.write_text("{not json", encoding="utf-8")
        store = ModelProfileStore(path)
        store.load()
        assert store.get("ollama/x") is None

    def test_key_includes_provider(self):
        """Same model name on two providers must not collide."""
        a = ModelProfile("ollama", "llama3.1")
        b = ModelProfile("openai", "llama3.1")
        assert a.key != b.key
        assert a.key == "ollama/llama3.1"

    def test_lookup_by_bare_model_name(self, tmp_path):
        store = ModelProfileStore(tmp_path / "p.json")
        store.set(ModelProfile("ollama", "mistral", text_routing_fallback=True))
        assert store.get("mistral").text_routing_fallback is True

    def test_save_is_atomic_and_writes_expected_shape(self, tmp_path):
        path = tmp_path / "model_profiles.json"
        store = ModelProfileStore(path)
        store.set(ModelProfile("ollama", "m", text_routing_fallback=False,
                               reported_capabilities=ALL_FALSE,
                               probed_at="2026-09-28T00:00:00+00:00"))
        store.save()

        data = json.loads(path.read_text(encoding="utf-8"))
        assert "models" in data
        assert "ollama/m" in data["models"]
        entry = data["models"]["ollama/m"]
        assert entry["text_routing_fallback"] is False
        assert entry["probed_at"] == "2026-09-28T00:00:00+00:00"
        # No temp files left behind.
        assert list(tmp_path.glob(".model_profiles-*")) == []

    def test_non_persistent_store_never_writes(self, tmp_path):
        path = tmp_path / "model_profiles.json"
        store = ModelProfileStore(path, persistent=False)
        store.set(ModelProfile("ollama", "m"))
        store.save()
        assert not path.exists()

    def test_save_skips_when_not_dirty(self, tmp_path):
        path = tmp_path / "model_profiles.json"
        ModelProfileStore(path).save()
        assert not path.exists()


# ---------------------------------------------------------------------------
# detect_profile — probe short-circuiting
# ---------------------------------------------------------------------------

class TestDetectProfile:
    def test_native_routing_skips_execution_probe(self):
        """One probe suffices when the model is natively native."""
        with patch("src.llm.model_profiles._probe_phase", return_value=True) as probe:
            profile = detect_profile("ollama", "m", "http://x/v1")
        assert profile.text_routing_fallback is False
        assert profile.text_execution_fallback is False
        assert probe.call_count == 1

    def test_routing_fallback_probes_execution_independently(self):
        """Fallback routing → a second probe with the execution prompt."""
        # native routing? no. envelope routing? yes. native execution? yes.
        with patch(
            "src.llm.model_profiles._probe_phase",
            side_effect=[False, True, True],
        ) as probe:
            profile = detect_profile("ollama", "m", "http://x/v1")
        assert profile.text_routing_fallback is True
        assert profile.text_execution_fallback is False
        assert probe.call_count == 3

    def test_routing_and_execution_can_differ(self):
        """The reference never tested this combination."""
        with patch(
            "src.llm.model_profiles._probe_phase",
            side_effect=[False, True, False],  # execution also falls back
        ):
            profile = detect_profile("ollama", "m", "http://x/v1")
        assert profile.text_routing_fallback is True
        assert profile.text_execution_fallback is True

    def test_no_tool_call_in_either_form_returns_none(self):
        """A failed probe must never persist a profile."""
        with patch("src.llm.model_profiles._probe_phase", return_value=False):
            assert detect_profile("ollama", "m", "http://x/v1") is None

    def test_exception_returns_none(self):
        with patch(
            "src.llm.model_profiles._probe_phase", side_effect=RuntimeError("boom")
        ):
            assert detect_profile("ollama", "m", "http://x/v1") is None

    def test_skip_env_returns_native_profile(self, monkeypatch):
        monkeypatch.setenv("CORA_SKIP_ROUTING_PROBE", "1")
        with patch("src.llm.model_profiles._probe_phase") as probe:
            profile = detect_profile("ollama", "m", "http://x/v1")
        probe.assert_not_called()
        assert profile.text_routing_fallback is False

    def test_profile_is_stamped(self):
        with patch("src.llm.model_profiles._probe_phase", return_value=True):
            profile = detect_profile("ollama", "m", "http://x/v1")
        assert profile.probed_at is not None


# ---------------------------------------------------------------------------
# CapabilityResolver integration
# ---------------------------------------------------------------------------

class TestResolverIntegration:
    def _resolver(self, tmp_path=None, persistent=True):
        providers = {"ollama": MagicMock(base_url="http://localhost:11434/v1")}
        providers["ollama"].resolve_api_key.return_value = ""
        store = (
            ModelProfileStore(tmp_path / "model_profiles.json", persistent=persistent)
            if tmp_path
            else ModelProfileStore(persistent=False)
        )
        return CapabilityResolver(providers, profile_store=store)

    def test_unknown_model_is_probed_then_persisted(self, tmp_path):
        """The gap the reference testbed left open."""
        resolver = self._resolver(tmp_path)
        with patch.object(resolver, "_fetch_reported", return_value=ALL_FALSE), \
             patch("src.llm.capability_resolver.detect_profile") as detect:
            detect.return_value = ModelProfile(
                "ollama", "brand-new", text_routing_fallback=False
            )
            resolver.resolve_all({"analysis": _route("brand-new")})

        assert (tmp_path / "model_profiles.json").exists()
        assert resolver.get_routing_flags("analysis") == (False, False)

        # Second resolve on a fresh resolver must NOT probe again.
        resolver2 = self._resolver(tmp_path)
        with patch.object(resolver2, "_fetch_reported", return_value=ALL_FALSE), \
             patch("src.llm.capability_resolver.detect_profile") as detect2:
            detect2.return_value = ModelProfile("ollama", "brand-new")
            resolver2.resolve_all({"analysis": _route("brand-new")})
        detect2.assert_not_called()

    def test_failed_probe_writes_nothing(self, tmp_path):
        resolver = self._resolver(tmp_path)
        with patch.object(resolver, "_fetch_reported", return_value=ALL_FALSE), \
             patch(
                 "src.llm.capability_resolver.detect_profile", return_value=None
             ):
            resolver.resolve_all({"analysis": _route("unknown-model")})
        assert not (tmp_path / "model_profiles.json").exists()
        # Falls back to native so the app still starts.
        assert resolver.get_routing_flags("analysis") == (False, False)

    def test_fallback_flags_surface_per_route(self, tmp_path):
        resolver = self._resolver(tmp_path)
        with patch.object(resolver, "_fetch_reported", return_value=ALL_FALSE), \
             patch(
                 "src.llm.capability_resolver.detect_profile",
                 return_value=ModelProfile(
                     "ollama", "m", text_routing_fallback=True,
                     text_execution_fallback=True,
                 ),
             ):
            resolver.resolve_all({"analysis": _route("m")})
        assert resolver.get_routing_flags("analysis") == (True, True)

    def test_unknown_route_defaults_to_native(self, tmp_path):
        resolver = self._resolver(tmp_path)
        assert resolver.get_routing_flags("nope") == (False, False)

    def test_cached_profile_keeps_flags_and_refreshes_reported(self, tmp_path):
        """Decision 5: /api/show always refreshes; flags are not re-probed."""
        path = tmp_path / "model_profiles.json"
        store = ModelProfileStore(path)
        store.set(ModelProfile(
            "ollama", "m",
            text_routing_fallback=True,
            reported_capabilities=ALL_FALSE,
        ))
        store.save()

        resolver = self._resolver(tmp_path)
        drifted = {"vision": True, "tools": True, "audio": False, "tts": False}
        with patch.object(resolver, "_fetch_reported", return_value=drifted), \
             patch("src.llm.capability_resolver.detect_profile") as detect:
            resolver.resolve_all({"analysis": _route("m")})

        detect.assert_not_called()
        # Routing flag preserved from the cache...
        assert resolver.get_routing_flags("analysis")[0] is True
        # ...and the drifted /api/show data written back.
        stored = json.loads(path.read_text(encoding="utf-8"))
        assert stored["models"]["ollama/m"]["reported_capabilities"] == drifted

    def test_matching_reported_data_does_not_rewrite(self, tmp_path):
        path = tmp_path / "model_profiles.json"
        store = ModelProfileStore(path)
        store.set(ModelProfile(
            "ollama", "m", reported_capabilities=dict(ALL_FALSE)
        ))
        store.save()
        before = path.read_text(encoding="utf-8")

        resolver = self._resolver(tmp_path)
        with patch.object(resolver, "_fetch_reported", return_value=ALL_FALSE), \
             patch("src.llm.capability_resolver.detect_profile"):
            resolver.resolve_all({"analysis": _route("m")})
        assert path.read_text(encoding="utf-8") == before

    def test_default_resolver_is_non_persistent(self):
        """Existing callers/tests keep working without touching disk."""
        resolver = CapabilityResolver({})
        with patch.object(resolver, "_fetch_reported", return_value=ALL_FALSE):
            resolver.resolve_all({"analysis": _route("m")})
