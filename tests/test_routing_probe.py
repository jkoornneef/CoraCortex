"""Tests for the consolidated probe module (plan Phase 2, TASK-011..014).

What this file pins beyond the moved behaviour (which stays in
``test_model_profiles.py``):

1. **The additive schema.**  ``facts`` and ``reported_capabilities.thinking``
   round-trip through the store, and an OLD file without them still loads.
   Backward compatible in both directions is what REQ-006 demands.
2. **The enrichment is best-effort.**  A failing facts read or a rejected
   think probe degrades those fields, never the routing profile itself.
3. **The age bound is env-driven at call time** (``CORA_PROFILE_MAX_AGE_DAYS``)
   — an import-time constant would make a runtime override silently do
   nothing (a bug already paid for once in llmrequest).
4. **No duplicate probing path.**  ``src.llm.model_profiles`` is gone;
   nothing in ``src/`` may import it back.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.llm.model_routing.profiler import probe
from src.llm.model_routing.profiler.probe import (
    ModelProfile,
    ModelProfileStore,
    _facts_from_show,
    fetch_show_facts,
    max_age_days,
    probe_is_stale,
)


# ---------------------------------------------------------------------------
# Additive schema: facts + thinking
# ---------------------------------------------------------------------------

class TestAdditiveSchema:
    def test_facts_round_trip_through_store(self, tmp_path):
        path = tmp_path / "model_profiles.json"
        store = ModelProfileStore(path)
        store.set(ModelProfile(
            provider="ollama", model="mistral",
            facts={"family": "llama", "param_size": "7.2B", "quant": "Q4_K_M",
                   "native_ctx": 32768, "embedding": False},
        ))
        store.save()

        reloaded = ModelProfileStore(path)
        reloaded.load()
        profile = reloaded.get("ollama/mistral")
        assert profile.facts["family"] == "llama"
        assert profile.facts["native_ctx"] == 32768
        assert profile.facts["embedding"] is False

    def test_thinking_lives_in_reported_capabilities_and_round_trips(self, tmp_path):
        path = tmp_path / "model_profiles.json"
        store = ModelProfileStore(path)
        store.set(ModelProfile(
            provider="ollama", model="qwen3.5",
            reported_capabilities={"tools": True, "thinking": True},
        ))
        store.save()

        reloaded = ModelProfileStore(path)
        reloaded.load()
        caps = reloaded.get("ollama/qwen3.5").reported_capabilities
        assert caps["thinking"] is True
        assert caps["tools"] is True

    def test_old_file_without_new_fields_still_loads(self, tmp_path):
        """A profiles file written before Phase 2 must load unchanged."""
        path = tmp_path / "model_profiles.json"
        path.write_text(json.dumps({
            "models": {
                "ollama/mistral": {
                    "text_routing_fallback": False,
                    "text_execution_fallback": False,
                    "reported_capabilities": {"vision": False, "tools": False},
                    "probed_at": "2026-09-01T00:00:00+00:00",
                    "digest": "abc",
                    "probe_failed": False,
                    # no "facts", no "thinking" — the old shape
                }
            }
        }), encoding="utf-8")

        store = ModelProfileStore(path)
        store.load()
        profile = store.get("ollama/mistral")
        assert profile is not None
        assert profile.facts == {}
        assert "thinking" not in profile.reported_capabilities

    def test_new_file_keeps_fields_readable_by_old_shape_keys(self, tmp_path):
        """Additive means old keys keep their exact names and semantics."""
        path = tmp_path / "model_profiles.json"
        store = ModelProfileStore(path)
        store.set(ModelProfile(
            provider="ollama", model="m",
            text_routing_fallback=True, text_execution_fallback=True,
            digest="d1", probe_failed=False,
            reported_capabilities={"thinking": True},
            facts={"family": "qwen3"},
        ))
        store.save()
        raw = json.loads(path.read_text(encoding="utf-8"))
        entry = raw["models"]["ollama/m"]
        assert entry["text_routing_fallback"] is True
        assert entry["digest"] == "d1"
        assert entry["probe_failed"] is False
        assert entry["facts"] == {"family": "qwen3"}


# ---------------------------------------------------------------------------
# Facts extraction
# ---------------------------------------------------------------------------

class TestFactsExtraction:
    def test_extracts_all_known_fields(self):
        payload = {
            "modelinfo": {
                "general.family": "qwen3",
                "general.parameter_size": "7.6B",
                "general.quantization_level": "Q4_K_M",
            },
            "model_info": {"general.context_length": 131072},
            "capabilities": ["completion", "tools", "vision"],
        }
        facts = _facts_from_show(payload)
        assert facts == {
            "family": "qwen3",
            "param_size": "7.6B",
            "quant": "Q4_K_M",
            "native_ctx": 131072,
            "embedding": False,
            "capabilities": ["completion", "tools", "vision"],
        }

    def test_embedding_flag_true(self):
        facts = _facts_from_show({"capabilities": ["embedding"]})
        assert facts["embedding"] is True

    def test_reads_newer_details_shape(self):
        """Ollama >= 0.40 moved metadata to `details` and scopes ctx by family."""
        payload = {
            "details": {
                "family": "llama", "parameter_size": "8.0B",
                "quantization_level": "Q4_K_M",
            },
            "model_info": {"llama.context_length": 131072},
            "capabilities": ["completion", "tools"],
        }
        facts = _facts_from_show(payload)
        assert facts["param_size"] == "8.0B"
        assert facts["family"] == "llama"
        assert facts["quant"] == "Q4_K_M"
        assert facts["native_ctx"] == 131072
        assert facts["capabilities"] == ["completion", "tools"]

    def test_sparse_payload_yields_partial_facts(self):
        assert _facts_from_show({}) == {"embedding": False, "capabilities": []}

    def test_fetch_returns_empty_without_base_url(self):
        """Cloud providers have no /api/show; that is not an error."""
        assert fetch_show_facts("", "gpt-4o") == {}

    def test_fetch_swallows_transport_errors(self, monkeypatch):
        class _Boom:
            def __init__(self, *a, **k):
                raise RuntimeError("no server")

        monkeypatch.setattr(probe.httpx, "Client", _Boom)
        assert fetch_show_facts("http://localhost:1/v1", "mistral") == {}


# ---------------------------------------------------------------------------
# Thinking probe
# ---------------------------------------------------------------------------

class TestThinkingProbe:
    def _client_succeeding(self):
        client = MagicMock()
        client.chat.completions.create.return_value = MagicMock()
        return client

    def test_accepts_think_false(self):
        assert probe._probe_thinking(self._client_succeeding(), "m") is True

    def test_rejection_is_false(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = RuntimeError(
            "does not support thinking"
        )
        assert probe._probe_thinking(client, "m") is False

    def test_sends_think_false_in_extra_body(self):
        client = self._client_succeeding()
        probe._probe_thinking(client, "m")
        kwargs = client.chat.completions.create.call_args.kwargs
        assert kwargs["extra_body"] == {"think": False}


# ---------------------------------------------------------------------------
# Enrichment is best-effort
# ---------------------------------------------------------------------------

class TestEnrichment:
    def test_enrich_sets_thinking_and_facts(self, monkeypatch):
        monkeypatch.setattr(
            probe, "_probe_thinking",
            lambda client, model: pytest.fail("Ollama thinking must use show metadata"),
        )
        monkeypatch.setattr(probe, "fetch_show_facts", lambda base, model: {
            "family": "qwen3", "capabilities": ["completion", "thinking"],
        })
        client = MagicMock()
        profile = probe._enrich(
            ModelProfile(provider="ollama", model="m"),
            client=client, base_url="http://localhost:11434/v1",
        )
        assert profile.reported_capabilities["thinking"] is True
        assert profile.facts == {
            "family": "qwen3", "capabilities": ["completion", "thinking"],
        }

    def test_enrich_marks_ollama_without_thinking_capability_false(self, monkeypatch):
        monkeypatch.setattr(probe, "_probe_thinking", lambda client, model: True)
        monkeypatch.setattr(probe, "fetch_show_facts", lambda base, model: {
            "capabilities": ["completion"],
        })
        profile = probe._enrich(
            ModelProfile(provider="ollama", model="neural-chat:latest"),
            client=MagicMock(), base_url="http://localhost:11434/v1",
        )
        assert profile.reported_capabilities["thinking"] is False

    def test_probe_helpers_never_raise(self):
        """The guarded layer is the helpers themselves: any exception is
        absorbed and answered with the safe value."""
        exploding = MagicMock()
        exploding.chat.completions.create.side_effect = RuntimeError("boom")
        assert probe._probe_thinking(exploding, "m") is False


# ---------------------------------------------------------------------------
# Env-driven age bound
# ---------------------------------------------------------------------------

class TestMaxAgeEnv:
    def test_default_is_30(self, monkeypatch):
        monkeypatch.delenv("CORA_PROFILE_MAX_AGE_DAYS", raising=False)
        assert max_age_days() == 30

    def test_env_overrides_at_call_time(self, monkeypatch):
        now = datetime.now(timezone.utc)
        monkeypatch.setenv("CORA_PROFILE_MAX_AGE_DAYS", "7")
        assert max_age_days() == 7
        # …and the staleness rule reads it the same way.
        old = ModelProfile(
            provider="ollama", model="m",
            probed_at=(now - timedelta(days=19)).isoformat(timespec="seconds"),
        )
        assert probe_is_stale(old, "") is True
        monkeypatch.setenv("CORA_PROFILE_MAX_AGE_DAYS", "60")
        assert probe_is_stale(old, "") is False

    def test_garbage_falls_back(self, monkeypatch):
        monkeypatch.setenv("CORA_PROFILE_MAX_AGE_DAYS", "soon")
        assert max_age_days() == 30
        monkeypatch.setenv("CORA_PROFILE_MAX_AGE_DAYS", "-3")
        assert max_age_days() == 30


# ---------------------------------------------------------------------------
# No duplicate probing path
# ---------------------------------------------------------------------------

class TestOldModuleIsGone:
    def test_model_profiles_module_is_gone(self):
        """TASK-014: the old profiler module was deleted, not shimmed."""
        with pytest.raises(ModuleNotFoundError):
            importlib_import("src.llm.model_profiles")

    def test_nothing_in_src_imports_the_old_module(self):
        """TASK-014: no live import of the deleted module may remain.

        Matches real import statements only — a comment *mentioning* the
        old path (several exist, explaining the move) is not an import.
        """
        src = Path(__file__).resolve().parent.parent / "src"
        offenders = []
        for path in src.rglob("*.py"):
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = line.strip()
                if stripped.startswith(("from src.llm.model_profiles ", "import src.llm.model_profiles")):
                    offenders.append(f"{path.relative_to(src)}: {stripped}")
        assert offenders == [], f"old profiler module still imported: {offenders}"


def importlib_import(name: str):
    import importlib
    return importlib.import_module(name)
