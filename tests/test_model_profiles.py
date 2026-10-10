"""Offline tests for model routing profiles (native vs. text-envelope tools).

Every network call is blocked at its true boundary, so this file is offline
in practice as well as in intent.  See ``_block_network`` below for why the
obvious mock was not enough.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.llm import capability_resolver as cr
from src.llm.capability_resolver import CapabilityResolver
from src.llm.modality import ModelRoute
# The probe moved to the routing profiler package (plan Phase 2); the old
# ``src.llm.model_profiles`` module is deleted and guarded statically in
# tests/test_routing_probe.py.  (Package name is ``model_routing`` —
# ``src/llm/routing.py`` is the road-trip route module.)
from src.llm.model_routing.profiler import probe
from src.llm.model_routing.profiler.probe import (
    ModelProfile,
    ModelProfileStore,
    _parse_text_tool_call,
    detect_profile,
)

ALL_FALSE = {"vision": False, "tools": False, "audio": False, "tts": False}
ALL_VISION = {"vision": True, "tools": False, "audio": False, "tts": False}


@pytest.fixture(autouse=True)
def _block_network():
    """Stop ``_query_ollama_tags`` from making a real HTTP call.

    Without this, every test that builds a ``CapabilityResolver`` with an
    ollama base URL cost a flat ~2.1s of wall clock: ``resolve_all`` warms the
    provider catalogue via ``_warm_catalogue`` → ``_query_ollama_tags``, which
    does a genuine ``httpx`` GET to localhost:11434.  When nothing is
    listening it burns the retry backoff (``_SHOW_BACKOFF_SECONDS`` =
    0.4 + 1.0 + 1.75s) before giving up — so ~30 of the file's 61 tests were
    each paying 2s to be told the network was down.

    Mocking ``_fetch_reported`` does NOT prevent this.  That method is only a
    dict lookup over the catalogue ``_query_ollama_tags`` already fetched, so
    the round-trip has happened by the time it is called.  The correct seam is
    the network function itself.

    ``None`` is the honest value for "the query failed", which is what
    ``_warm_catalogue`` already handles (``catalogue or {}`` → reported
    capabilities all-False, native routing).  Tests that need a populated
    catalogue patch this again with a real mapping.
    """
    with patch(
        "src.llm.capability_resolver._query_ollama_tags", return_value=None
    ) as tags:
        yield tags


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
    @pytest.fixture(autouse=True)
    def _hermetic_enrichment(self, monkeypatch):
        """Neutralise the Phase 2 enrichment (think probe + /api/show facts).

        These tests are about probe *short-circuiting*; the enrichment has
        its own coverage in test_routing_probe.py and must not make real
        HTTP calls from here.
        """
        monkeypatch.setattr(probe, "_probe_thinking", lambda client, model: False)
        monkeypatch.setattr(probe, "fetch_show_facts", lambda base, model: {})

    def test_native_routing_skips_execution_probe(self):
        """One probe suffices when the model is natively native."""
        with patch("src.llm.model_routing.profiler.probe._probe_phase", return_value=True) as phases:
            profile = detect_profile("ollama", "m", "http://x/v1")
        assert profile.text_routing_fallback is False
        assert profile.text_execution_fallback is False
        assert phases.call_count == 1

    def test_routing_fallback_probes_execution_independently(self):
        """Fallback routing → a second probe with the execution prompt."""
        # native routing? no. envelope routing? yes. native execution? yes.
        with patch(
            "src.llm.model_routing.profiler.probe._probe_phase",
            side_effect=[False, True, True],
        ) as phases:
            profile = detect_profile("ollama", "m", "http://x/v1")
        assert profile.text_routing_fallback is True
        assert profile.text_execution_fallback is False
        assert phases.call_count == 3

    def test_routing_and_execution_can_differ(self):
        """The reference never tested this combination."""
        with patch(
            "src.llm.model_routing.profiler.probe._probe_phase",
            side_effect=[False, True, False],  # execution also falls back
        ):
            profile = detect_profile("ollama", "m", "http://x/v1")
        assert profile.text_routing_fallback is True
        assert profile.text_execution_fallback is True

    def test_no_tool_call_in_either_form_returns_none(self):
        """A failed probe must never persist a profile."""
        with patch("src.llm.model_routing.profiler.probe._probe_phase", return_value=False):
            assert detect_profile("ollama", "m", "http://x/v1") is None

    def test_exception_returns_none(self):
        with patch(
            "src.llm.model_routing.profiler.probe._probe_phase", side_effect=RuntimeError("boom")
        ):
            assert detect_profile("ollama", "m", "http://x/v1") is None

    def test_skip_env_returns_native_profile(self, monkeypatch):
        monkeypatch.setenv("CORA_SKIP_ROUTING_PROBE", "1")
        with patch("src.llm.model_routing.profiler.probe._probe_phase") as phases:
            profile = detect_profile("ollama", "m", "http://x/v1")
        phases.assert_not_called()
        assert profile.text_routing_fallback is False

    def test_profile_is_stamped(self):
        with patch("src.llm.model_routing.profiler.probe._probe_phase", return_value=True):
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

    def test_failed_probe_records_a_negative_cache(self, tmp_path):
        """A failure is cached (so it is not retried every boot).

        The routing result is unchanged: native fallback, so the app still
        starts.  What changed is that the failure is now remembered — see
        ``TestProbeFailureIsCached`` — rather than being re-probed forever.
        """
        resolver = self._resolver(tmp_path)
        with patch.object(resolver, "_fetch_reported", return_value=ALL_FALSE), \
             patch(
                 "src.llm.capability_resolver.detect_profile", return_value=None
             ):
            resolver.resolve_all({"analysis": _route("unknown-model")})
        assert resolver.get_routing_flags("analysis") == (False, False)
        profile = resolver._profiles.get("ollama/unknown-model")
        assert profile is not None and profile.probe_failed is True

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


# ---------------------------------------------------------------------------
# Probe staleness gate (digest change or 30-day age)
# ---------------------------------------------------------------------------

def _profile_aged(days: float, digest: str = "") -> ModelProfile:
    """A profile stamped *days* ago, as ISO-8601 UTC."""
    when = datetime.now(timezone.utc) - timedelta(days=days)
    return ModelProfile(
        provider="ollama", model="m", probed_at=when.isoformat(), digest=digest,
    )


class TestProbeStaleness:
    """The gate that decides whether to spend ~14s on a routing probe."""

    def test_fresh_profile_is_not_stale(self):
        assert CapabilityResolver._probe_is_stale(_profile_aged(1), "abc") is False

    def test_profile_older_than_max_age_is_stale(self):
        stale = _profile_aged(probe.max_age_days() + 1)
        assert CapabilityResolver._probe_is_stale(stale, "") is True

    def test_profile_just_under_max_age_is_not_stale(self):
        fresh = _profile_aged(probe.max_age_days() - 1)
        assert CapabilityResolver._probe_is_stale(fresh, "") is False

    def test_digest_change_forces_reprobe_regardless_of_age(self):
        """`ollama pull` replaces the weights, so the old answer may not hold."""
        recent = _profile_aged(0, digest="old-digest")
        assert CapabilityResolver._probe_is_stale(recent, "new-digest") is True

    def test_same_digest_does_not_force_reprobe(self):
        same = _profile_aged(0, digest="same-digest")
        assert CapabilityResolver._probe_is_stale(same, "same-digest") is False

    def test_no_digest_on_either_side_defers_to_age(self):
        """A provider reporting no digest must not re-probe every boot."""
        profile = _profile_aged(1, digest="")
        assert CapabilityResolver._probe_is_stale(profile, "") is False

    def test_missing_probed_at_is_trusted_not_reprobed(self):
        """A profile from an older CoraCortex has no timestamp.

        Re-probing the whole fleet on upgrade would cost ~14s of startup for
        no information, so an absent stamp defers to the digest test alone.
        """
        undated = ModelProfile(provider="ollama", model="m")
        assert CapabilityResolver._probe_is_stale(undated, "") is False

    def test_digest_present_on_only_one_side_is_not_a_mismatch(self):
        """No stored digest means "nothing to compare", not "it changed".

        On the first boot after this change every stored profile lacks a
        digest.  Treating that as a mismatch would mark the whole fleet
        stale and trigger exactly the ~14s re-probe storm we are removing.
        """
        undated = ModelProfile(provider="ollama", model="m")  # digest ""
        assert CapabilityResolver._probe_is_stale(undated, "brand-new") is False

    def test_unparseable_probed_at_is_trusted(self):
        corrupt = ModelProfile(
            provider="ollama", model="m", probed_at="not-a-date"
        )
        assert CapabilityResolver._probe_is_stale(corrupt, "") is False


class TestDigestPersistence:
    def test_digest_is_written_to_the_profile_file(self, tmp_path):
        """The digest must survive a restart, or 'changed' can never be seen."""
        path = tmp_path / "model_profiles.json"
        store = ModelProfileStore(path)
        store.set(ModelProfile(
            provider="ollama", model="m",
            text_routing_fallback=True, digest="digest-123",
        ))
        store.save()

        stored = json.loads(path.read_text(encoding="utf-8"))
        assert stored["models"]["ollama/m"]["digest"] == "digest-123"

    def test_digest_round_trips_through_from_dict(self):
        original = ModelProfile(provider="ollama", model="m", digest="d9")
        restored = ModelProfile.from_dict(
            "ollama", "m", original.to_dict()
        )
        assert restored.digest == "d9"

    def test_old_file_without_digest_loads_as_empty(self):
        """Forward compatibility: a pre-digest file must still load."""
        restored = ModelProfile.from_dict(
            "ollama", "m", {"text_routing_fallback": True}
        )
        assert restored.digest == ""

    def test_changed_digest_triggers_reprobe_on_next_boot(self, tmp_path):
        """End to end: a digest change must cause detect_profile to run."""
        path = tmp_path / "model_profiles.json"
        store = ModelProfileStore(path)
        store.set(_profile_aged(0, digest="old"))
        store.save()

        resolver = CapabilityResolver(
            {"ollama": MagicMock(base_url="http://localhost:11434/v1")},
            profile_store=ModelProfileStore(path),
        )
        resolver._digests[("ollama", "m")] = "new"
        with patch.object(resolver, "_fetch_reported", return_value=ALL_FALSE), \
             patch.object(resolver, "_fetch_digest", return_value="new"), \
             patch(
                 "src.llm.capability_resolver.detect_profile",
                 return_value=ModelProfile("ollama", "m"),
             ) as detect:
            resolver.resolve_all({"analysis": _route("m")})
        detect.assert_called_once()


class TestProbeFailureIsCached:
    """A probe that fails must not be retried on every startup.

    Without a negative cache, a model with a bad API key or one that
    rejects tool calls is re-probed forever — costing real time on every
    boot and never converging.  The failure is recorded instead, and
    retried on the normal schedule.
    """

    def test_failed_probe_writes_a_record(self, tmp_path):
        path = tmp_path / "model_profiles.json"
        store = ModelProfileStore(path)

        resolver = CapabilityResolver(
            {"ollama": MagicMock(base_url="http://localhost:11434/v1")},
            profile_store=store,
        )
        with patch.object(resolver, "_fetch_reported", return_value=ALL_FALSE), \
             patch.object(resolver, "_fetch_digest", return_value="abc"), \
             patch(
                 "src.llm.capability_resolver.detect_profile", return_value=None,
             ):
            resolver.resolve_all({"analysis": _route("m")})

        stored = store.get("ollama/m")
        assert stored is not None, "a failed probe must still be recorded"
        assert stored.probe_failed is True
        assert stored.digest == "abc"
        assert stored.probed_at, "a failure needs a stamp for the age gate"

    def test_cached_failure_is_not_reprobed(self, tmp_path):
        path = tmp_path / "model_profiles.json"
        store = ModelProfileStore(path)
        store.set(replace(
            _profile_aged(0, digest="abc"),  # fresh, matching digest
            probe_failed=True,
        ))
        store.save()

        resolver = CapabilityResolver(
            {"ollama": MagicMock(base_url="http://localhost:11434/v1")},
            profile_store=ModelProfileStore(path),
        )
        with patch.object(resolver, "_fetch_reported", return_value=ALL_FALSE), \
             patch.object(resolver, "_fetch_digest", return_value="abc"), \
             patch(
                 "src.llm.capability_resolver.detect_profile",
                 return_value=ModelProfile("ollama", "m"),
             ) as detect:
            resolver.resolve_all({"analysis": _route("m")})
        detect.assert_not_called()

    def test_failed_probe_defaults_to_native_routing(self, tmp_path):
        """A probe failure must not silently enable text fallbacks."""
        store = ModelProfileStore(tmp_path / "model_profiles.json")
        resolver = CapabilityResolver(
            {"ollama": MagicMock(base_url="http://localhost:11434/v1")},
            profile_store=store,
        )
        with patch.object(resolver, "_fetch_reported", return_value=ALL_FALSE), \
             patch.object(resolver, "_fetch_digest", return_value="abc"), \
             patch(
                 "src.llm.capability_resolver.detect_profile", return_value=None,
             ):
            resolver.resolve_all({"analysis": _route("m")})
        assert resolver.get_routing_flags("analysis") == (False, False)

    def test_old_failure_is_reprobed_after_max_age(self, tmp_path):
        path = tmp_path / "model_profiles.json"
        store = ModelProfileStore(path)
        store.set(replace(
            _profile_aged(probe.max_age_days() + 1, digest="abc"),
            probe_failed=True,
        ))
        store.save()

        resolver = CapabilityResolver(
            {"ollama": MagicMock(base_url="http://localhost:11434/v1")},
            profile_store=ModelProfileStore(path),
        )
        with patch.object(resolver, "_fetch_reported", return_value=ALL_FALSE), \
             patch.object(resolver, "_fetch_digest", return_value="abc"), \
             patch(
                 "src.llm.capability_resolver.detect_profile",
                 return_value=ModelProfile("ollama", "m"),
             ) as detect:
            resolver.resolve_all({"analysis": _route("m")})
        detect.assert_called_once()

    def test_recovery_clears_the_failure_marker(self, tmp_path):
        """Once the probe succeeds the marker must not linger."""
        store = ModelProfileStore(tmp_path / "model_profiles.json")
        resolver = CapabilityResolver(
            {"ollama": MagicMock(base_url="http://localhost:11434/v1")},
            profile_store=store,
        )
        with patch.object(resolver, "_fetch_reported", return_value=ALL_FALSE), \
             patch.object(resolver, "_fetch_digest", return_value="abc"), \
             patch(
                 "src.llm.capability_resolver.detect_profile", return_value=None,
             ):
            resolver.resolve_all({"analysis": _route("m")})
        assert store.get("ollama/m").probe_failed is True

        # Next boot, digest changed -> probe runs again and now succeeds.
        # A fresh resolver, because digest/reported results are memoised
        # per (provider, model) for the lifetime of one instance.
        store2 = ModelProfileStore(tmp_path / "model_profiles.json")
        resolver2 = CapabilityResolver(
            {"ollama": MagicMock(base_url="http://localhost:11434/v1")},
            profile_store=store2,
        )
        with patch.object(resolver2, "_fetch_reported", return_value=ALL_FALSE), \
             patch.object(resolver2, "_fetch_digest", return_value="def"), \
             patch(
                 "src.llm.capability_resolver.detect_profile",
                 return_value=ModelProfile("ollama", "m"),
             ):
            resolver2.resolve_all({"analysis": _route("m")})
        assert store2.get("ollama/m").probe_failed is False

    def test_probe_failed_round_trips_through_the_file(self, tmp_path):
        path = tmp_path / "model_profiles.json"
        store = ModelProfileStore(path)
        store.set(replace(_profile_aged(0, digest="abc"), probe_failed=True))
        store.save()
        assert ModelProfileStore(path).get("ollama/m").probe_failed is True

    def test_old_file_defaults_probe_failed_to_false(self, tmp_path):
        """A file written before this field existed must still load."""
        path = tmp_path / "model_profiles.json"
        path.write_text(json.dumps({"models": {
            "ollama/m": {"probed_at": "2026-01-01T00:00:00+00:00"},
        }}), encoding="utf-8")
        assert ModelProfileStore(path).get("ollama/m").probe_failed is False


class TestFailedProbeBackoff:
    """A failed probe is usually transient, so it retries sooner than a
    successful one expires.

    Phase 0.6 in practice: three profiles in ``data/model_profiles.json``
    carried ``probe_failed: true`` and matched their current digests, so
    the digest and 30-day gates both said "trusted" and the failure was
    frozen in place.  The cause was that Ollama had not finished starting
    when the probe ran.
    """

    def test_failure_younger_than_the_backoff_is_still_trusted(self):
        recent = replace(_profile_aged(0.01, digest="abc"), probe_failed=True)
        assert CapabilityResolver._probe_is_stale(recent, "abc") is False

    def test_failure_older_than_the_backoff_is_stale(self):
        hours = cr._FAILED_PROBE_RETRY_HOURS / 24.0
        old = replace(_profile_aged(hours + 0.01, digest="abc"),
                      probe_failed=True)
        assert CapabilityResolver._probe_is_stale(old, "abc") is True

    def test_backoff_is_much_shorter_than_the_success_bound(self):
        """Otherwise this is not a fix, just a re-spelling of the old gate."""
        assert cr._FAILED_PROBE_RETRY_HOURS < probe.max_age_days() * 24

    def test_a_fresh_failure_is_reprobed(self, tmp_path):
        path = tmp_path / "model_profiles.json"
        store = ModelProfileStore(path)
        store.set(replace(
            _profile_aged(cr._FAILED_PROBE_RETRY_HOURS / 24.0 + 0.01,
                          digest="abc"),
            probe_failed=True,
        ))
        store.save()

        resolver = CapabilityResolver(
            {"ollama": MagicMock(base_url="http://localhost:11434/v1")},
            profile_store=ModelProfileStore(path),
        )
        with patch.object(resolver, "_fetch_reported", return_value=ALL_FALSE), \
             patch.object(resolver, "_fetch_digest", return_value="abc"), \
             patch(
                 "src.llm.capability_resolver.detect_profile",
                 return_value=ModelProfile("ollama", "m"),
             ) as detect:
            resolver.resolve_all({"analysis": _route("m")})
        detect.assert_called_once()


class TestUnresolvableProviderIsRefused:
    """Probing a provider we cannot actually reach is worse than not
    probing it.

    ``_make_probe_client`` does ``base_url or None`` and
    ``api_key or "ollama"``, so a provider with an empty ``base_url`` is
    probed against api.openai.com with the literal key ``"ollama"``.  The
    resulting ``401 Incorrect API key provided: ollama`` reads like a
    credentials problem and points nowhere near the actual cause — a
    ``google`` route in the shipped config, which has no base_url because
    there is no Google adapter in the codebase at all.
    """

    def test_unknown_provider_is_never_probed(self, caplog):
        resolver = CapabilityResolver(
            {"ollama": MagicMock(base_url="http://localhost:11434/v1")},
            profile_store=None,
        )
        with patch.object(resolver, "_fetch_reported", return_value=ALL_FALSE), \
             patch.object(resolver, "_fetch_digest", return_value=""), \
             patch(
                 "src.llm.capability_resolver.detect_profile",
                 return_value=ModelProfile("ghost", "m"),
             ) as detect, \
             caplog.at_level("ERROR"):
            resolver.resolve_all({
                "video": _route("video-api", provider="ghost"),
            })

        detect.assert_not_called()
        assert "not in `providers:`" in caplog.text

    def test_provider_with_no_endpoint_and_no_key_is_refused(self, caplog):
        provider = MagicMock(base_url="", resolve_api_key=lambda: "")
        resolver = CapabilityResolver(
            {"google": provider},
            profile_store=None,
        )
        with patch.object(resolver, "_fetch_reported", return_value=ALL_FALSE), \
             patch.object(resolver, "_fetch_digest", return_value=""), \
             patch(
                 "src.llm.capability_resolver.detect_profile",
                 return_value=ModelProfile("google", "video-api"),
             ) as detect, \
             caplog.at_level("ERROR"):
            resolver.resolve_all({
                "video": _route("video-api", provider="google"),
            })

        detect.assert_not_called()
        assert "neither a base_url nor a resolvable API key" in caplog.text

    def test_refusal_still_marks_capabilities_unknown(self):
        """Refusing must not leave a stale confident answer in place."""
        resolver = CapabilityResolver(
            {"google": MagicMock(base_url="", resolve_api_key=lambda: "")},
            profile_store=None,
        )
        with patch.object(resolver, "_fetch_reported", return_value=ALL_VISION), \
             patch.object(resolver, "_fetch_digest", return_value=""):
            resolver.resolve_all({
                "vision": _route("video-api", provider="google"),
            })

        caps = resolver.get("vision")
        assert caps is not None
        assert caps.supports("vision") is None, "must read as unknown, not False"
        assert resolver.get_routing_flags("vision") == (False, False)
