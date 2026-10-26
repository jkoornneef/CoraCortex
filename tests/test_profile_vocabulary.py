"""The model-profile vocabulary: what exists, and what happens when it doesn't.

A **profile** is a role contract, not a model identity.  The operator picks the
model; the profile only tells a caller what it may assume.  The vocabulary is
CLOSED — defined by the ``model_routes`` dict in ``src/config.py``, not by the
YAML — so that a plugin author picks a tier rather than minting a private one.

(Named ``test_profile_vocabulary.py`` to avoid colliding with
``test_model_profiles.py``, which covers the unrelated *probe cache* in
``src/llm/model_profiles.py`` — capabilities discovered from the provider,
keyed by ``provider/model``.  Two different meanings of "profile" in one repo.)

Two properties matter most, and both are about failure modes rather than
happy paths:

1. **An unknown profile raises.**  It used to fall back to an env-var default,
   which resolved to an *unregistered* profile — and unregistered reads as
   "no restrictions" (``caps=None`` → tools on, ``grants=None`` → the whole
   registry is the pool).  So a typo silently handed the model every tool.  It
   failed open, and invisibly, which is why deleting the old ``tools`` profile
   went unnoticed.
2. **An orphan YAML block warns.**  A hand-added ``models:`` entry is dead
   unless it is also registered in code.  With a closed vocabulary that is the
   intended trade — but the warning has to say so, or the config looks
   effective while doing nothing.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest
import yaml

from src.config import AppConfig
from src.llm.agent_tools import list_available_tools
from src.llm.model_router import ModelRouter

# The active config for this run: ``CORA_CONFIG`` (set by conftest to
# config/test.yaml) when present, else the live app.yaml.  Reading the env
# here is what keeps local app.yaml edits from failing these tests.
APP_YAML = Path(os.environ.get("CORA_CONFIG") or "config/app.yaml")
APP_YAML_SAMPLE = Path("config/app.yaml.sample")

#: The closed vocabulary.  Kept as a literal here on purpose: this test is the
#: tripwire for someone adding a profile without thinking about it.  Adding a
#: name to ``src/config.py`` should make this fail, and the failure should be
#: a deliberate decision to update this list.
PROFILES = {
    "analysis",
    "synthesis",
    "reasoning",
    "reasoning_strong",
    "vision",
    "vision_ingest",
    "speech",
    "video",
    # Added 2026-10-25 (deliberate, per this tripwire): the personal-document
    # extraction lane — venue-opinion mining over receipts/statements/
    # itineraries. Defaults to the analysis profile's settings (local model,
    # no tools) when no `sensitive:` block is configured.
    "sensitive",
}

#: Legacy YAML aliases.  These are alternate spellings read only when the
#: primary key is absent, so they are NOT profiles and must never be routable.
LEGACY_ALIASES = {"intent_detection", "summarization", "entity_extraction", "ocr"}


def _load(tmp_path: Path, body: str) -> AppConfig:
    config_file = tmp_path / "app.yaml"
    config_file.write_text(body, encoding="utf-8")
    return AppConfig.from_file(str(config_file))


def _router(config: AppConfig) -> ModelRouter:
    return ModelRouter(config)


# ---------------------------------------------------------------------------
# The vocabulary
# ---------------------------------------------------------------------------

class TestVocabulary:
    def test_the_shipped_config_has_exactly_the_known_profiles(self):
        cfg = AppConfig.from_file(str(APP_YAML))
        assert set(cfg.model_routes) == PROFILES

    def test_the_sample_config_has_exactly_the_known_profiles(self):
        """The sample is what a new operator copies.  It must not drift."""
        cfg = AppConfig.from_file(str(APP_YAML_SAMPLE))
        assert set(cfg.model_routes) == PROFILES

    def test_default_config_matches_the_shipped_vocabulary(self):
        """``AppConfig()`` with no YAML must not resolve a different set.

        The route table is written out twice — once in ``__post_init__`` and
        once in ``from_file``.  A default config that disagreed with a loaded
        one would mean tests and production saw different profiles.
        """
        assert set(AppConfig().model_routes) == PROFILES

    def test_legacy_aliases_are_not_routable(self):
        """An alias configures a profile; it is not one."""
        cfg = AppConfig.from_file(str(APP_YAML))
        for alias in LEGACY_ALIASES:
            assert alias not in cfg.model_routes

    def test_every_profile_resolves_to_a_model(self):
        """No profile may fall back to a code default in the shipped config.

        A profile present in the vocabulary but missing from ``models:`` still
        resolves (that is the all-or-nothing fallback), so this asserts the
        real config names a model for each one.
        """
        cfg = AppConfig.from_file(str(APP_YAML))
        for name in PROFILES:
            route = cfg.model_routes[name]
            assert route.provider, f"{name} has no provider"
            assert route.model, f"{name} has no model"


# ---------------------------------------------------------------------------
# app.yaml and app.yaml.sample must not drift
# ---------------------------------------------------------------------------

class TestSampleLockstep:
    """These two files are maintained by hand in lockstep.

    A sample that teaches different defaults than the live config is worse
    than no sample: it is authoritative-looking and wrong.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def live(cls) -> AppConfig:
        return AppConfig.from_file(str(APP_YAML))

    @pytest.fixture(scope="class")
    @classmethod
    def sample(cls) -> AppConfig:
        return AppConfig.from_file(str(APP_YAML_SAMPLE))

    def test_provider_model_and_tier_match(self, live, sample):
        for name in PROFILES:
            a, b = live.model_routes[name], sample.model_routes[name]
            assert (a.provider, a.model, a.tier) == (b.provider, b.model, b.tier), (
                f"{name} differs between app.yaml and app.yaml.sample"
            )

    def test_tool_policy_matches(self, live, sample):
        for name in PROFILES:
            a, b = live.model_routes[name], sample.model_routes[name]
            assert (a.tools_enabled, a.tools_allowed, a.tools_disallowed) == (
                b.tools_enabled, b.tools_allowed, b.tools_disallowed,
            ), f"{name} tool policy differs between app.yaml and app.yaml.sample"

    def test_capability_overrides_match(self, live, sample):
        for name in PROFILES:
            a, b = live.model_routes[name], sample.model_routes[name]
            assert (a.vision, a.audio, a.tts) == (b.vision, b.audio, b.tts), (
                f"{name} capability flags differ between the two configs"
            )


# ---------------------------------------------------------------------------
# Unknown profiles fail loudly, in both directions
# ---------------------------------------------------------------------------

class TestUnknownProfileIsLoud:
    def test_resolving_an_unknown_profile_raises(self, tmp_path):
        cfg = _load(tmp_path, "app:\n  name: test\n")
        router = _router(cfg)
        with pytest.raises(KeyError) as exc:
            router._configured_route("plugin1")
        # The message must name the bad profile AND list the real ones, or an
        # operator staring at a KeyError has no idea what to type.
        message = str(exc.value)
        assert "plugin1" in message
        assert "reasoning" in message
        assert "vision_ingest" in message

    @pytest.mark.parametrize("alias", sorted(LEGACY_ALIASES))
    def test_a_legacy_alias_is_not_routable(self, tmp_path, alias):
        """Aliases configure; they do not route.

        They are read only as a fallback when the primary key is absent, so
        treating one as a profile would let a caller silently get the wrong
        model.
        """
        cfg = _load(tmp_path, "app:\n  name: test\n")
        with pytest.raises(KeyError):
            _router(cfg)._configured_route(alias)

    def test_a_typo_raises_rather_than_defaulting_to_every_tool(self, tmp_path):
        """The specific regression this guards.

        The old fallback returned an env-var default route.  That route name
        was never registered with the capability resolver, so
        ``resolver.get(name)`` returned ``None``, ``llm_call`` read
        ``caps_tools=True`` and ``grants=None``, and ``resolve_rights``
        treats that as "no allow-list" with the whole registry as the pool.
        A typo therefore produced MORE access, not less.
        """
        cfg = _load(tmp_path, "app:\n  name: test\n")
        router = _router(cfg)
        with pytest.raises(KeyError):
            router._configured_route("synthesise")  # British spelling

    def test_a_yaml_block_with_no_registered_profile_warns(
        self, tmp_path, caplog
    ):
        """A hand-added block is dead config — and must say so.

        The vocabulary is closed, so the only fix is to register the name in
        ``src/config.py``.  A warning that does not say that leaves the
        operator editing YAML that can never take effect.
        """
        body = """
models:
  analysis:
    provider: "ollama"
    model: "mistral"
  plug1:
    provider: "ollama"
    model: "llama3.1"
"""
        with caplog.at_level(logging.WARNING, logger="src.config"):
            cfg = _load(tmp_path, body)
        assert "plug1" in caplog.text
        assert "src/config.py" in caplog.text, (
            "the warning must name where the vocabulary is defined, or the "
            "operator keeps editing YAML that cannot take effect"
        )
        # And it really is ignored.
        assert "plug1" not in cfg.model_routes

    def test_a_known_profile_never_warns(self, tmp_path, caplog):
        body = yaml.safe_dump({
            "models": {name: {"provider": "ollama", "model": "m"}
                       for name in PROFILES}
        })
        with caplog.at_level(logging.WARNING, logger="src.config"):
            _load(tmp_path, body)
        assert "not a known profile" not in caplog.text

    def test_a_legacy_alias_block_does_not_warn(self, tmp_path, caplog):
        """A leftover alias block is a real config, not an orphan.

        Users may still have ``models: { summarization: ... }`` from before
        the routes were renamed.  It configures ``synthesis``; warning about
        it would be noise.
        """
        body = """
models:
  summarization:
    provider: "ollama"
    model: "qwen3.5:latest"
"""
        with caplog.at_level(logging.WARNING, logger="src.config"):
            cfg = _load(tmp_path, body)
        assert "not a known profile" not in caplog.text
        # …and it did its job.
        assert cfg.model_routes["synthesis"].model == "qwen3.5:latest"


# ---------------------------------------------------------------------------
# Accessors
# ---------------------------------------------------------------------------

class TestProfileAccessors:
    def test_each_accessor_returns_its_own_profile(self, tmp_path):
        body = yaml.safe_dump({
            "models": {name: {"provider": "ollama", "model": f"m-{name}"}
                       for name in PROFILES}
        })
        cfg = _load(tmp_path, body)
        router = _router(cfg)
        assert router.get_analysis_route().model == "m-analysis"
        assert router.get_synthesis_route().model == "m-synthesis"
        assert router.get_reasoning_route().model == "m-reasoning"
        assert router.get_reasoning_strong_route().model == "m-reasoning_strong"
        assert router.get_vision_ingest_route().model == "m-vision_ingest"

    def test_there_is_no_ambiguous_vision_accessor(self, tmp_path):
        """The two vision paths differ only in profile, so the name must too.

        An accessor called ``get_vision_route`` could not say which of the two
        it meant, and callers would reach for whichever one happened to exist.
        """
        cfg = _load(tmp_path, "app:\n  name: test\n")
        router = _router(cfg)
        assert not hasattr(router, "get_vision_route")
        assert router.get_vision_ingest_route() is not None

    def test_no_accessor_sniffs_for_an_unset_profile(self, tmp_path):
        """Regression: the old ``get_tools_route`` compared against a sentinel.

        It checked whether the route was ``ollama/llama3.1`` and, if so,
        silently returned the analysis route instead.  Configuring the very
        model that happened to be the default therefore gave you the default.
        A profile either exists or it does not.
        """
        body = """
models:
  analysis:
    provider: "ollama"
    model: "mistral"
  reasoning:
    provider: "ollama"
    model: "llama3.1"
"""
        cfg = _load(tmp_path, body)
        router = _router(cfg)
        # Explicitly configured as llama3.1 — it must come back as itself,
        # not be silently redirected to analysis.
        assert router.get_reasoning_route().model == "llama3.1"
        assert router.get_analysis_route().model == "mistral"


# ---------------------------------------------------------------------------
# Tool policy is declared, valid, and non-trivial
# ---------------------------------------------------------------------------

class TestToolPolicyIsDeclared:
    def test_no_profile_carries_an_unregistered_tool_name(self):
        """A typo in an allow-list looks exactly like a working deny-list.

        An unrecognised name is silently dropped, so a misspelled
        ``write_fil`` makes the list look like it is blocking writes when it
        is merely misspelled.
        """
        available = set(list_available_tools())
        cfg = AppConfig.from_file(str(APP_YAML))
        for name, route in cfg.model_routes.items():
            for tool in route.tools_allowed or ():
                assert tool == "*" or tool in available, (
                    f"{name} lists unregistered tool {tool!r}"
                )

    def test_a_tools_enabled_profile_has_a_non_empty_allow_list(self):
        """``tools.enabled: true`` with no allow-list means EVERY tool.

        ``tools_allowed is None`` is "no allow-list", and
        ``resolve_rights`` then treats the entire registry as the pool.  A
        profile that means to be selective must say so.
        """
        cfg = AppConfig.from_file(str(APP_YAML))
        for name in ("synthesis", "reasoning", "reasoning_strong"):
            route = cfg.model_routes[name]
            assert route.tools_allowed, f"{name} is tools-enabled with no allow-list"
            assert "*" not in route.tools_allowed, (
                f"{name} uses a wildcard; name the tools it needs instead"
            )

    def test_a_profile_with_no_tools_declares_none_available(self):
        cfg = AppConfig.from_file(str(APP_YAML))
        for name in ("analysis", "vision", "vision_ingest", "speech", "video"):
            route = cfg.model_routes[name]
            assert route.effective_tools() == (), (
                f"{name} must resolve to zero tools, not to an open list"
            )

    def test_sensitive_configs_expose_only_the_approved_safe_tools(self):
        approved = {
            "calculate", "convert_units", "convert_currency",
            "get_weather", "get_current_time",
        }
        for path in ("config/app.yaml", "config/app.yaml.sample"):
            route = AppConfig.from_file(path).model_routes["sensitive"]
            assert set(route.effective_tools()) == approved

    def test_sensitive_defaults_to_the_analysis_profile(self, tmp_path):
        """The whole point of the alias argument on ``route("sensitive",
        "analysis")``: with no ``sensitive:`` block, the personal-document
        lane inherits analysis's provider/model AND its tools-off policy, so
        an unconfigured install still sends statements to a local model with
        no toolset — never to a default the operator never chose."""
        cfg = _load(tmp_path, """
models:
    analysis:
        provider: ollama
        model: local-analysis
        tools:
            enabled: false
""")
        analysis = cfg.model_routes["analysis"]
        sensitive = cfg.model_routes["sensitive"]
        assert (sensitive.provider, sensitive.model) == (
            analysis.provider, analysis.model,
        )
        assert sensitive.tools_enabled is False


# ---------------------------------------------------------------------------
# Where the new profiles are used
# ---------------------------------------------------------------------------

class TestIngestUsesTheIngestProfile:
    """Ingest and chat share code and differ only in profile.

    Before the split, ``describe_image`` hardcoded ``route_name="vision"``,
    so background enrichment answered on the strong, slow chat model while the
    ``ingestion.images`` model the operator had chosen sat there unused.
    """

    def test_the_llm_call_path_asks_for_the_ingest_profile(self, monkeypatch):
        from src.ingestion.image_enrich import ImageEnrichOptions, describe_image

        seen = {}

        def _fake_call(request, **kwargs):
            seen["request"] = request
            return ("a beach", [])

        monkeypatch.setattr("src.llm.llm_call.llm_call", _fake_call)
        describe_image(
            b"jpeg",
            "prompt",
            options=ImageEnrichOptions(describe=True),
            model_router=MagicMockRouter(),
        )
        assert seen["request"].model_category == "vision_ingest"
        assert seen["request"].vision is True
        # Enrichment runs over untrusted third-party images; it must never be
        # handed the agent toolset.
        assert seen["request"].requested_tools == []

    def test_the_subagent_path_asks_for_the_ingest_profile(self):
        """The subagent form is the preferred path when a runner exists."""
        import inspect

        from src.ingestion import image_enrich

        source = inspect.getsource(image_enrich._call_via_subagent)
        assert 'route_name="vision_ingest"' in source
        assert 'route_name="vision"' not in source


class MagicMockRouter:
    """A router stand-in — ``describe_image`` only passes it through."""

    def __getattr__(self, name):
        raise AttributeError(name)
