"""Tests for the per-profile `routing:` metadata block (spec §6; TASK-015).

The contract that matters: **existing configs load unchanged and get the
code defaults**, an explicit block overrides field-by-field, and an invalid
value warns and falls back per key — never crashes, never silently widens
a safety-relevant value (``lend``).
"""

from __future__ import annotations

from pathlib import Path

from src.llm.modality import (
    ProfileRouting,
    ModelRoute,
    ROUTING_DEFAULTS,
    routing_meta,
)


# ---------------------------------------------------------------------------
# Code defaults
# ---------------------------------------------------------------------------

class TestDefaults:
    def test_analysis_default(self):
        meta = routing_meta("analysis")
        assert meta.think is False
        assert meta.expected_out_tokens == {"decision": 60}
        assert meta.lend == "any"

    def test_synthesis_default(self):
        meta = routing_meta("synthesis")
        assert meta.think is None
        assert meta.expected_out_tokens == {"decision": 150, "final": 500}
        assert meta.lend == "any"

    def test_reasoning_strong_is_an_excursion(self):
        meta = routing_meta("reasoning_strong")
        assert meta.lend == "same_turn_decision"
        assert meta.release == "after_turn"

    def test_vision_branches_never_lend(self):
        assert routing_meta("vision").lend == "never"
        assert routing_meta("vision_ingest").lend == "never"
        assert routing_meta("vision_ingest").max_seconds_per_item == 12.0

    def test_speech_and_video_have_no_defaults(self):
        assert routing_meta("speech") == ProfileRouting()
        assert routing_meta("video") == ProfileRouting()

    def test_unknown_profile_gets_empty_meta(self):
        assert routing_meta("made_up") == ProfileRouting()


# ---------------------------------------------------------------------------
# Explicit overrides merge field-by-field
# ---------------------------------------------------------------------------

class TestOverrides:
    def test_explicit_block_overrides_only_named_keys(self):
        meta = routing_meta("analysis", {"lend": "never"})
        assert meta.lend == "never"
        # untouched keys keep the defaults
        assert meta.think is False
        assert meta.expected_out_tokens == {"decision": 60}

    def test_none_clears_a_default(self):
        meta = routing_meta("reasoning_strong", {"release": None})
        assert meta.release is None
        assert meta.lend == "same_turn_decision"  # default survives

    def test_profile_routing_instance_passes_through(self):
        explicit = ProfileRouting(think=True, lend="same_turn_decision")
        meta = routing_meta("analysis", explicit)
        assert meta.think is True
        assert meta.lend == "same_turn_decision"
        assert meta.expected_out_tokens == {"decision": 60}  # default kept

    def test_non_mapping_is_ignored(self):
        meta = routing_meta("analysis", "nonsense")
        assert meta == routing_meta("analysis")


# ---------------------------------------------------------------------------
# Invalid values warn and fall back per key
# ---------------------------------------------------------------------------

class TestInvalidValues:
    def test_bad_lend_keeps_default(self):
        meta = routing_meta("analysis", {"lend": "always"})
        assert meta.lend == "any"  # default, not None, not "always"

    def test_bad_think_keeps_default(self):
        meta = routing_meta("analysis", {"think": "yes"})
        assert meta.think is False

    def test_bad_release_keeps_default(self):
        meta = routing_meta("reasoning_strong", {"release": "never"})
        assert meta.release == "after_turn"

    def test_bad_expected_out_tokens_keeps_default(self):
        meta = routing_meta("synthesis", {"expected_out_tokens": "lots"})
        assert meta.expected_out_tokens == {"decision": 150, "final": 500}

    def test_negative_budget_keeps_default(self):
        meta = routing_meta("vision_ingest", {"max_seconds_per_item": -1})
        assert meta.max_seconds_per_item == 12.0


# ---------------------------------------------------------------------------
# Wiring: ModelRoute + the real app.yaml loader
# ---------------------------------------------------------------------------

class TestWiring:
    def test_model_route_default_has_empty_routing(self):
        route = ModelRoute(provider="ollama", model="m")
        assert route.routing == ProfileRouting()

    def test_route_equality_ignores_expected_out_tokens(self):
        """expected_out_tokens is informational — compare=False."""
        a = ModelRoute(provider="ollama", model="m")
        b = ModelRoute(
            provider="ollama", model="m",
            routing=ProfileRouting(expected_out_tokens={"decision": 1}),
        )
        assert a == b

    def test_real_app_yaml_loads_defaults(self):
        """The shipped config has no `routing:` blocks — defaults apply."""
        from src.config import AppConfig

        config = AppConfig.from_file(Path("./config/app.yaml"))
        analysis = config.model_routes["analysis"]
        assert analysis.routing.lend == "any"
        assert analysis.routing.think is False
        strong = config.model_routes["reasoning_strong"]
        assert strong.routing.release == "after_turn"

    def test_defaults_dict_covers_the_text_ladder(self):
        for name in ("analysis", "synthesis", "reasoning", "reasoning_strong"):
            assert name in ROUTING_DEFAULTS
