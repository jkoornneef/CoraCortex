"""Tests for the runtime router core (plan Phase 3, TASK-020..027).

What is pinned here:

1. **Decision order** — each branch of spec §11 against a fake host state
   (the Phase 7 ``FakeOllama`` shares this surface).
2. **Legacy equivalence** — no plan on disk ⇒ behavior identical to
   today (REQ-001); a wired router with an unusable plan is a no-op.
3. **Plan validation drops entries, never the plan** (spec §9).
4. **Override merge semantics** — present replaces, ``null`` removes,
   absent falls through; bad entries warn + are ignored.
5. **Ingest firewall** (REQ-005) and the **ChatAgent static guard**
   (TEST-012 / D-003): no hardcoded model construction outside the
   allowed files.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from src.llm.modality import ModelRoute
from src.llm.model_routing import (
    INGEST_CALL_DEFAULTS,
    OptimalModelRouter,
    OverrideFile,
    TurnContext,
    begin_turn,
    current_turn,
    end_turn,
    ingest_profile,
    load_plan,
    normalize_model,
)
from src.llm.model_routing.overrides import apply_overrides
from src.llm.model_routing.plan import (
    AcceptEntry, ProfilePlan, RoutingPlan, load_plan as load_plan_direct,
)


# ---------------------------------------------------------------------------
# Fake host state (the Phase 7 FakeOllama shares this surface)
# ---------------------------------------------------------------------------

class FakeState:
    def __init__(self, installed=None, resident=(), *, snapshot_fails=False):
        self._installed = dict(installed or {})
        self._resident = set(resident)
        self._snapshot_fails = snapshot_fails
        self.calls: list[str] = []

    def snapshot(self):
        self.calls.append("snapshot")
        if self._snapshot_fails:
            return None
        return {
            normalize_model(model): {
                "name": model, "size": 1, "size_vram": 1,
                "digest": "", "expires_at": "", "context_length": None,
            }
            for model in self._resident
        }

    def installed(self):
        self.calls.append("installed")
        return dict(self._installed)

    def invalidate(self):
        pass


def _installed(*models):
    return {normalize_model(m): {"name": normalize_model(m), "digest": f"d-{m}"}
            for m in models}


def _route(model="configured-model", provider="ollama"):
    return ModelRoute(provider=provider, model=model)


def _write_plan(tmp_path: Path, *, home_a="ollama/light", home_b="ollama/heavy",
                accept_decision=None) -> Path:
    plan = {
        "schema": 1,
        "host": {"id": "abc123", "url": "http://test"},
        "fingerprint": {"profiles_hash": "", "digests": {}},
        "ctx": {"ollama/light": 4096, "ollama/heavy": 8192},
        "resident_set": ["ollama/light"],
        "profiles": {
            "analysis": {
                "home": home_a, "think": False,
                "accept_resident": {
                    "decision": accept_decision or [], "final": [],
                },
            },
            "synthesis": {
                "home": home_b,
                "accept_resident": {"final": [], "decision": []},
            },
        },
        "stats": {},
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    return path


def _router(tmp_path, plan_path, state, bindings=None, **kwargs):
    # Hermetic: the REAL config/routing_overrides.json must never leak into
    # these tests (it once did — its resident_set wiped fixture residency).
    kwargs.setdefault(
        "overrides", OverrideFile(tmp_path / "no_overrides.json")
    )
    router = OptimalModelRouter(
        bindings if bindings is not None else {
            "analysis": _route("ollama/light"),
            "synthesis": _route("ollama/heavy"),
        },
        state=state,
        plan_path=plan_path,
        **kwargs,
    )
    return router


# ---------------------------------------------------------------------------
# Decision order (spec §11)
# ---------------------------------------------------------------------------

class TestDecisionOrder:
    def test_cloud_binding_never_touches_the_host(self, tmp_path):
        state = FakeState(_installed("ollama/light"))
        router = _router(
            tmp_path, tmp_path / "missing.json", state,
            bindings={"analysis": _route("gpt-4o", provider="openai")},
        )
        resolution = router.resolve("analysis")
        assert resolution.reason == "cloud"
        assert (resolution.provider, resolution.model) == ("openai", "gpt-4o")
        assert state.calls == []  # not one Ollama call (REQ-003)

    @pytest.mark.parametrize(
        ("provider", "model"),
        [
            ("openrouter", "openrouter/mimo"),
            ("copilot", "copilot/model"),
            ("openai", "gpt-model"),
            ("mimo", "mimo/model"),
        ],
    )
    def test_cloud_sensitive_binding_cannot_be_rebound_by_local_plan(
        self, tmp_path, provider, model,
    ):
        plan_path = _write_plan(tmp_path)
        plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
        plan_data["profiles"]["sensitive"] = {
            "home": "ollama/light",
            "accept_resident": {"decision": [], "final": []},
        }
        plan_path.write_text(json.dumps(plan_data), encoding="utf-8")
        state = FakeState(_installed("ollama/light", "ollama/heavy"))
        router = _router(
            tmp_path, plan_path, state,
            bindings={"sensitive": _route(model, provider=provider)},
        )

        resolution = router.resolve("sensitive")

        assert (resolution.provider, resolution.model) == (provider, model)
        assert resolution.reason == "cloud"
        assert state.calls == []

    def test_local_sensitive_binding_stays_on_ollama_with_local_plan(self, tmp_path):
        plan_path = _write_plan(tmp_path)
        plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
        plan_data["ctx"]["ollama/sensitive"] = 4096
        plan_data["resident_set"].append("ollama/sensitive")
        plan_data["profiles"]["sensitive"] = {
            "home": "ollama/sensitive",
            "accept_resident": {"decision": [], "final": []},
        }
        plan_path.write_text(json.dumps(plan_data), encoding="utf-8")
        state = FakeState(
            _installed("ollama/light", "ollama/heavy", "ollama/sensitive"),
            resident=["ollama/sensitive"],
        )
        router = _router(
            tmp_path, plan_path, state,
            bindings={"sensitive": _route("ollama/sensitive")},
        )

        resolution = router.resolve("sensitive")

        assert resolution.provider == "ollama"
        assert resolution.model == normalize_model("ollama/sensitive")

    def test_no_plan_gives_legacy_binding(self, tmp_path):
        state = FakeState(_installed("ollama/light"))
        router = _router(tmp_path, tmp_path / "missing.json", state)
        resolution = router.resolve("analysis")
        assert resolution.reason == "legacy_no_plan"
        assert resolution.model == "ollama/light"
        assert resolution.options == {}

    def test_home_resident_selects_home(self, tmp_path):
        plan = _write_plan(tmp_path)
        state = FakeState(_installed("ollama/light", "ollama/heavy"),
                          resident=["ollama/light"])
        router = _router(tmp_path, plan, state)
        resolution = router.resolve("analysis")
        assert resolution.reason == "home"
        assert resolution.model == normalize_model("ollama/light")
        assert resolution.options["num_ctx"] == 4096
        assert resolution.options["think"] is False

    def test_empty_start_then_warm_pair_uses_each_profile_home(self, tmp_path, caplog):
        caplog.set_level("INFO")
        plan_path = _write_plan(tmp_path, accept_decision=[
            {"model": "ollama/heavy", "scope": "any", "gate": "pass"},
        ])
        raw = json.loads(plan_path.read_text(encoding="utf-8"))
        raw["resident_set"] = ["ollama/light", "ollama/heavy"]
        raw["verified_resident_set"] = ["ollama/light", "ollama/heavy"]
        plan_path.write_text(json.dumps(raw), encoding="utf-8")
        state = FakeState(_installed("ollama/light", "ollama/heavy"))
        router = _router(tmp_path, plan_path, state)

        first_analysis = router.resolve("analysis")
        state._resident.add(first_analysis.model)
        synthesis = router.resolve("synthesis")
        state._resident.add(synthesis.model)
        second_analysis = router.resolve("analysis")

        assert [first_analysis.model, synthesis.model, second_analysis.model] == [
            normalize_model("ollama/light"),
            normalize_model("ollama/heavy"),
            normalize_model("ollama/light"),
        ]
        assert [first_analysis.reason, synthesis.reason, second_analysis.reason] == [
            "home", "home", "home",
        ]
        assert set(state._resident) == {
            normalize_model("ollama/light"), normalize_model("ollama/heavy"),
        }
        assert "profile=analysis model=light:latest reason=home" in caplog.text
        assert "profile=synthesis model=heavy:latest reason=home" in caplog.text

    def test_analysis_think_off_reaches_provider_adapter(self, tmp_path, monkeypatch):
        from src.config import AppConfig
        from src.llm import llmrequest
        from src.llm.model_router import ModelRouter

        plan = _write_plan(tmp_path)
        state = FakeState(_installed("ollama/light", "ollama/heavy"),
                          resident=["ollama/light"])
        optimal_router = _router(tmp_path, plan, state)
        config = AppConfig(model_routes={
            "analysis": _route("ollama/configured"),
        })
        model_router = ModelRouter(config)
        model_router.set_optimal_router(optimal_router)
        routed_model = model_router._model(
            config.model_routes["analysis"], profile="analysis",
            step_kind="decision",
        )
        observed = {}

        class FakeChatAgent:
            def __init__(self, **kwargs):
                observed.update(kwargs)

            def run(self, *_args, **_kwargs):
                return "ok", []

        monkeypatch.setattr(llmrequest, "ChatAgent", FakeChatAgent)

        assert routed_model.generate("classify") == "ok"
        assert observed["options"]["think"] is False

    def test_accept_list_beats_a_cold_home(self, tmp_path):
        plan = _write_plan(tmp_path, accept_decision=[
            {"model": "ollama/heavy", "scope": "any", "margin_s": 6.0, "gate": "pass"},
        ])
        state = FakeState(_installed("ollama/light", "ollama/heavy"),
                          resident=["ollama/heavy"])
        router = _router(tmp_path, plan, state)
        resolution = router.resolve("analysis", step_kind="decision")
        assert resolution.reason == "resident_accept"
        assert resolution.model == normalize_model("ollama/heavy")
        assert resolution.options["num_ctx"] == 8192  # plan ctx, not home's

    def test_same_turn_scope_requires_turn_history(self, tmp_path):
        plan = _write_plan(tmp_path, accept_decision=[
            {"model": "ollama/heavy", "scope": "same_turn", "gate": "pass"},
        ])
        state = FakeState(_installed("ollama/light", "ollama/heavy"),
                          resident=["ollama/heavy"])
        router = _router(tmp_path, plan, state)

        # No turn → scope unsatisfied → cold home.
        assert router.resolve("analysis").model == normalize_model("ollama/light")

        # Turn that already loaded heavy → accepted.  (TurnContext stores
        # NORMALIZED names — the router adds them that way.)
        turn = TurnContext(loaded={normalize_model("ollama/heavy")})
        resolution = router.resolve("analysis", turn=turn)
        assert resolution.reason == "resident_accept"
        assert resolution.model == normalize_model("ollama/heavy")

    def test_trip_decision_may_use_hot_strong_model_but_final_may_not(self, tmp_path):
        strong = "ollama/reasoning-strong"
        path = _write_plan(tmp_path, accept_decision=[
            {"model": strong, "scope": "same_turn"},
        ])
        router = _router(
            tmp_path, path,
            FakeState(_installed("ollama/light", "ollama/heavy", strong),
                      resident=[strong]),
        )
        turn = TurnContext(loaded={normalize_model(strong)})

        decision = router.resolve("analysis", step_kind="decision", turn=turn)
        final = router.resolve("analysis", step_kind="final", turn=turn)

        assert decision.model == normalize_model(strong)
        assert decision.reason == "resident_accept"
        assert final.model == normalize_model("ollama/light")
        assert final.reason == "home"

    def test_trip_sequence_uses_strong_only_for_later_decisions(self, tmp_path):
        reasoning = "ollama/reasoning"
        strong = "ollama/reasoning-strong"
        synthesis = "ollama/heavy"
        path = _write_plan(tmp_path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["profiles"]["synthesis"]["home"] = synthesis
        raw["profiles"]["reasoning"] = {
            "home": reasoning,
            "accept_resident": {
                "decision": [{"model": strong, "scope": "same_turn"}],
                "final": [],
            },
        }
        raw["profiles"]["reasoning_strong"] = {
            "home": strong,
            "release": "after_turn",
            "accept_resident": {"decision": [], "final": []},
        }
        path.write_text(json.dumps(raw), encoding="utf-8")
        installed = _installed(
            "ollama/light", synthesis, reasoning, strong,
        )
        state = FakeState(installed, resident=[synthesis, strong])
        released = []
        router = _router(
            tmp_path, path, state,
            bindings={
                "analysis": _route("ollama/light"),
                "synthesis": _route(synthesis),
                "reasoning": _route(reasoning),
                "reasoning_strong": _route(strong),
            },
            on_turn_end=lambda turn: released.extend(
                model for model in turn.loaded if model == normalize_model(strong)
            ),
        )
        turn = begin_turn("trip-scenario")
        sequence = [
            ("synthesis", "final"),
            ("reasoning", "decision"),
            ("reasoning_strong", "decision"),
            ("reasoning", "decision"),
            ("reasoning_strong", "decision"),
            ("reasoning", "decision"),
            ("synthesis", "final"),
        ]

        try:
            resolutions = [
                router.resolve(profile, step_kind=kind, turn=turn)
                for profile, kind in sequence
            ]
        finally:
            end_turn()

        assert [resolution.model for resolution in resolutions] == [
            normalize_model(synthesis),
            normalize_model(reasoning),
            normalize_model(strong),
            normalize_model(strong),
            normalize_model(strong),
            normalize_model(strong),
            normalize_model(synthesis),
        ]
        assert [resolution.reason for resolution in resolutions] == [
            "home", "home", "home", "resident_accept", "home",
            "resident_accept", "home",
        ]
        assert released == [normalize_model(strong)]

    def test_force_home_skips_accept_lists(self, tmp_path):
        plan = _write_plan(tmp_path, accept_decision=[
            {"model": "ollama/heavy", "scope": "any", "gate": "pass"},
        ])
        state = FakeState(_installed("ollama/light", "ollama/heavy"),
                          resident=["ollama/heavy"])
        router = _router(tmp_path, plan, state)
        resolution = router.resolve("analysis", force="home")
        assert resolution.reason == "forced"
        assert resolution.model == normalize_model("ollama/light")

    def test_force_model_id_pins_that_model(self, tmp_path):
        plan = _write_plan(tmp_path)
        state = FakeState(_installed("ollama/light", "ollama/heavy"))
        router = _router(tmp_path, plan, state)
        resolution = router.resolve("analysis", force="ollama/heavy")
        assert resolution.reason == "forced"
        assert resolution.model == normalize_model("ollama/heavy")
        # An excursion model gets the short safety-net keep-alive.
        assert resolution.options["keep_alive"] == "60s"

    def test_force_unknown_model_falls_back_home(self, tmp_path):
        plan = _write_plan(tmp_path)
        state = FakeState(_installed("ollama/light"))
        router = _router(tmp_path, plan, state)
        resolution = router.resolve("analysis", force="ollama/nope")
        assert resolution.reason == "forced"
        assert resolution.model == normalize_model("ollama/light")

    def test_failed_snapshot_goes_home(self, tmp_path):
        plan = _write_plan(tmp_path)
        state = FakeState(_installed("ollama/light", "ollama/heavy"),
                          snapshot_fails=True)
        router = _router(tmp_path, plan, state)
        resolution = router.resolve("analysis")
        assert resolution.reason == "home"
        assert resolution.model == normalize_model("ollama/light")

    def test_nothing_resident_goes_home_and_offers_prewarm(self, tmp_path):
        plan = _write_plan(tmp_path, accept_decision=[
            {"model": "ollama/heavy", "scope": "any", "gate": "pass"},
        ])
        state = FakeState(_installed("ollama/light", "ollama/heavy"))
        warmed: list[str] = []
        router = _router(tmp_path, plan, state, on_prewarm=warmed.append)
        resolution = router.resolve("analysis")
        assert resolution.reason == "home"
        assert warmed == []
        router.after_call("analysis")
        assert warmed == ["analysis"]

    def test_cold_start_metadata_never_overrides_profile_home(self, tmp_path, caplog):
        caplog.set_level("INFO")
        plan = _write_plan(tmp_path, accept_decision=[
            {"model": "ollama/heavy", "scope": "any", "gate": "pass"},
        ])
        raw = json.loads(plan.read_text(encoding="utf-8"))
        raw["workhorse"] = "ollama/heavy"
        raw["cold_start"] = {
            "profile": "analysis", "step_kind": "decision",
            "model": "ollama/heavy", "ctx": 6144,
        }
        raw["profiles"]["analysis"]["accept_resident_images"] = {
            "decision": [{"model": "ollama/heavy", "scope": "any", "gate": "pass"}],
        }
        plan.write_text(json.dumps(raw), encoding="utf-8")
        state = FakeState(_installed("ollama/light", "ollama/heavy"))
        router = _router(tmp_path, plan, state)

        resolution = router.resolve("analysis")
        assert resolution.reason == "home"
        assert resolution.model == normalize_model("ollama/light")
        assert resolution.options["keep_alive"] == "30m"
        assert resolution.options["num_ctx"] == 4096
        assert "[routing] profile=analysis model=light:latest reason=home" in caplog.text

        resident_state = FakeState(
            _installed("ollama/light", "ollama/heavy"), resident=["ollama/heavy"]
        )
        resident_router = _router(tmp_path, plan, resident_state)
        resident = resident_router.resolve("analysis")
        assert resident.reason == "resident_accept"
        assert resident.model == normalize_model("ollama/heavy")

        unrelated_state = FakeState(
            _installed("ollama/light", "ollama/heavy", "ollama/unrelated"),
            resident=["ollama/unrelated"],
        )
        unrelated_router = _router(tmp_path, plan, unrelated_state)
        unrelated = unrelated_router.resolve("analysis")
        assert unrelated.reason == "home"
        assert unrelated.model == normalize_model("ollama/light")

    def test_image_requests_use_only_image_conditioned_accepts(self, tmp_path):
        plan = _write_plan(tmp_path, accept_decision=[
            {"model": "ollama/heavy", "scope": "any", "gate": "pass"},
        ])
        raw = json.loads(plan.read_text(encoding="utf-8"))
        raw["profiles"]["analysis"]["accept_resident_images"] = {"decision": []}
        plan.write_text(json.dumps(raw), encoding="utf-8")
        state = FakeState(_installed("ollama/light", "ollama/heavy"),
                          resident=["ollama/heavy"])
        router = _router(tmp_path, plan, state)

        assert router.resolve("analysis").reason == "resident_accept"
        image_resolution = router.resolve("analysis", has_images=True)
        assert image_resolution.reason == "home"
        assert image_resolution.model == normalize_model("ollama/light")

    def test_background_priority_never_prewarms(self, tmp_path):
        plan = _write_plan(tmp_path)
        state = FakeState(_installed("ollama/light"))
        warmed: list[str] = []
        router = _router(tmp_path, plan, state, on_prewarm=warmed.append)
        resolution = router.resolve("analysis", priority="background")
        assert resolution.reason == "home"
        assert warmed == []
        router.after_call("analysis", priority="background")
        assert warmed == []

    def test_resident_set_gets_long_keep_alive(self, tmp_path):
        plan = _write_plan(tmp_path)
        state = FakeState(_installed("ollama/light"), resident=["ollama/light"])
        router = _router(tmp_path, plan, state)
        resolution = router.resolve("analysis")
        assert resolution.options["keep_alive"] == "30m"

    def test_stale_binding_falls_back_to_config(self, tmp_path):
        """Plan compiled against different bindings must not rebind (§9)."""
        plan = _write_plan(tmp_path, home_a="ollama/other")
        state = FakeState(_installed("ollama/light", "ollama/other"))
        router = _router(tmp_path, plan, state)
        resolution = router.resolve("analysis")
        assert resolution.reason == "legacy_no_plan"
        # The legacy path returns the CONFIG binding byte-identical (REQ-001)
        # — raw, un-normalized.
        assert resolution.model == "ollama/light"

    def test_unknown_profile_returns_none(self, tmp_path):
        plan = _write_plan(tmp_path)
        state = FakeState(_installed("ollama/light"))
        router = _router(tmp_path, plan, state)
        assert router.resolve("speech") is None

    def test_step_kind_defaults_central(self, tmp_path):
        plan = _write_plan(tmp_path, accept_decision=[
            {"model": "ollama/heavy", "scope": "any", "gate": "pass"},
        ])
        state = FakeState(_installed("ollama/light", "ollama/heavy"),
                          resident=["ollama/heavy"])
        router = _router(tmp_path, plan, state)
        # analysis defaults to decision → accept list applies.
        assert router.resolve("analysis").reason == "resident_accept"
        # synthesis defaults to final → its (empty) final list applies.
        assert router.resolve("synthesis").reason == "home"


# ---------------------------------------------------------------------------
# TurnContext
# ---------------------------------------------------------------------------

class TestTurnContext:
    def test_begin_turn_records_loaded_models(self, tmp_path):
        plan = _write_plan(tmp_path, accept_decision=[
            {"model": "ollama/heavy", "scope": "any", "gate": "pass"},
        ])
        state = FakeState(_installed("ollama/light", "ollama/heavy"),
                          resident=["ollama/heavy"])
        router = _router(tmp_path, plan, state)
        begin_turn()
        try:
            turn = current_turn()
            assert turn is not None
            router.resolve("analysis")  # loads heavy into the turn
            assert turn.loaded == {normalize_model("ollama/heavy")}
        finally:
            end_turn()
        assert current_turn() is None

    def test_begin_turn_accepts_explicit_id(self):
        begin_turn("turn-42")
        try:
            assert current_turn().turn_id == "turn-42"
        finally:
            end_turn()

    def test_end_turn_runs_router_lifecycle_once(self, tmp_path):
        plan = _write_plan(tmp_path)
        state = FakeState(_installed("ollama/light", "ollama/heavy"))
        ended = []
        router = _router(tmp_path, plan, state, on_turn_end=ended.append)
        begin_turn()
        router.resolve("analysis")
        router.resolve("synthesis")

        end_turn()

        assert len(ended) == 1
        assert ended[0].loaded == {
            normalize_model("ollama/light"), normalize_model("ollama/heavy")
        }


# ---------------------------------------------------------------------------
# Plan validation (spec §9)
# ---------------------------------------------------------------------------

class TestPlanValidation:
    def test_unknown_schema_is_unusable(self, tmp_path):
        path = tmp_path / "plan.json"
        path.write_text(json.dumps({"schema": 99}), encoding="utf-8")
        assert load_plan(path) is None

    def test_missing_file_is_unusable(self, tmp_path):
        assert load_plan(tmp_path / "nope.json") is None

    def test_garbage_file_is_unusable_not_fatal(self, tmp_path):
        path = tmp_path / "plan.json"
        path.write_text("{not json", encoding="utf-8")
        assert load_plan(path) is None

    def test_stale_digest_drops_only_affected_entries(self, tmp_path):
        path = _write_plan(tmp_path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["fingerprint"]["digests"] = {
            "ollama/heavy": "d-old",   # changed → synthesis dropped
            "ollama/light": "d-light", # matches → analysis survives
        }
        path.write_text(json.dumps(raw), encoding="utf-8")

        installed = _installed("ollama/light", "ollama/heavy")
        installed[normalize_model("ollama/light")]["digest"] = "d-light"
        installed[normalize_model("ollama/heavy")]["digest"] = "d-new"

        plan = load_plan(path, installed=installed)
        assert "analysis" in plan.profiles
        assert "synthesis" not in plan.profiles
        assert any("digest changed" in w for w in plan.warnings)

    def test_uninstalled_home_drops_only_that_profile(self, tmp_path):
        path = _write_plan(tmp_path)
        plan = load_plan(path, installed=_installed("ollama/light"))
        assert "analysis" in plan.profiles
        assert "synthesis" not in plan.profiles

    def test_failed_gate_entries_never_load(self, tmp_path):
        path = _write_plan(tmp_path, accept_decision=[
            {"model": "ollama/heavy", "scope": "any", "gate": "fail"},
        ])
        plan = load_plan(path, installed=_installed("ollama/light", "ollama/heavy"))
        assert plan.profiles["analysis"].accept_resident["decision"] == ()

    def test_names_are_normalized_on_load(self, tmp_path):
        path = _write_plan(tmp_path, home_a="mistral")  # bare name
        plan = load_plan(path, installed=_installed("mistral"))
        assert plan.profiles["analysis"].home == "mistral:latest"


# ---------------------------------------------------------------------------
# Overrides (spec §10)
# ---------------------------------------------------------------------------

def _base_plan():
    # Plans store NORMALIZED ids (the loader strips the provider prefix and
    # defaults the tag) — mirror that here.
    return RoutingPlan(
        host_id="abc123",
        ctx={normalize_model("ollama/light"): 4096},
        resident_set=(normalize_model("ollama/light"),),
    )


class TestOverrides:
    def test_present_key_replaces(self):
        effective = apply_overrides(_base_plan(), {
            "ctx": {"ollama/light": 8192},
        })
        key = normalize_model("ollama/light")
        assert effective.plan.ctx[key] == 8192
        assert f"ctx.{key}" in effective.overridden_keys

    def test_resident_override_is_marked_and_preserves_image_accepts(self):
        model = normalize_model("ollama/heavy")
        plan = RoutingPlan(
            host_id="abc123",
            resident_set=(normalize_model("ollama/light"),),
            profiles={
                "analysis": ProfilePlan(
                    home=normalize_model("ollama/light"),
                    accept_resident_images={
                        "decision": (AcceptEntry(model=model, gate="pass"),),
                    },
                ),
            },
        )
        effective = apply_overrides(plan, {
            "resident_set": ["ollama/heavy"],
            "profiles": {"analysis": {"think": True}},
        })
        assert "resident_set" in effective.overridden_keys
        assert effective.plan.profiles["analysis"].accept_resident_images["decision"][0].model == model

    def test_null_removes(self):
        effective = apply_overrides(_base_plan(), {
            "ctx": {normalize_model("ollama/light"): None},
        })
        assert normalize_model("ollama/light") not in effective.plan.ctx

    def test_absent_keys_fall_through(self):
        effective = apply_overrides(_base_plan(), {"ctx": {}})
        assert effective.plan.ctx[normalize_model("ollama/light")] == 4096
        assert effective.overridden_keys == frozenset()

    def test_unknown_profile_is_ignored_with_warning(self):
        effective = apply_overrides(_base_plan(), {
            "profiles": {"made_up": {"home": "ollama/light:latest"}},
        })
        assert "made_up" not in effective.plan.profiles
        assert effective.overridden_keys == frozenset()

    def test_host_mismatch_ignores_everything(self):
        effective = apply_overrides(_base_plan(), {
            "host": "zzzzzz",
            "ctx": {"ollama/light": 1024},
        })
        assert effective.plan.ctx[normalize_model("ollama/light")] == 4096

    def test_uninstalled_model_is_ignored(self):
        effective = apply_overrides(
            _base_plan(),
            {"ctx": {"ollama/ghost": 4096}},
            installed=_installed("ollama/light"),
        )
        assert normalize_model("ollama/ghost") not in effective.plan.ctx

    def test_override_file_rereads_on_mtime_change(self, tmp_path):
        path = tmp_path / "routing_overrides.json"
        path.write_text(json.dumps({"ctx": {"m": 1}}), encoding="utf-8")
        overrides = OverrideFile(path)
        assert overrides.current() == {"ctx": {"m": 1}}

        time.sleep(0.02)
        path.write_text(json.dumps({"ctx": {"m": 2}}), encoding="utf-8")
        os.utime(path, (time.time() + 5, time.time() + 5))  # force mtime move
        assert overrides.current() == {"ctx": {"m": 2}}

    def test_missing_override_file_is_none(self, tmp_path):
        assert OverrideFile(tmp_path / "nope.json").current() is None


# ---------------------------------------------------------------------------
# Ingest firewall (REQ-005) + ChatAgent guard (TEST-012)
# ---------------------------------------------------------------------------

class TestIngestFirewall:
    def test_locked_profiles(self):
        assert ingest_profile("text") == "analysis"
        assert ingest_profile("image") == "vision_ingest"

    def test_anything_else_raises(self):
        for kind in ("chat", "vision", "synthesis", ""):
            with pytest.raises(ValueError):
                ingest_profile(kind)

    def test_call_defaults_pin_home_and_background(self):
        assert INGEST_CALL_DEFAULTS == {"force": "home", "priority": "background"}

    def test_text_metadata_extraction_uses_locked_analysis_route(self, monkeypatch):
        from src.ingestion import metadata_extractor

        calls = {}

        class FakeModel:
            def generate(self, _prompt):
                return '{"document_type": "note", "tags": []}'

        class FakeRouter:
            def __init__(self, _config):
                pass

            def _configured_route(self, profile):
                calls["configured_profile"] = profile
                return object()

            def _model(self, _route, **kwargs):
                calls["model_options"] = kwargs
                return FakeModel()

        monkeypatch.setattr(metadata_extractor, "ModelRouter", FakeRouter)
        extractor = metadata_extractor.MetadataExtractor(config=None)
        result = extractor.extract(
            "Some source text", "Notebook", "Section", "Page",
            structured_data={"source": "fixture"},
        )

        assert calls["configured_profile"] == "analysis"
        assert calls["model_options"] == {
            "profile": "analysis", "force": "home", "priority": "background",
        }
        assert result["document_type"] == "note"
        assert result["structured_data"] == {"source": "fixture"}

    def test_text_ingest_and_vision_paths_keep_distinct_profiles(self, monkeypatch):
        from src.config import AppConfig
        from src.ingestion import image_enrich, metadata_extractor
        from src.llm.llm_call import llm_call
        from src.llm.modality import LLMPermissionRequest
        from src.llm.model_router import ModelRouter

        class RecordingModel:
            def __init__(self, response):
                self.response = response
                self.calls = []

            def generate(self, prompt, system=None, **_kwargs):
                self.calls.append((prompt, system))
                return self.response

        text_model = RecordingModel('{"document_type": "note", "tags": []}')
        ingest_vision_model = RecordingModel("Ingest description")
        chat_vision_model = RecordingModel("Chat description")
        config = AppConfig(model_routes={
            "analysis": _route("text-home"),
            "vision_ingest": _route("ingest-vision"),
            "vision": _route("chat-vision"),
        })
        router = ModelRouter(config, fake_models={
            ("ollama", "text-home"): text_model,
            ("ollama", "ingest-vision"): ingest_vision_model,
            ("ollama", "chat-vision"): chat_vision_model,
        })
        monkeypatch.setattr(
            metadata_extractor, "ModelRouter", lambda _config: router,
        )

        metadata = metadata_extractor.MetadataExtractor(config=None).extract(
            "fixture text", "Notebook", "Section", "Page",
        )
        image_description = image_enrich.describe_image(
            b"fixture image",
            "Describe this image",
            options=image_enrich.ImageEnrichOptions(describe=True),
            model_router=router,
        )
        chat_description, _ = llm_call(
            LLMPermissionRequest(
                model_category="vision", vision=True, requested_tools=[],
            ),
            prompt="Describe this image",
            model_router=router,
        )

        assert metadata["document_type"] == "note"
        assert image_description == "Ingest description"
        assert chat_description == "Chat description"
        assert len(text_model.calls) == 1
        assert len(ingest_vision_model.calls) == 1
        assert len(chat_vision_model.calls) == 1

    def test_no_ingestion_module_hardcodes_a_profile(self):
        """src/ingestion may only request the two locked profiles."""
        allowed = {"analysis", "vision_ingest"}
        src = Path(__file__).resolve().parent.parent / "src" / "ingestion"
        offenders = []
        for path in src.rglob("*.py"):
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                if "model_category=" in stripped:
                    if not any(f'model_category="{p}"' in stripped for p in allowed):
                        offenders.append(f"{path.name}: {stripped}")
                if "ChatAgent(" in stripped:
                    offenders.append(f"{path.name}: {stripped}")
        assert offenders == [], f"ingest firewall violated: {offenders}"


class TestChatAgentStaticGuard:
    def test_chataagent_only_constructed_in_allowed_files(self):
        """D-003/TEST-012: no hardcoded ChatAgent outside the LLM layer."""
        allowed = {
            Path("src/llm/llmrequest.py"),
            Path("src/llm/model_router.py"),
        }
        src = Path(__file__).resolve().parent.parent / "src"

        def allowed_file(path: Path) -> bool:
            rel = path.relative_to(src.parent)
            if rel in allowed:
                return True
            return rel.parts[:3] == ("src", "llm", "model_routing")

        offenders = []
        for path in src.rglob("*.py"):
            if allowed_file(path):
                continue
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                if "ChatAgent(" in stripped:
                    offenders.append(f"{path.relative_to(src)}: {stripped}")
        assert offenders == [], f"hardcoded ChatAgent construction: {offenders}"


# ---------------------------------------------------------------------------
# Legacy equivalence through the facade (REQ-001)
# ---------------------------------------------------------------------------

class TestFacadeEquivalence:
    def _config(self):
        from src.config import AppConfig
        return AppConfig()

    def test_unwired_router_is_unchanged(self):
        from src.llm.model_router import ModelRouter, RoutedModel
        router = ModelRouter(self._config())
        route = router._configured_route("analysis")
        model = router._model(route)
        assert isinstance(model, RoutedModel)
        assert (model.provider, model.model) == (route.provider, route.model)

    def test_wired_router_without_plan_is_a_noop(self, tmp_path):
        from src.llm.model_router import ModelRouter
        router = ModelRouter(self._config())
        route = router._configured_route("analysis")
        state = FakeState(_installed("llama3.1"))
        router.set_optimal_router(OptimalModelRouter(
            self._config().model_routes, state=state,
            plan_path=tmp_path / "missing.json",
        ))
        model = router._model(route, profile="analysis")
        assert (model.provider, model.model) == (route.provider, route.model)

    def test_broken_optimal_router_degrades_to_legacy(self):
        from src.llm.model_router import ModelRouter

        class _Boom:
            def resolve(self, *a, **k):
                raise RuntimeError("router exploded")

        router = ModelRouter(self._config())
        router.set_optimal_router(_Boom())
        route = router._configured_route("analysis")
        model = router._model(route, profile="analysis")  # must not raise
        assert (model.provider, model.model) == (route.provider, route.model)

    def test_unique_profile_lookup(self):
        from src.llm.model_router import ModelRouter
        router = ModelRouter(self._config())
        route = router._configured_route("analysis")
        # The default config binds several profiles to llama3.1, but each
        # carries its own routing metadata (ProfileRouting), so equality
        # disambiguates: the analysis route matches analysis uniquely.
        assert router._unique_profile_name(route) == "analysis"
