"""Tests for quality gates and plan compilation (Phase 5, TASK-042/043).

What is pinned here is the ACCEPT/REJECT machinery of the system: the
cost test (why a hot slow model serves short steps but not long ones),
the tier ladder, the vision firewall, lend scopes, gate verdicts, and
the plan shape of spec §9.
"""

from __future__ import annotations

import json

import pytest

from src.llm.model_routing.ollama_state import normalize_model
from src.llm.model_routing.profiler.bench import FootprintPoint, ModelBench
from src.llm.model_routing.profiler.compile import (
    ProfileBinding,
    apply_compile_overrides,
    build_accept_lists,
    compile_plan,
    cost_margin,
    derive_prewarm,
)
from src.llm.model_routing.profiler.gates import (
    agreement_gate,
    gate_for,
    load_replay_prompts,
)


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------

class TestAgreementGate:
    def _ask(self, replies):
        def ask(model, prompt):
            return replies[model](prompt)
        return ask

    def test_full_agreement_passes(self):
        ask = self._ask({
            "home": lambda p: '{"intent": "statement"}',
            "cand": lambda p: '{"intent": "statement"}',
        })
        result = agreement_gate(
            ask, profile="analysis", candidate="cand", home="home",
            prompts=["a", "b", "c"],
        )
        assert result.verdict == "pass"
        assert result.agreement == 1.0

    def test_one_disagreement_below_95_on_three_fails(self):
        ask = self._ask({
            "home": lambda p: '{"intent": "statement"}',
            "cand": lambda p: '{"intent": "question"}' if p == "b" else '{"intent": "statement"}',
        })
        result = agreement_gate(
            ask, profile="analysis", candidate="cand", home="home",
            prompts=["a", "b", "c"],
        )
        assert result.verdict == "fail"

    def test_unparseable_candidate_counts_as_disagreement(self):
        ask = self._ask({
            "home": lambda p: '{"intent": "statement"}',
            "cand": lambda p: "no json here",
        })
        result = agreement_gate(
            ask, profile="analysis", candidate="cand", home="home", prompts=["a"],
        )
        assert result.verdict == "fail"
        assert result.agreement == 0.0

    def test_no_prompts_is_none(self):
        result = agreement_gate(
            lambda m, p: "", profile="analysis", candidate="cand", home="home",
            prompts=[],
        )
        assert result.verdict == "none"
        assert "CORA_TRACE_PROMPTS" in result.detail

    def test_crash_is_fail_not_exception(self):
        def ask(model, prompt):
            raise RuntimeError("boom")
        result = agreement_gate(
            ask, profile="analysis", candidate="cand", home="home", prompts=["a"],
        )
        assert result.verdict == "fail"


class TestGateFor:
    def test_tool_profile_without_golden_cases_is_none(self):
        result = gate_for(
            "synthesis", "cand", "home", uses_tools=True,
        )
        assert result.verdict == "none"
        assert "golden" in result.detail

    def test_analysis_without_ask_is_none(self):
        result = gate_for("analysis", "cand", "home", uses_tools=False, ask=None)
        assert result.verdict == "none"


class TestReplayLoading:
    def test_reads_optin_bodies_and_combines_system(self, tmp_path):
        trace = tmp_path / "t.jsonl"
        import json
        trace.write_text("\n".join(json.dumps(r) for r in [
            {"label": "analysis", "prompt": "p1", "system": "rules"},
            {"label": "analysis", "prompt_chars": 10},          # no body
            {"label": "synthesis", "prompt": "other"},          # filtered below
        ]), encoding="utf-8")
        prompts = load_replay_prompts(trace, label="analysis")
        assert prompts == ["rules\n\np1"]

    def test_missing_file_is_empty(self, tmp_path):
        assert load_replay_prompts(tmp_path / "nope.jsonl") == []


# ---------------------------------------------------------------------------
# Cost test
# ---------------------------------------------------------------------------

def _bench(model, *, load=9.0, prefill=2000.0, decode=20.0):
    return ModelBench(model=model, ctx=8192, load_s=load, prefill_tps=prefill,
                      decode_tps=decode, size_mb=5000, size_vram_mb=5000)


class TestCostTest:
    def test_fast_resident_beats_a_cold_swap(self):
        verdict = cost_margin(
            _bench("cand"), _bench("home"),
            prefill_tokens=1500, out_tokens=60,
        )
        assert verdict is not None
        accept, margin = verdict
        assert accept is True
        # swap = 9s load + 0.75s prefill + 3s decode; resident = 3.75s.
        assert margin == pytest.approx(9.0, abs=0.01)

    def test_slow_resident_loses_for_long_final(self):
        """The spec's reasoning_strong case: ~8 tok/s decode makes 500
        output tokens more expensive than a 25s swap."""
        slow = ModelBench(model="cand", ctx=8192, load_s=0.0, prefill_tps=2000.0,
                          decode_tps=8.0, size_mb=9000, size_vram_mb=9000)
        home = ModelBench(model="home", ctx=8192, load_s=25.0, prefill_tps=3000.0,
                          decode_tps=40.0, size_mb=5000, size_vram_mb=5000)
        verdict = cost_margin(slow, home, prefill_tokens=3000, out_tokens=500)
        assert verdict is not None
        accept, _ = verdict
        assert accept is False

    def test_unmeasured_speeds_prove_nothing(self):
        unmeasured = ModelBench(model="cand", ctx=8192, load_s=1.0,
                                prefill_tps=0.0, decode_tps=0.0,
                                size_mb=1, size_vram_mb=1)
        assert cost_margin(unmeasured, _bench("home"),
                           prefill_tokens=100, out_tokens=10) is None


# ---------------------------------------------------------------------------
# Accept lists
# ---------------------------------------------------------------------------

def _bindings_and_homes():
    bindings = {
        "analysis": ProfileBinding(
            name="analysis", model="m-a", think=False, expected_out={"decision": 60},
            lend="any",
        ),
        "synthesis": ProfileBinding(
            name="synthesis", model="m-s", expected_out={"decision": 150, "final": 500},
            lend="any", uses_tools=True,
        ),
        "reasoning_strong": ProfileBinding(
            name="reasoning_strong", model="m-r", expected_out={"decision": 200, "final": 800},
            lend="same_turn_decision", release="after_turn", uses_tools=True,
        ),
        "vision_ingest": ProfileBinding(
            name="vision_ingest", model="m-vi", lend="never", needs_vision=True,
            max_seconds_per_item=12.0,   # matches ROUTING_DEFAULTS
        ),
    }
    homes = {name: b.model for name, b in bindings.items()}
    return bindings, homes


def _common(resident_ctx, benches, floors, gates, caps):
    bindings, homes = _bindings_and_homes()
    return bindings, homes, dict(
        bindings=bindings, homes=homes, resident_ctx=resident_ctx,
        benches=benches, floors=floors, gates=gates, caps=caps,
    )


class TestAcceptLists:
    def test_image_vision_requirement_is_conditional(self):
        caps = {"m-a": {"tools": False, "vision": False, "thinking": True},
                "m-s": {"tools": True, "vision": False, "thinking": True}}
        benches = {"m-a": _bench("m-a"), "m-s": _bench("m-s")}
        _, _, kwargs = _common(
            {"m-a": 8192, "m-s": 8192}, benches,
            {"m-a": 4096, "m-s": 4096}, {}, caps,
        )
        ordinary = build_accept_lists(**kwargs)
        with_images, rejects = build_accept_lists(
            **kwargs, images=True, with_rejections=True,
        )
        assert ordinary["analysis"]["decision"]
        assert with_images["analysis"]["decision"] == []
        assert any("[decision]" in reason and "no vision" in reason
                   for reason in rejects)

    def test_tier_ladder_direction(self):
        """m-s (rank 2) may serve analysis DECISION steps; m-a (rank 1)
        may never serve synthesis steps."""
        caps = {"m-a": {"tools": False, "vision": False, "thinking": True},
                "m-s": {"tools": True, "vision": False, "thinking": True}}
        benches = {"m-a": _bench("m-a"), "m-s": _bench("m-s")}
        _, _, kwargs = _common(
            {"m-a": 8192, "m-s": 8192}, benches,
            {"m-a": 4096, "m-s": 4096}, {}, caps,
        )
        lists = build_accept_lists(**kwargs)
        analysis_accepts = {e["model"] for e in lists["analysis"]["decision"]}
        assert "m-s" in analysis_accepts
        synthesis_accepts = {e["model"] for e in lists["synthesis"]["decision"]}
        assert "m-a" not in synthesis_accepts

    def test_eligibility_tracks_profiles_not_model_names(self, tmp_path):
        bindings, homes = _bindings_and_homes()
        renamed = {
            "analysis": "cpu-host",
            "synthesis": "amd-gpu",
            "reasoning_strong": "intel-igpu",
            "vision_ingest": "apple-neural",
        }
        bindings = {
            name: ProfileBinding(**{
                **binding.__dict__, "model": renamed[name],
            })
            for name, binding in bindings.items()
        }
        homes = renamed.copy()
        model_ids = set(renamed.values())
        lists = build_accept_lists(
            bindings=bindings,
            homes=homes,
            resident_ctx={model: 8192 for model in model_ids},
            benches={model: _bench(model) for model in model_ids},
            floors={model: 4096 for model in model_ids},
            gates={},
            caps={model: {"tools": True, "vision": False, "thinking": True}
                  for model in model_ids},
        )

        analysis_decisions = {
            entry["model"] for entry in lists["analysis"]["decision"]
        }
        assert analysis_decisions == {"amd-gpu", "intel-igpu"}
        assert all(
            entry["model"] != "apple-neural"
            for entries in lists["vision_ingest"].values()
            for entry in entries
        )

        plan = compile_plan(
            host={"id": "renamed-bindings"},
            bindings=bindings,
            homes=homes,
            resident_ctx={model: 8192 for model in renamed.values()},
            benches={model: _bench(model) for model in renamed.values()},
            floors={model: 4096 for model in renamed.values()},
            accept_lists=lists,
            digests={model: "" for model in renamed.values()},
            profiles_hash="renamed-bindings",
            verified_resident_set=renamed.values(),
        )
        plan_path = tmp_path / "renamed-plan.json"
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        installed = {
            normalize_model(model): {"digest": ""}
            for model in renamed.values()
        }
        from src.llm.model_routing.plan import load_plan

        loaded = load_plan(plan_path, installed=installed)

        assert loaded is not None
        assert loaded.profiles["analysis"].home == normalize_model("cpu-host")
        assert loaded.profiles["synthesis"].home == normalize_model("amd-gpu")
        assert {
            entry.model
            for entry in loaded.profiles["analysis"].accept_resident["decision"]
        } == {normalize_model("amd-gpu"), normalize_model("intel-igpu")}

    def test_gate_none_serves_decision_only(self):
        """An ungated candidate (rank-3 reasoning) may serve a synthesis
        DECISION step but never a FINAL one (spec §8.5)."""
        bindings = {
            "synthesis": ProfileBinding(
                name="synthesis", model="m-s",
                expected_out={"decision": 150, "final": 500},
                lend="any", uses_tools=True,
            ),
            "reasoning": ProfileBinding(
                name="reasoning", model="m-r",
                expected_out={"decision": 200, "final": 600},
                lend="any", uses_tools=True,
            ),
        }
        caps = {"m-s": {"tools": True}, "m-r": {"tools": True}}
        benches = {"m-s": _bench("m-s"), "m-r": _bench("m-r")}
        lists = build_accept_lists(
            bindings=bindings,
            homes={"synthesis": "m-s", "reasoning": "m-r"},
            resident_ctx={"m-r": 8192},
            benches=benches, floors={"m-r": 4096},
            gates={}, caps=caps,
        )
        decision = lists["synthesis"]["decision"]
        assert decision and decision[0] == {
            "model": "m-r", "scope": "any",
            "margin_s": decision[0]["margin_s"], "gate": "none",
        }
        assert lists["synthesis"]["final"] == []

    def test_failed_gate_excludes(self):
        from src.llm.model_routing.profiler.gates import GateResult
        bindings = {
            "synthesis": ProfileBinding(
                name="synthesis", model="m-s",
                expected_out={"decision": 150, "final": 500},
                lend="any", uses_tools=True,
            ),
            "reasoning": ProfileBinding(
                name="reasoning", model="m-r",
                expected_out={"decision": 200, "final": 600},
                lend="any", uses_tools=True,
            ),
        }
        caps = {"m-s": {"tools": True}, "m-r": {"tools": True}}
        benches = {"m-s": _bench("m-s"), "m-r": _bench("m-r")}
        failed = GateResult(profile="synthesis", candidate="m-r", verdict="fail")
        lists = build_accept_lists(
            bindings=bindings,
            homes={"synthesis": "m-s", "reasoning": "m-r"},
            resident_ctx={"m-r": 8192},
            benches=benches, floors={"m-r": 4096},
            gates={("synthesis", "m-r"): failed}, caps=caps,
        )
        assert lists["synthesis"]["decision"] == []

    def test_think_off_requires_the_toggle(self):
        caps = {"m-s": {"tools": True, "thinking": False}}
        benches = {"m-a": _bench("m-a"), "m-s": _bench("m-s")}
        _, _, kwargs = _common(
            {"m-s": 8192}, benches, {"m-s": 4096}, {}, caps,
        )
        accepted = {e["model"] for e in build_accept_lists(**kwargs)["analysis"]["decision"]}
        assert "m-s" not in accepted  # analysis.think=False excludes it

    def test_vision_firewall_is_absolute(self):
        caps = {"m-vi": {"vision": True}}
        benches = {"m-a": _bench("m-a"), "m-vi": _bench("m-vi")}
        bindings, homes = _bindings_and_homes()
        from src.llm.model_routing.profiler.compile import build_accept_lists as bal
        lists = bal(
            bindings=bindings, homes=homes,
            resident_ctx={"m-a": 8192, "m-vi": 8192},
            benches=benches, floors={"m-a": 4096, "m-vi": 4096},
            gates={}, caps=caps,
            steps=("decision", "final"),
        )
        # vision_ingest home is never lent to anyone (lend never + firewall),
        # and no text model ever serves a vision profile.
        for profile, kinds in lists.items():
            for entries in kinds.values():
                assert all(e["model"] != "m-vi" or profile == "vision_ingest"
                           for e in entries)
        assert lists["vision_ingest"]["decision"] == []
        assert lists["vision_ingest"]["final"] == []

    def test_best_margin_sorts_first(self):
        caps = {"m-s": {"tools": True, "thinking": True}}
        fast = ModelBench(model="m-s", ctx=8192, load_s=0.0, prefill_tps=9000.0,
                          decode_tps=90.0, size_mb=100, size_vram_mb=100)
        bindings, homes = _bindings_and_homes()
        lists = build_accept_lists(
            bindings=bindings,
            homes=homes,
            resident_ctx={"m-s": 8192},
            benches={"m-a": _bench("m-a"), "m-s": fast},
            floors={"m-s": 4096}, gates={}, caps=caps,
        )
        entries = lists["analysis"]["decision"]
        assert entries[0]["model"] == "m-s"
        assert entries[0]["margin_s"] > 0


# ---------------------------------------------------------------------------
# Plan compilation
# ---------------------------------------------------------------------------

class TestCompilePlan:
    def _plan(self):
        bindings, homes = _bindings_and_homes()
        benches = {"m-a": _bench("m-a"), "m-s": _bench("m-s")}
        return compile_plan(
            host={"id": "abc", "url": "http://h", "vram_budget_mb": 12000,
                  "budget_source": "flag"},
            bindings=bindings, homes=homes,
            resident_ctx={"m-a": 8192, "m-s": 8192},
            benches=benches,
            floors={}, accept_lists={"analysis": {"decision": [], "final": []}},
            digests={"m-a": "d1"}, profiles_hash="h1",
            warnings=[],
        )

    def test_shape_matches_spec_section_9(self):
        plan = self._plan()
        for key in ("_generated", "schema", "generated_at", "host",
                    "fingerprint", "ctx", "resident_set", "profiles",
                    "prewarm", "stats", "warnings"):
            assert key in plan
        assert plan["schema"] == 1
        # Model ids are compiled canonical (loader normalizes on read).
        assert plan["ctx"] == {normalize_model("m-a"): 8192,
                               normalize_model("m-s"): 8192}
        assert plan["profiles"]["analysis"]["home"] == normalize_model("m-a")
        assert plan["profiles"]["reasoning_strong"]["release"] == "after_turn"
        assert plan["stats"][normalize_model("m-a")]["load_s"] == 9.0

    def test_compile_preserves_context_specific_vram_footprints(self):
        bindings, homes = _bindings_and_homes()
        plan = compile_plan(
            host={}, bindings=bindings, homes=homes,
            resident_ctx={"m-a": 8192}, benches={"m-a": _bench("m-a")},
            floors={}, accept_lists={}, digests={}, profiles_hash="",
            footprints={"m-a": (
                FootprintPoint(ctx=4096, size_mb=3500, size_vram_mb=3200),
                FootprintPoint(ctx=16384, size_mb=6000, size_vram_mb=5700),
            )},
        )

        assert plan["stats"][normalize_model("m-a")]["size_by_ctx"] == {
            "4096": 3200,
            "16384": 5700,
        }

    def test_compile_preserves_verified_residency_separately(self):
        bindings, homes = _bindings_and_homes()
        plan = compile_plan(
            host={}, bindings=bindings, homes=homes,
            resident_ctx={"m-a": 8192}, benches={"m-a": _bench("m-a")},
            floors={}, accept_lists={}, digests={}, profiles_hash="",
            verified_resident_set=["m-a"],
        )
        assert plan["verified_resident_set"] == [normalize_model("m-a")]
        applied = apply_compile_overrides(plan, {"resident_set": ["m-s"]})
        assert applied["resident_set"] == [normalize_model("m-s")]
        assert applied["verified_resident_set"] == [normalize_model("m-a")]

    def test_prewarm_derivation(self):
        hooks = derive_prewarm({"analysis": "m-a", "synthesis": "m-s",
                                "reasoning_strong": "m-r"})
        assert hooks["after:turn"] == "m-a"
        assert hooks["after:analysis"] == "m-s"
        assert hooks["after:reasoning_strong"] == "m-s"

    def test_prewarm_skips_analysis_home_when_workhorse_is_accepted(self):
        hooks = derive_prewarm(
            {"analysis": "m-a", "synthesis": "m-s"},
            accept_lists={"analysis": {"decision": [{"model": "m-s"}]}},
            resident_models={"m-s"},
        )
        assert "after:synthesis" not in hooks

    def test_vision_budget_warning_without_rebinding(self):
        bindings, homes = _bindings_and_homes()
        over_budget = ModelBench(model="m-vi", ctx=4096, load_s=5.0,
                                 prefill_tps=100.0, decode_tps=10.0,
                                 size_mb=4000, size_vram_mb=4000,
                                 sec_per_image=30.0)
        plan = compile_plan(
            host={}, bindings=bindings, homes=homes,
            resident_ctx={}, benches={"m-vi": over_budget},
            floors={}, accept_lists={}, digests={}, profiles_hash="",
        )
        assert any("30.0s/image" in w and "not rebound" in w for w in plan["warnings"])
        assert plan["profiles"]["vision_ingest"]["home"] == normalize_model("m-vi")  # unchanged

    def test_compile_overrides_are_hard_constraints(self):
        plan = self._plan()
        merged = apply_compile_overrides(plan, {
            "ctx": {"m-a": 4096},
            "resident_set": ["m-a"],
            "profiles": {"analysis": {"home": "m-s"}},
        })
        # Override input is normalized the same way the plan was compiled.
        assert merged["ctx"][normalize_model("m-a")] == 4096
        assert merged["resident_set"] == [normalize_model("m-a")]
        assert merged["profiles"]["analysis"]["home"] == normalize_model("m-s")
        assert any("override constraints" in w for w in merged["warnings"])
