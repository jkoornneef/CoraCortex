"""Tests for the fit search (plan Phase 5, TASK-041).

The generality scenarios the user required, pinned here:

* generous host → interactive pair co-resides (spec candidate 0);
* 8 GB-class host → pair cannot fit → analysis-only + warnings
  (correct degradation, not failure);
* no vendor tool present (AMD/Apple/Intel/CPU) → empirical budget path;
* the candidate-set ORDER follows the spec: the pair is protected before
  vision_ingest residency is considered.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.llm.model_routing.ollama_state import normalize_model
from src.llm.model_routing.profiler import fit as fit_mod
from src.llm.model_routing.profiler.bench import bench_footprint
from src.llm.model_routing.profiler.fit import (
    Budget,
    FloorInfo,
    context_floors,
    detect_budget,
    fit_set,
    interpolate_max_ctx,
    probe_budget_empirically,
    search,
    verify_residency,
)

_MB = 1024 * 1024


class FakeFitState:
    """Footprint = weights + kv_per_1k × ctx/1024; LRU eviction on budget."""

    def __init__(self, specs, *, budget_mb=None, fail_models=()):
        self._specs = {normalize_model(k): v for k, v in specs.items()}
        self._budget = budget_mb
        self._fail = {normalize_model(m) for m in fail_models}
        self._order: list[str] = []          # load order (LRU: oldest first)
        self._loaded: dict[str, int] = {}    # model -> ctx

    def _size(self, model, ctx):
        spec = self._specs[model]
        return spec["weights"] + spec["kv_per_1k"] * (ctx / 1024)

    def _evict_if_needed(self):
        if self._budget is None:
            return
        while sum(self._size(m, c) for m, c in self._loaded.items()) > self._budget and self._order:
            victim = self._order.pop(0)
            self._loaded.pop(victim, None)

    def generate(self, model, prompt, *, ctx=None, keep_alive=None, images=None):
        canonical = normalize_model(model)
        if canonical in self._fail:
            return None
        ctx = int(ctx or 4096)
        self._loaded[canonical] = ctx
        if canonical in self._order:
            self._order.remove(canonical)
        self._order.append(canonical)
        self._evict_if_needed()
        if canonical not in self._loaded:
            return {"load_duration": int(5 * 1e9)}   # ran, then was evicted
        return {"load_duration": int(2 * 1e9), "eval_count": 5,
                "eval_duration": int(1 * 1e9)}

    def load(self, model, *, ctx=None, keep_alive=None, think=None):
        return self.generate(model, "", ctx=ctx, keep_alive=keep_alive)

    def unload(self, model):
        canonical = normalize_model(model)
        self._loaded.pop(canonical, None)
        if canonical in self._order:
            self._order.remove(canonical)
        return True

    def snapshot(self):
        return {
            m: {"name": m, "size": int(self._size(m, c) * _MB),
                "size_vram": int(self._size(m, c) * _MB),
                "digest": "", "expires_at": "", "context_length": c}
            for m, c in self._loaded.items()
        }


# The two models of the running example — sizes are generic; nothing
# here names a real model beyond the fake's keys.
PAIR = {
    normalize_model("fake/analysis"): {"weights": 3000, "kv_per_1k": 200},
    normalize_model("fake/synthesis"): {"weights": 4000, "kv_per_1k": 250},
    normalize_model("fake/vision_ing"): {"weights": 2500, "kv_per_1k": 300},
}


def _points(models, floor_ctx=4096, high_ctx=16384):
    state = FakeFitState(PAIR)
    points = {}
    for model in models:
        canonical = normalize_model(model)
        low = bench_footprint(state, canonical, floor_ctx)
        high = bench_footprint(state, canonical, high_ctx)
        state.unload(canonical)
        points[canonical] = (low, high)
    return points


def _floors(models, tokens=4096):
    return {normalize_model(m): FloorInfo(tokens=tokens, used_default=True)
            for m in models}


class TestInterpolation:
    def test_linear_growth(self):
        class P:
            def __init__(self, ctx, mb):
                self.ctx, self.size_mb = ctx, mb
        # 12288 ctx costs 1000 MB more → 500 MB buys 6144 ctx.
        assert interpolate_max_ctx(P(4096, 3000), P(16384, 4000), 3500) == 10240

    def test_zero_slope_capped_generously(self):
        class P:
            def __init__(self, ctx, mb):
                self.ctx, self.size_mb = ctx, mb
        grown = interpolate_max_ctx(P(4096, 5000), P(16384, 5000), 5001)
        assert grown == 16384 * 4

    def test_no_budget_below_floor_point(self):
        class P:
            def __init__(self, ctx, mb):
                self.ctx, self.size_mb = ctx, mb
        assert interpolate_max_ctx(P(4096, 3000), P(16384, 4000), 2900) == 4096


class TestFloors:
    def test_default_when_no_logs(self):
        # §17.2: per-profile defaults replace the one global 4096.
        floors = context_floors({"m:latest": ["analysis"]})
        assert floors["m:latest"] == FloorInfo(tokens=6144, used_default=True)

    def test_model_takes_highest_floor_among_profiles(self):
        floors = context_floors({"m:latest": ["analysis", "reasoning"]})
        assert floors["m:latest"].tokens == 16384   # reasoning's default wins

    def test_p95_from_trace_file(self, tmp_path):
        trace = tmp_path / "traces.jsonl"
        records = [{"label": "analysis", "prompt_chars": 4000}] * 9
        records.append({"label": "analysis", "prompt_chars": 40000})  # outlier
        trace.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
        floors = context_floors({"m:latest": ["analysis"]}, trace_path=trace)
        info = floors["m:latest"]
        assert info.used_default is False
        # p95 (of10 sorted) = 40000 → 10000 tokens + margin.
        assert info.tokens == 11264
        assert info.hard_floor == 11264

    def test_prompt_token_counts_are_preferred(self, tmp_path):
        trace = tmp_path / "token-traces.jsonl"
        records = [{"label": "analysis", "prompt_tokens": 7000,
                    "prompt_chars": 100}] * 10
        trace.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
        info = context_floors({"m:latest": ["analysis"]}, trace_path=trace)["m:latest"]
        assert info.tokens == 8192


class TestBudgetLadder:
    def test_embedding_overhead_is_removed_from_usable_budget(self):
        budget = Budget(total_mb=12000, headroom_mb=1000, source="flag",
                        baseline_mb=800, embedding_mb=300)
        assert budget.usable_mb == 10900

    def test_flag_wins(self, monkeypatch):
        monkeypatch.setattr(fit_mod, "nvidia_total_mb", lambda: (999, "x"))
        budget = detect_budget("http://localhost:11434", vram_mb=8000)
        assert (budget.total_mb, budget.source) == (8000, "flag")

    def test_nvidia_when_local_and_present(self, monkeypatch):
        monkeypatch.setattr(fit_mod, "nvidia_total_mb", lambda: (12288, "Some GPU"))
        budget = detect_budget("http://localhost:11434")
        assert (budget.total_mb, budget.source, budget.gpu) == (12288, "nvidia-smi", "Some GPU")

    def test_nvidia_probes_can_run_without_name_errors(self, monkeypatch):
        monkeypatch.setattr(fit_mod.shutil, "which", lambda _: "nvidia-smi.exe")

        def run(args, **kwargs):
            if "memory.total" in args[1]:
                return SimpleNamespace(returncode=0, stdout="NVIDIA Test, 12288\n")
            return SimpleNamespace(returncode=0, stdout="1536\n")

        monkeypatch.setattr(fit_mod.subprocess, "run", run)
        assert fit_mod.nvidia_total_mb() == (12288, "NVIDIA Test")
        assert fit_mod.nvidia_used_mb() == 1536

    def test_vendor_less_host_gets_empirical_without_nvidia_probe(self, monkeypatch):
        def explode():
            raise AssertionError("nvidia-smi must not be consulted for LAN/other hosts")
        monkeypatch.setattr(fit_mod, "nvidia_total_mb", explode)
        budget = detect_budget("http://gpu-box.lan:11434")
        assert budget.source == "empirical"

    def test_local_but_no_nvidia_tool(self, monkeypatch):
        monkeypatch.setattr(fit_mod, "nvidia_total_mb", lambda: None)
        budget = detect_budget("http://127.0.0.1:11434")
        assert budget.source == "empirical"

    def test_percent_cap_limits_usable(self):
        # Desktop consumers (DWM, browsers, monitors) keep a slice: the
        # sum-of-sizes budget may not use 100% of the card.
        budget = detect_budget("http://localhost:11434", vram_mb=12288,
                               headroom_mb=1024, vram_percent=80)
        assert budget.usable_mb == 12288 * 80 // 100  # 9830 < 11264

    def test_headroom_wins_when_larger(self):
        # The cap only ever TIGHTENS: headroom of 4000 beats 80% of 4096.
        budget = detect_budget("http://localhost:11434", vram_mb=4096,
                               headroom_mb=4000, vram_percent=80)
        assert budget.usable_mb == 96

    def test_percent_100_disables_the_cap(self):
        budget = detect_budget("http://localhost:11434", vram_mb=12288,
                               headroom_mb=1024, vram_percent=100)
        assert budget.usable_mb == 12288 - 1024

    def test_percent_none_means_headroom_only(self):
        budget = detect_budget("http://localhost:11434", vram_mb=12288,
                               headroom_mb=1024, vram_percent=None)
        assert budget.usable_mb == 12288 - 1024

    def test_measured_baseline_replaces_assumed_headroom(self):
        budget = detect_budget("http://localhost:11434", vram_mb=12288,
                               headroom_mb=1024, vram_percent=100,
                               baseline_mb=1258)
        assert budget.reserve_mb == 1258
        assert budget.usable_mb == 12288 - 1258

    def test_empirical_rung_never_double_counts_percent(self):
        # The eviction boundary was measured WITH the desktop competing;
        # a percent cap on top would punish the honest rung twice.
        state = FakeFitState(PAIR, budget_mb=7500)
        budget = probe_budget_empirically(
            state, list(PAIR), floor_ctx=1024, headroom_mb=0,
            vram_percent=80,
        )
        assert budget.percent is None
        assert budget.total_mb == 3000 + 4000 + int(200 * 1.0) + int(250 * 1.0)


class TestEmpiricalProbe:
    def test_stops_at_eviction_and_reports_kept_sum(self):
        # analysis 3000 + synthesis 4000 = 7000 fits; vision_ing 2500 tips it.
        state = FakeFitState(PAIR, budget_mb=7500)
        budget = probe_budget_empirically(
            state, list(PAIR), floor_ctx=1024, headroom_mb=0,
        )
        assert budget.source == "empirical"
        assert budget.total_mb == 3000 + 4000 + int(200 * 1.0) + int(250 * 1.0)


class TestFitSet:
    def test_pair_fits_with_shared_growth(self):
        models = [normalize_model("fake/analysis"), normalize_model("fake/synthesis")]
        points = _points(models)
        fits, warnings = fit_set(
            FakeFitState(PAIR), models, _floors(models), 11000,
            points=points,
        )
        assert fits is not None
        assert all(f.ctx >= 4096 for f in fits.values())
        predicted = sum(f.size_mb for f in fits.values())
        assert predicted <= 11000 + 1  # rounding slack

    def test_pair_too_big_is_none_with_warning(self):
        models = [normalize_model("fake/analysis"), normalize_model("fake/synthesis")]
        points = _points(models)
        fits, warnings = fit_set(
            FakeFitState(PAIR), models, _floors(models), 6000,  # weights alone = 7000
            points=points,
        )
        assert fits is None
        assert any("does not fit" in w for w in warnings)


class TestSearch:
    def _run(self, budget_mb):
        analysis = normalize_model("fake/analysis")
        synthesis = normalize_model("fake/synthesis")
        vision = normalize_model("fake/vision_ing")
        models = [analysis, synthesis, vision]
        return search(
            FakeFitState(PAIR),
            analysis=analysis, synthesis=synthesis, vision_ingest=vision,
            floors=_floors(models),
            budget=Budget(total_mb=budget_mb, headroom_mb=0, source="empirical"),
            points=_points(models),
        )

    def test_generous_host_prefers_the_pair(self):
        """Spec order: candidate 0 is the pair — vision_ingest is a bonus
        that is only considered when the PAIR cannot fit alone... never at
        the pair's expense."""
        result = self._run(20000)
        assert result.candidate_index == 0
        assert normalize_model("fake/vision_ing") not in result.resident
        assert len(result.resident) == 2
        assert all(ctx == 4096 for ctx in result.ctx.values())

    def test_eight_gb_class_host_degrades_to_analysis_only(self):
        # analysis 3000 + synthesis 4000 = 7000 at floors > 6000 budget.
        result = self._run(6000)
        assert result.candidate_index == 2
        assert result.resident == (normalize_model("fake/analysis"),)

    def test_eight_gb_fallback_warns_and_compiles_a_valid_swapping_plan(self, tmp_path):
        from src.llm.model_routing.cli import report_fit_advisor
        from src.llm.model_routing.plan import load_plan
        from src.llm.model_routing.profiler.compile import compile_plan
        from src.llm.model_routing.simulator import FakeOllama

        result = self._run(6000)
        analysis = normalize_model("fake/analysis")
        synthesis = normalize_model("fake/synthesis")
        messages = []
        report_fit_advisor(result, result.budget, report=messages.append)

        def bench(model, size_mb):
            return SimpleNamespace(
                ctx=4096, load_s=1.0, prefill_tps=10.0, decode_tps=5.0,
                size_mb=size_mb, size_vram_mb=size_mb, sec_per_image=None,
            )

        plan = compile_plan(
            host={"id": "offline", "vram_budget_mb": 6000,
                  "vram_reserve_mb": 0, "vram_percent_cap": 100},
            bindings={
                "analysis": SimpleNamespace(
                    model=analysis, think=None, release=None,
                    max_seconds_per_item=None,
                ),
                "synthesis": SimpleNamespace(
                    model=synthesis, think=None, release=None,
                    max_seconds_per_item=None,
                ),
            },
            homes={"analysis": analysis, "synthesis": synthesis},
            resident_ctx=result.ctx,
            benches={analysis: bench(analysis, 3000), synthesis: bench(synthesis, 4000)},
            floors={analysis: 4096, synthesis: 4096},
            accept_lists={}, digests={analysis: "", synthesis: ""},
            profiles_hash="offline",
            warnings=list(result.warnings),
            verified_resident_set=result.resident,
        )

        plan_path = tmp_path / "plan.json"
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        loaded = load_plan(
            plan_path,
            installed={analysis: {"digest": ""}, synthesis: {"digest": ""}},
        )

        assert any("no multi-model set verified" in message for message in messages)
        assert loaded is not None
        assert loaded.resident_set == (analysis,)
        assert loaded.verified_resident_set == (analysis,)
        assert any(synthesis in warning and "needs" in warning
               for warning in plan["warnings"])

        host = FakeOllama.from_plan(plan)
        assert host.load(analysis, ctx=4096)
        assert host.load(synthesis, ctx=4096)
        assert not host.is_loaded(analysis)

    @pytest.mark.parametrize(
        "base_url",
        [
            "http://cpu-host.lan:11434",
            "http://integrated-gpu.lan:11434",
            "http://amd-host.lan:11434",
        ],
        ids=["cpu", "igpu", "amd"],
    )
    def test_vendorless_partial_offload_composes_into_valid_plan(
        self, base_url, monkeypatch, tmp_path,
    ):
        from src.llm.model_routing.plan import load_plan
        from src.llm.model_routing.profiler.compile import compile_plan
        from src.llm.model_routing.simulator import FakeOllama

        monkeypatch.setattr(
            fit_mod, "nvidia_total_mb",
            lambda: pytest.fail("vendor-less budget detection must not probe NVIDIA"),
        )
        detected = detect_budget(base_url)
        assert detected.source == "empirical"

        analysis = normalize_model("fake/analysis")
        synthesis = normalize_model("fake/synthesis")
        vision = normalize_model("fake/vision_ing")
        models = [analysis, synthesis, vision]

        class PartialOffloadState(FakeFitState):
            def snapshot(self):
                snapshot = super().snapshot()
                for entry in snapshot.values():
                    entry["size_vram"] //= 2
                return snapshot

        state = PartialOffloadState(PAIR, budget_mb=9500)
        budget = probe_budget_empirically(
            state, models, floor_ctx=1024, headroom_mb=0,
        )
        floors = {model: FloorInfo(1024, True) for model in models}
        points = _points(models, floor_ctx=1024)
        fit_result = search(
            state,
            analysis=analysis,
            synthesis=synthesis,
            vision_ingest=vision,
            floors=floors,
            budget=budget,
            points=points,
            spare_ctx=False,
        )

        assert fit_result.candidate_index == 2
        assert fit_result.resident == (analysis,)
        assert not any("partially offloaded" in warning
                   for warning in fit_result.warnings)

        def bench(model):
            point = points[model][0]
            return SimpleNamespace(
                ctx=point.ctx, load_s=1.0, prefill_tps=10.0, decode_tps=5.0,
                size_mb=point.size_mb, size_vram_mb=point.size_vram_mb,
                sec_per_image=None,
            )

        plan = compile_plan(
            host={"id": "offline", "vram_budget_mb": budget.total_mb,
                  "vram_reserve_mb": 0, "vram_percent_cap": 100},
            bindings={
                "analysis": SimpleNamespace(
                    model=analysis, think=None, release=None,
                    max_seconds_per_item=None,
                ),
                "synthesis": SimpleNamespace(
                    model=synthesis, think=None, release=None,
                    max_seconds_per_item=None,
                ),
            },
            homes={"analysis": analysis, "synthesis": synthesis},
            resident_ctx=fit_result.ctx,
            benches={model: bench(model) for model in models},
            floors={model: 1024 for model in models},
            accept_lists={}, digests={model: "" for model in models},
            profiles_hash="vendor-less",
            warnings=list(fit_result.warnings),
            verified_resident_set=fit_result.resident,
        )
        plan_path = tmp_path / "vendor-less-plan.json"
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        loaded = load_plan(
            plan_path,
            installed={model: {"digest": ""} for model in models},
        )

        assert loaded is not None
        assert loaded.resident_set == (analysis,)
        assert loaded.verified_resident_set == (analysis,)
        host = FakeOllama.from_plan(plan)
        assert host.load(analysis, ctx=fit_result.ctx[analysis])
        assert host.is_loaded(analysis)
        assert not host.is_loaded(synthesis)

    def test_nothing_fits_is_legacy_with_warning(self):
        result = self._run(1000)  # even analysis needs 3000
        assert result.candidate_index == 3
        assert result.resident == ()
        assert any("legacy" in w for w in result.warnings)

    def test_growth_that_fails_verification_keeps_floors(self):
        """§17.1: the set is chosen and VERIFIED at floors first; a growth
        step that fails verification keeps the last good contexts — the
        set is never abandoned over a knife-edge growth."""
        analysis = normalize_model("fake/analysis")
        synthesis = normalize_model("fake/synthesis")
        models = [analysis, synthesis]
        # Host fits the pair's floors (3800+5000=8800) but not the 1.5x
        # growth (4200+5500=9700 + slack).
        state = FakeFitState(PAIR, budget_mb=9200)
        result = search(
            state, analysis=analysis, synthesis=synthesis, vision_ingest=None,
            floors=_floors(models),
            budget=Budget(total_mb=12000, headroom_mb=0, source="flag"),
            points=_points(models),
            spare_ctx=True,
        )
        assert result.candidate_index == 0
        assert set(result.resident) == {analysis, synthesis}
        assert all(result.ctx[m] == 4096 for m in result.resident)
        assert any(e.get("result") == "stopped" for e in result.trace)

    def test_failed_verification_catches_a_lied_budget(self):
        """The plan believes 11000 MB but the host really has 6500: the
        pair fails verification at floors and the search degrades to
        analysis-only (which does fit) — never a fake win."""
        analysis = normalize_model("fake/analysis")
        synthesis = normalize_model("fake/synthesis")
        models = [analysis, synthesis]
        state = FakeFitState(PAIR, budget_mb=6500)
        result = search(
            state, analysis=analysis, synthesis=synthesis, vision_ingest=None,
            floors=_floors(models),
            budget=Budget(total_mb=11000, headroom_mb=0, source="flag"),
            points=_points(models),
        )
        # Pair floors (8800) exceed the true host capacity (6500) → the
        # pair is rejected at floors; index 1 is analysis-only.
        assert result.candidate_index == 1
        assert result.resident == (analysis,)
        assert any("verification" in e.get("reason", "") for e in result.trace)
        assert any("verification" in w for w in result.warnings)

    def test_retries_default_floors_but_never_crosses_logged_floor(self):
        analysis = normalize_model("fake/analysis")
        synthesis = normalize_model("fake/synthesis")
        models = [analysis, synthesis]
        floors = {
            analysis: FloorInfo(8192, True, hard_floor=5120),
            synthesis: FloorInfo(8192, True),
        }
        points = _points(models, floor_ctx=8192, high_ctx=16384)
        result = search(
            FakeFitState(PAIR, budget_mb=10000),
            analysis=analysis, synthesis=synthesis, vision_ingest=None,
            floors=floors,
            budget=Budget(total_mb=10000, headroom_mb=0,
                          source="flag", percent=100),
            points=points,
        )
        assert result.resident == (analysis, synthesis)
        assert result.ctx == {analysis: 5120, synthesis: 5120}
        attempts = [entry for entry in result.trace if "attempt" in entry]
        assert [entry["ctx"][analysis] for entry in attempts] == [8192, 6144, 5120]
        assert attempts[-1]["result"] == "verified"


class TestVerify:
    def test_all_present_and_offloaded_passes(self):
        from src.llm.model_routing.profiler.fit import ModelFit
        canonical = normalize_model("fake/analysis")
        fits = {canonical: ModelFit(model=canonical, ctx=4096, size_mb=3800)}
        state = FakeFitState(PAIR)
        ok, warnings = verify_residency(state, fits, discrete_budget=True)
        assert ok is True and warnings == []

    def test_partial_offload_is_rejected_only_for_discrete_budgets(self):
        from src.llm.model_routing.profiler.fit import ModelFit

        class PartialOffloadState(FakeFitState):
            def snapshot(self):
                snapshot = super().snapshot()
                for entry in snapshot.values():
                    entry["size_vram"] = entry["size"] // 2
                return snapshot

        canonical = normalize_model("fake/analysis")
        fits = {canonical: ModelFit(model=canonical, ctx=4096, size_mb=3800)}

        discrete_ok, discrete_warnings = verify_residency(
            PartialOffloadState(PAIR), fits, discrete_budget=True,
        )
        empirical_ok, empirical_warnings = verify_residency(
            PartialOffloadState(PAIR), fits, discrete_budget=False,
        )

        assert discrete_ok is False
        assert any("partially offloaded" in warning for warning in discrete_warnings)
        assert empirical_ok is True
        assert empirical_warnings == []

    def test_eviction_fails(self):
        from src.llm.model_routing.profiler.fit import ModelFit
        canonical = normalize_model("fake/analysis")
        fits = {canonical: ModelFit(model=canonical, ctx=4096, size_mb=3800)}
        state = FakeFitState(PAIR, fail_models=[canonical])
        ok, warnings = verify_residency(state, fits, discrete_budget=True)
        assert ok is False
