"""Tests for the optimizer CLI core (Phase 5, TASK-044/045).

The click surface is thin; what is pinned here is the driver logic:
the refuse guards, the cloud-only trivial plan, the full fake-host run
producing a spec §9 plan, the transition matrix, and TASK-045's
``override`` reason.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

import src.llm.model_routing.cli as cli_module
from src.llm.modality import ModelRoute, routing_meta
from src.llm.model_routing import OptimalModelRouter
from src.llm.model_routing.cli import (
    cli,
    fetch_missing_facts,
    local_bindings,
    report_fit_advisor,
    read_idle_baseline,
    run_optimize,
    simulate_turn,
    transition_matrix,
    typical_turn_summary,
    write_model_metric_csv,
)
from src.llm.model_routing.ollama_state import normalize_model
from src.llm.model_routing.router import Resolution
from src.llm.model_routing.plan import ProfilePlan, RoutingPlan

_MB = 1024 * 1024


def test_optimize_help_exposes_spare_ctx():
    result = CliRunner().invoke(cli, ["optimize", "--help"])
    assert result.exit_code == 0
    assert "--spare-ctx" in result.output


@pytest.mark.parametrize(
    ("strict", "expected_exit", "workhorse"),
    [(False, 0, "fake/s:latest"), (True, 2, "fake/s:latest"),
     (False, 0, None)],
)
def test_verify_reports_residency_tradeoff(
    monkeypatch, strict, expected_exit, workhorse,
):
    config = SimpleNamespace(
        providers={"ollama": SimpleNamespace(base_url="http://h")},
        model_routes=_routes(),
    )
    plan = RoutingPlan(
        host_id="h",
        ctx={"fake/a:latest": 4096},
        resident_set=("fake/a:latest",),
        verified_resident_set=("fake/a:latest",),
        workhorse=workhorse,
        cold_start=(
            {"profile": "analysis", "step_kind": "decision", "model": workhorse, "ctx": 8192}
            if workhorse else {}
        ),
        profiles={
            "analysis": ProfilePlan(home="fake/a:latest"),
            "synthesis": ProfilePlan(home="fake/s:latest"),
        },
    )

    class FakeVerifyState:
        def installed(self):
            return {}

    monkeypatch.setattr(
        cli_module, "AppConfig", SimpleNamespace(from_file=lambda _path: config)
    )
    monkeypatch.setattr(cli_module, "OllamaState", lambda _url: FakeVerifyState())
    monkeypatch.setattr(cli_module, "default_plan_path", lambda _url: Path("plan.json"))
    monkeypatch.setattr(cli_module, "load_plan", lambda _path, installed: plan)
    monkeypatch.setattr(
        cli_module, "OverrideFile", lambda: SimpleNamespace(current=lambda: {})
    )
    monkeypatch.setattr(
        cli_module, "apply_overrides",
        lambda current_plan, _overrides, installed: SimpleNamespace(
            plan=current_plan, overridden_keys=frozenset()
        ),
    )
    monkeypatch.setattr(cli_module.fit_mod, "verify_residency", lambda *a, **k: (True, []))
    monkeypatch.setattr(cli_module, "native_context_caps", lambda *a, **k: {})

    args = ["verify"] + (["--strict"] if strict else [])
    result = CliRunner().invoke(cli, args)

    assert result.exit_code == expected_exit
    assert "RESIDENCY TRADE-OFF:" in result.output
    if workhorse:
        assert "Workhorse candidate: fake/s:latest" in result.output
        assert "runtime still starts each request on its configured profile home" in result.output
    else:
        assert "Requests for a nonresident home may need a model load" in result.output


def test_simulate_replays_trace_offline_with_alternate_vram(tmp_path, monkeypatch):
    model_a = normalize_model("fake/analysis")
    model_s = normalize_model("fake/synthesis")
    plan = RoutingPlan(
        host_id="offline-host",
        host={"vram_budget_mb": 6000, "vram_reserve_mb": 0,
              "vram_percent_cap": 100},
        ctx={model_a: 4096, model_s: 4096},
        profiles={
            "analysis": ProfilePlan(home=model_a),
            "synthesis": ProfilePlan(home=model_s),
        },
        stats={
            model_a: {"ctx": 4096, "size_vram_mb": 4000, "load_s": 2},
            model_s: {"ctx": 4096, "size_vram_mb": 4000, "load_s": 3},
        },
    )
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        '{"output_label":"analysis"}\n'
        '{"output_label":"ignored-profile"}\n'
        '{"output_label":"synthesis"}\n',
        encoding="utf-8",
    )
    config = SimpleNamespace(
        providers={"ollama": SimpleNamespace(base_url="http://offline")},
    )
    monkeypatch.setattr(
        cli_module, "AppConfig", SimpleNamespace(from_file=lambda _path: config),
    )
    monkeypatch.setattr(cli_module, "default_plan_path", lambda _url: tmp_path / "plan.json")
    monkeypatch.setattr(cli_module, "load_plan", lambda _path: plan)
    monkeypatch.setattr(
        cli_module, "OverrideFile", lambda: SimpleNamespace(current=lambda: {}),
    )
    monkeypatch.setattr(
        cli_module, "OllamaState",
        lambda _url: pytest.fail("offline simulate must not create OllamaState"),
    )

    result = CliRunner().invoke(
        cli, ["simulate", "--log", str(trace), "--vram-mb", "5000"],
    )

    assert result.exit_code == 0, result.output
    assert "Replaying 2 profile call(s)" in result.output
    assert "Simulated total VRAM: 5000 MB" in result.output
    assert "cumulative load time" in result.output
    assert "ignored-profile" not in result.output


def _verify_plan(workhorse_ctx=8192):
    return RoutingPlan(
        host_id="h",
        ctx={"fake/a:latest": 4096},
        resident_set=("fake/a:latest",),
        verified_resident_set=("fake/a:latest",),
        workhorse="fake/w:latest",
        cold_start={"profile": "analysis", "step_kind": "decision",
                    "model": "fake/w:latest", "ctx": workhorse_ctx},
        profiles={
            "analysis": ProfilePlan(home="fake/a:latest"),
            "synthesis": ProfilePlan(home="fake/a:latest"),
        },
    )


def _run_verify_with_residency(monkeypatch, residency):
    config = SimpleNamespace(
        providers={"ollama": SimpleNamespace(base_url="http://h")},
        model_routes=_routes(),
    )
    plan = _verify_plan()
    monkeypatch.setattr(
        cli_module, "AppConfig", SimpleNamespace(from_file=lambda _path: config)
    )
    monkeypatch.setattr(cli_module, "OllamaState", lambda _url: SimpleNamespace(installed=lambda: {}))
    monkeypatch.setattr(cli_module, "default_plan_path", lambda _url: Path("plan.json"))
    monkeypatch.setattr(cli_module, "load_plan", lambda _path, installed: plan)
    monkeypatch.setattr(
        cli_module, "OverrideFile", lambda: SimpleNamespace(current=lambda: {})
    )
    monkeypatch.setattr(
        cli_module, "apply_overrides",
        lambda current_plan, _overrides, installed: SimpleNamespace(
            plan=current_plan, overridden_keys=frozenset()
        ),
    )
    monkeypatch.setattr(cli_module.fit_mod, "verify_residency", residency)
    monkeypatch.setattr(cli_module, "native_context_caps", lambda *a, **k: {})
    return CliRunner().invoke(cli, ["verify"])


@pytest.mark.parametrize("workhorse_passes", [True, False])
def test_verify_checks_workhorse_at_cold_start_context(monkeypatch, workhorse_passes):
    calls = []

    def residency(state, fits, *, discrete_budget, **kwargs):
        calls.append({model: fit.ctx for model, fit in fits.items()})
        if "fake/w:latest" in fits and not workhorse_passes:
            return False, ["fake/w:latest is partially offloaded after verification"]
        return True, []

    result = _run_verify_with_residency(monkeypatch, residency)

    assert calls == [{"fake/a:latest": 4096}, {"fake/w:latest": 8192}]
    if workhorse_passes:
        assert result.exit_code == 0
        assert "resident set and workhorse load fully in VRAM" in result.output
    else:
        assert result.exit_code == 1
        assert "WORKHORSE: fake/w:latest did not stay fully in VRAM at ctx 8192" in result.output


def test_idle_baseline_requires_confirmed_empty_local_host():
    calls = []
    reader = lambda: calls.append("read") or 1258
    assert read_idle_baseline({}, "http://localhost:11434", reader) == 1258
    assert read_idle_baseline(None, "http://localhost:11434", reader) is None
    assert read_idle_baseline({"model:latest": {}}, "http://localhost:11434", reader) is None
    assert read_idle_baseline({}, "http://gpu-box:11434", reader) is None
    assert calls == ["read"]


def _routes():
    return {
        "analysis": ModelRoute(provider="ollama", model="fake/a",
                               routing=routing_meta("analysis")),
        "synthesis": ModelRoute(provider="ollama", model="fake/s",
                                routing=routing_meta("synthesis")),
    }


class FakeCliState:
    def __init__(self):
        self.unloads = 0

    def version(self):
        return "9.9.9"

    def installed(self):
        return {normalize_model(m): {"name": m, "digest": ""}
                for m in ("fake/a", "fake/s")}

    def snapshot(self):
        return {}

    def unload(self, model):
        self.unloads += 1
        return True

    def show(self, model):
        return {"modelinfo": {"general.parameter_size": "7B"},
                "model_info": {"general.context_length": 8192},
                "capabilities": ["completion"]}

    def generate(self, model, prompt, *, ctx=None, keep_alive=None, images=None,
                 num_predict=None):
        size = 3000 if "a:" in normalize_model(model) or normalize_model(model).startswith("fake/a") else 4000
        return {
            "load_duration": int(5e9),
            "prompt_eval_count": 1500, "prompt_eval_duration": int(5e8),
            "eval_count": 40, "eval_duration": int(2e9),
            # footprint is read from snapshot(), which is empty here —
            # bench records None sizes; fit's fake points come from the
            # generated payload path only through the snapshot.  Provide a
            # minimal snapshot instead:
        }

    def footprint_snapshot(self):  # pragma: no cover - documentation
        pass


@pytest.fixture()
def quiet(monkeypatch, tmp_path):
    """Capture outputs; keep the real profile store out of the run."""
    written = {}

    def capture(base_url, plan, measurements, report):
        written["plan"] = plan
        written["measurements"] = measurements

    monkeypatch.setattr("src.llm.model_routing.cli._write_outputs", capture)

    class _EmptyStore:
        def __init__(self, *a, **k):
            pass

        def load(self):
            pass

        def get(self, key):
            return None

    monkeypatch.setattr("src.llm.model_routing.cli.ModelProfileStore", _EmptyStore)
    monkeypatch.setattr(
        "src.llm.model_routing.cli._ask_transport",
        lambda: (lambda model, prompt: '{"intent": "statement"}'),
    )
    return written


class TestLocalBindings:
    def test_splits_cloud_from_local(self):
        routes = _routes()
        routes["analysis"] = ModelRoute(
            provider="ollama", model="fake/a", tools_enabled=False,
            routing=routing_meta("analysis"),
        )
        routes["vision"] = ModelRoute(provider="openai", model="gpt-x")
        bindings, all_models = local_bindings(SimpleNamespace(model_routes=routes))
        assert set(bindings) == {"analysis", "synthesis"}
        assert all_models["vision"] == ("openai", "gpt-x")
        assert bindings["analysis"].uses_tools is False   # tools disabled
        assert bindings["synthesis"].uses_tools is True   # default allow-list

    def test_sensitive_is_planned_only_for_ollama_with_explicit_workload_defaults(self):
        from src.llm.model_routing import overrides, router
        from src.llm.model_routing.profiler import compile as compile_profile

        routes = _routes()
        routes["sensitive"] = ModelRoute(
            provider="ollama", model="private/local",
            routing=routing_meta("sensitive"),
        )

        bindings, all_models = local_bindings(SimpleNamespace(model_routes=routes))

        sensitive = bindings["sensitive"]
        assert all_models["sensitive"] == ("ollama", "private/local")
        assert sensitive.expected_out == {"decision": 300}
        assert sensitive.lend == "any"
        assert cli_module.fit_mod.DEFAULT_PROFILE_FLOORS["sensitive"] == 4096
        assert compile_profile.DEFAULT_PREFILL_TOKENS["sensitive"] == 2000
        assert compile_profile.TEXT_RANK["sensitive"] == 2
        assert router.DEFAULT_STEP_KIND["sensitive"] == "decision"
        assert "sensitive" in overrides._KNOWN_PROFILE_NAMES

    @pytest.mark.parametrize("provider", ["openrouter", "copilot", "openai", "mimo"])
    def test_cloud_sensitive_binding_is_not_a_local_optimizer_candidate(self, provider):
        routes = _routes()
        routes["sensitive"] = ModelRoute(
            provider=provider, model="private/cloud",
            routing=routing_meta("sensitive"),
        )

        bindings, all_models = local_bindings(SimpleNamespace(model_routes=routes))

        assert "sensitive" not in bindings
        assert all_models["sensitive"] == (provider, "private/cloud")


def test_fit_advisor_includes_percent_cap_in_shortfall():
    messages = []
    fit_result = SimpleNamespace(trace=(
        {"set": ("m-a", "m-s"), "result": "rejected", "sum_mb": 9200},
    ))
    budget = SimpleNamespace(
        total_mb=12000, baseline_mb=1000, headroom_mb=1024,
        embedding_mb=500, usable_mb=9600, percent=80,
    )
    report_fit_advisor(fit_result, budget, report=messages.append)
    assert any("under the 80% cap" in message and "shortfall 112 MB" in message
               for message in messages)


class TestTransitionMatrix:
    def test_tight_budget_uses_home_then_resident_synthesis_fallback(self):
        model_a = normalize_model("m-a")
        model_s = normalize_model("m-s")
        plan = {
            "host": {"vram_budget_mb": 5500, "vram_reserve_mb": 0,
                     "vram_percent_cap": 100},
            "profiles": {
                "analysis": {"home": model_a, "accept_resident": {
                    "decision": [{"model": model_s, "scope": "any"}],
                }},
                "synthesis": {"home": model_s, "accept_resident": {
                    "final": [],
                }},
            },
            "ctx": {model_a: 4096, model_s: 4096},
            "stats": {
                model_a: {"ctx": 4096, "size_vram_mb": 5000, "load_s": 4},
                model_s: {"ctx": 4096, "size_vram_mb": 5000, "load_s": 5},
            },
            "cold_start": {"profile": "analysis", "step_kind": "decision",
                           "model": model_s, "ctx": 4096},
        }
        sequence = ["analysis", "synthesis"] * 5

        planned = simulate_turn(plan, sequence=sequence)
        legacy = simulate_turn(plan, sequence=sequence, use_plan=False)

        assert planned["swaps"] == 1
        assert legacy["swaps"] >= 4
        assert set(planned["loaded"]) == {model_s}
        assert planned["load_seconds"] == 9
        assert legacy["load_seconds"] == 45
        assert [event["reason"] for event in planned["events"][:3]] == [
            "home", "home", "resident_accept",
        ]

    def test_verified_pair_starts_on_analysis_home_and_keeps_both_resident(self):
        model_a = normalize_model("m-a")
        model_s = normalize_model("m-s")
        plan = {
            "host": {"vram_budget_mb": 12000, "vram_reserve_mb": 0,
                     "vram_percent_cap": 100},
            "profiles": {
                "analysis": {"home": model_a, "accept_resident": {
                    "decision": [{"model": model_s, "gate": "pass"}],
                }},
                "synthesis": {"home": model_s, "accept_resident": {"final": []}},
            },
            "resident_set": [model_a, model_s],
            "workhorse": model_s,
            "cold_start": {"profile": "analysis", "step_kind": "decision",
                           "model": model_s, "seconds_saved": 9.0},
            "stats": {model_a: {"load_s": 5.0}, model_s: {"load_s": 9.0}},
        }
        empty = simulate_turn(plan)
        steady = simulate_turn(plan, start_model=model_s)
        baseline = simulate_turn(plan, use_plan=False)
        assert [event["reason"] for event in empty["events"]] == [
            "home", "home", "home",
        ]
        assert empty["swaps"] == 0
        assert set(empty["loaded"]) == {model_a, model_s}
        assert steady["swaps"] == 0
        assert baseline["swaps"] == 0

    def test_accepted_hop_is_no_swap_and_rows_have_kind(self):
        """§17.5: both kinds, same-profile rows, and the summary line."""
        plan = {
            "profiles": {
                "analysis": {"home": "m-a", "accept_resident": {
                    "decision": [{"model": "m-s", "scope": "any",
                                  "margin_s": 6.0, "gate": "none"}],
                    "final": []}},
                "synthesis": {"home": "m-s", "accept_resident": {
                    "decision": [], "final": []}},
            },
            "resident_set": [normalize_model("m-s")],
            "ctx": {normalize_model("m-s"): 8192},
            "stats": {normalize_model("m-s"): {"load_s": 9.1}},
        }
        rows = {(s, t, k): c for s, t, k, c in transition_matrix(plan)}
        m_s = normalize_model("m-s")
        m_a = normalize_model("m-a")
        # The decision accept hop:
        assert rows[("analysis", m_s, "decision")] == "no swap"
        # The final hop is NOT accepted (empty final list) → cold load.
        assert "cold load" in rows[("analysis", m_s, "final")]
        # Same-profile row: hot because m-s is resident.
        assert rows[("synthesis", m_s, "final")] == "hot, no swap"
        # speech/video never appear (§17.3).
        assert all(s not in ("speech", "video") for s, _, _, _ in
                   ((a, b, c, d) for a, b, c, d in transition_matrix(plan)))
        # The actual analysis→synthesis→analysis sequence makes one swap:
        # synthesis loads once, then analysis accepts that resident model.
        # Without plan accepts, both transitions load the other home.
        summary = typical_turn_summary(plan)
        assert "1 swap(s), 9.1s under plan vs 2 swap(s), 9.1s with no plan" in summary


class TestOptimizeGuards:
    def test_refuses_without_yes(self, quiet, tmp_path):
        config = SimpleNamespace(model_routes=_routes())
        result = run_optimize(
            state=FakeCliState(), config=config, base_url="http://h",
            assume_yes=False, dry_run=False,
            trace_path=tmp_path / "none.jsonl", report=lambda s: None,
        )
        assert result.refused
        assert quiet == {}   # nothing written

    def test_refuses_with_resident_models_without_force(self, quiet, tmp_path):
        state = FakeCliState()
        state.snapshot = lambda: {"someone/else": {}}
        result = run_optimize(
            state=state, config=SimpleNamespace(model_routes=_routes()),
            base_url="http://h", assume_yes=True, force=False,
            trace_path=tmp_path / "none.jsonl", report=lambda s: None,
        )
        assert result.refused

    def test_cloud_only_writes_trivial_plan(self, quiet, tmp_path):
        routes = {"analysis": ModelRoute(provider="openai", model="gpt-x",
                                         routing=routing_meta("analysis"))}
        result = run_optimize(
            state=FakeCliState(), config=SimpleNamespace(model_routes=routes),
            base_url="http://h", assume_yes=True,
            trace_path=tmp_path / "none.jsonl", report=lambda s: None,
        )
        assert result.plan is not None
        assert result.plan["resident_set"] == []
        assert any("cloud-bound" in w for w in result.plan["warnings"])

    def test_dry_run_touches_nothing(self, quiet, tmp_path):
        result = run_optimize(
            state=FakeCliState(), config=SimpleNamespace(model_routes=_routes()),
            base_url="http://h", assume_yes=True, dry_run=True,
            trace_path=tmp_path / "none.jsonl", report=lambda s: None,
        )
        assert not result.refused
        assert result.plan is None
        assert quiet == {}

    def test_dry_run_refusal_exits_nonzero(self, monkeypatch):
        class BusyState(FakeCliState):
            def snapshot(self):
                return {"qwen3.5:latest": {}}

        config = SimpleNamespace(
            providers={"ollama": SimpleNamespace(base_url="http://h")},
            model_routes=_routes(),
        )
        monkeypatch.setattr(
            cli_module, "AppConfig", SimpleNamespace(from_file=lambda path: config)
        )
        monkeypatch.setattr(cli_module, "OllamaState", lambda url: BusyState())

        result = CliRunner().invoke(cli, ["optimize", "--dry-run"])

        assert result.exit_code == 1
        assert "REFUSING: models are currently loaded" in result.output


class TestOverrideReason:
    def test_overridden_home_reports_override(self, tmp_path):
        from src.llm.model_routing.plan import ProfilePlan, RoutingPlan
        from src.llm.model_routing.overrides import apply_overrides

        light = normalize_model("fake/a")
        plan = RoutingPlan(
            host_id="t", ctx={light: 4096}, resident_set=(light,),
            profiles={"analysis": ProfilePlan(home=light, think=False)},
        )
        effective = apply_overrides(plan, {
            "profiles": {"analysis": {"home": light}},  # explicit override
        })
        assert f"profiles.analysis.home" in effective.overridden_keys

        state = SimpleNamespace(snapshot=lambda: {light: {}}, installed=lambda: {})
        router = OptimalModelRouter(
            {"analysis": ModelRoute(provider="ollama", model=light)},
            state=state, plan_path=tmp_path / "none",
        )
        router._loaded = True
        router._plan = plan
        router._effective = effective
        resolution = router.resolve("analysis")
        assert resolution.reason == "override"

    def test_unoverridden_home_reports_home(self, tmp_path):
        from src.llm.model_routing.plan import ProfilePlan, RoutingPlan
        from src.llm.model_routing.overrides import apply_overrides

        light = normalize_model("fake/a")
        plan = RoutingPlan(
            host_id="t", ctx={light: 4096}, resident_set=(light,),
            profiles={"analysis": ProfilePlan(home=light, think=False)},
        )
        state = SimpleNamespace(snapshot=lambda: {light: {}}, installed=lambda: {})
        router = OptimalModelRouter(
            {"analysis": ModelRoute(provider="ollama", model=light)},
            state=state, plan_path=tmp_path / "none",
        )
        router._loaded = True
        router._plan = plan
        router._effective = apply_overrides(plan, None)
        assert router.resolve("analysis").reason == "home"


class TestModelMetricCsv:
    """model_metric.csv — one row per benched model (specs §13 CLI).

    GPU/CPU % mirror what ``ollama ps`` reports: size_vram / size from the
    post-generation snapshot.
    """

    @staticmethod
    def _measurements():
        return {
            "benches": {
                "fake/s:latest": {
                    "model": "fake/s:latest", "ctx": 8192, "load_s": 4.8,
                    "prefill_tps": 9675.4, "decode_tps": 44.8,
                    "size_mb": 5660, "size_vram_mb": 5660,
                },
                "fake/partial:latest": {
                    "model": "fake/partial:latest", "ctx": 4096,
                    "load_s": 2.0, "prefill_tps": 1000.0, "decode_tps": 20.0,
                    "size_mb": 4000, "size_vram_mb": 3000,
                },
            },
            "caps": {
                "fake/s:latest": {
                    "tools": True, "vision": False,
                    "thinking": True, "audio": False,
                },
            },
        }

    @staticmethod
    def _profiles():
        from src.llm.model_routing.profiler.probe import ModelProfile
        return {
            "ollama/fake/s:latest": ModelProfile(
                provider="ollama", model="fake/s:latest",
                facts={"param_size": "8B", "native_ctx": 131072,
                       "capabilities": ["completion", "tools"]},
            ),
        }

    @staticmethod
    def _read(path):
        import csv
        with path.open(newline="", encoding="utf-8") as handle:
            return {row["model"]: row for row in csv.DictReader(handle)}

    def test_writes_one_row_per_benched_model(self, tmp_path):
        path = write_model_metric_csv(
            tmp_path, self._measurements(), profiles=self._profiles(),
        )
        assert path == tmp_path / "model_metric.csv"
        rows = self._read(path)
        assert set(rows) == {"fake/s:latest", "fake/partial:latest"}
        full = rows["fake/s:latest"]
        assert full["vram_gb"] == "5.53"
        assert full["load_s"] == "4.80"
        assert full["tok_s"] == "44.8"
        assert full["params_b"] == "8B"
        assert full["ctx"] == "8192"
        # Fully offloaded: 100% GPU, 0% CPU (as ollama ps reports).
        assert full["gpu_pct"] == "100"
        assert full["cpu_pct"] == "0"
        assert (full["tools"], full["vision"], full["thinking"],
                full["completion"], full["audio"]) == (
            "yes", "no", "yes", "yes", "no")

    def test_partial_offload_splits_gpu_and_cpu(self, tmp_path):
        path = write_model_metric_csv(
            tmp_path, self._measurements(), profiles=self._profiles(),
        )
        partial = self._read(path)["fake/partial:latest"]
        assert partial["gpu_pct"] == "75"
        assert partial["cpu_pct"] == "25"
        # Unknown capabilities stay blank, never guessed.
        assert partial["tools"] == ""
        assert partial["thinking"] == ""
        assert partial["params_b"] == ""
        # Benched model completed a generation → completion is yes.
        assert partial["completion"] == "yes"

    def test_embedding_model_is_not_marked_completed(self, tmp_path):
        from src.llm.model_routing.profiler.probe import ModelProfile
        profiles = {
            "ollama/fake/s:latest": ModelProfile(
                provider="ollama", model="fake/s:latest",
                facts={"param_size": "0.2B", "embedding": True,
                       "capabilities": ["embedding"]},
            ),
        }
        path = write_model_metric_csv(
            tmp_path, self._measurements(), profiles=profiles,
        )
        assert self._read(path)["fake/s:latest"]["completion"] == "no"

    def test_measurements_facts_win_over_profile_store(self, tmp_path):
        """Facts captured live at optimize time beat the (stale) store."""
        from src.llm.model_routing.profiler.probe import ModelProfile
        profiles = {
            "ollama/fake/s:latest": ModelProfile(
                provider="ollama", model="fake/s:latest",
                facts={"param_size": "1B"},  # stale cache
            ),
        }
        data = self._measurements()
        data["facts"] = {"fake/s:latest": {"param_size": "8B"}}
        path = write_model_metric_csv(tmp_path, data, profiles=profiles)
        assert self._read(path)["fake/s:latest"]["params_b"] == "8B"

    def test_fetch_missing_facts_uses_cache_then_live(self, monkeypatch):
        from src.llm.model_routing.profiler.probe import ModelProfile

        store = SimpleNamespace(get=lambda model: (
            ModelProfile(provider="ollama", model="fake/cached",
                         facts={"param_size": "3B"})
            if model == "fake/cached" else None
        ))
        fetched = []

        def fake_show(base_url, model):
            fetched.append(model)
            return {"param_size": "7B", "native_ctx": 8192}

        # fetch_missing_facts imports the probe module lazily and reads
        # fetch_show_facts at call time, so patching the module attr works.
        monkeypatch.setattr(
            "src.llm.model_routing.profiler.probe.fetch_show_facts", fake_show
        )
        result = fetch_missing_facts(
            ["fake/cached", "fake/uncached"], "http://h", store=store,
        )
        assert result["fake/cached"] == {"param_size": "3B"}
        assert result["fake/uncached"] == {"param_size": "7B", "native_ctx": 8192}
        assert fetched == ["fake/uncached"]  # cached model skipped the network

    def test_refresh_thinking_uses_show_capabilities_and_replaces_stale_values(
        self, monkeypatch,
    ):
        from src.llm.model_routing.profiler import probe

        show = {
            "fake/neural-chat:latest": {"capabilities": ["completion"]},
            "fake/qwen3.5:latest": {"capabilities": ["completion", "thinking"]},
        }
        monkeypatch.setattr(probe, "fetch_show_facts", lambda base, model: show[model])
        monkeypatch.setattr(
            probe, "_probe_thinking",
            lambda client, model: pytest.fail("optimizer must not infer from request acceptance"),
        )
        caps = {
            "fake/neural-chat:latest": {"thinking": True},
            "fake/qwen3.5:latest": {"thinking": False},
        }

        cli_module.refresh_missing_caps(
            caps, list(show), "http://localhost:11434/v1",
        )

        assert caps["fake/neural-chat:latest"]["thinking"] is False
        assert caps["fake/qwen3.5:latest"]["thinking"] is True

    def test_optimize_outputs_include_metric_csv(self, tmp_path, monkeypatch):
        """The optimize path writes plan + measurements + metrics CSV.

        Runs the REAL ``_write_outputs`` under a temp cwd so the relative
        ``data/routing/<host>`` path lands in tmp; only the ask transport is
        stubbed (no host calls in tests).
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "src.llm.model_routing.cli._ask_transport",
            lambda: (lambda model, prompt: '{"intent": "statement"}'),
        )
        result = run_optimize(
            state=FakeCliState(), config=SimpleNamespace(model_routes=_routes()),
            base_url="http://h", assume_yes=True,
            trace_path=tmp_path / "none.jsonl", report=lambda s: None,
        )
        assert result.plan is not None
        from src.llm.model_routing.ollama_state import host_id
        csv_path = (tmp_path / "data" / "routing" / host_id("http://h")
                    / "model_metric.csv")
        assert csv_path.exists()
        rows = self._read(csv_path)
        assert set(rows) == {"fake/a:latest", "fake/s:latest"}
