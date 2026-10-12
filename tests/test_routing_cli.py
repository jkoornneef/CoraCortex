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
    local_bindings,
    report_fit_advisor,
    read_idle_baseline,
    run_optimize,
    simulate_turn,
    transition_matrix,
    typical_turn_summary,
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

    def generate(self, model, prompt, *, ctx=None, keep_alive=None, images=None):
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
