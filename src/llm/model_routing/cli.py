"""Optimizer CLI (plan Phase 5, TASK-044; spec §13).

``python -m src.llm.model_routing <command>``:

* ``optimize`` — stages 1–6 against the live host, writes
  ``data/routing/<host_id>/{plan,measurements}.json``;
* ``compile --from-measurements`` — rebuild a plan with NO host access;
* ``show`` — the effective plan (planned/overridden badges, profile
  table, transition matrix);
* ``verify`` — check the plan against the live host;
* ``simulate`` — Phase 7 engine (stub until then).

Design: the ``optimize`` core is :func:`run_optimize` — pure wiring over
the profiler stages, with the host STATE and the ask-transport injected,
so tests drive it against a fake without touching a GPU.  Generality
contract (REQ-008): no model name, vendor or VRAM size appears here.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import click

from src.config import AppConfig
from src.llm.model_routing.ollama_state import OllamaState, host_id, normalize_model
from src.llm.model_routing.overrides import OverrideFile, apply_overrides
from src.llm.model_routing.plan import (
    SCHEMA_VERSION,
    binding_hash,
    default_plan_path,
    load_plan,
)
from src.llm.model_routing.simulator import FakeOllama
from src.llm.model_routing.profiler import fit as fit_mod
from src.llm.model_routing.profiler.bench import (
    DEFAULT_BENCH_RUNS, bench_footprint, bench_model,
)
from src.llm.model_routing.profiler.compile import (
    ProfileBinding,
    apply_compile_overrides,
    build_accept_lists,
    compile_plan,
    load_measurements,
    measurements_dict,
    write_measurements,
)
from src.llm.model_routing.profiler.gates import GateResult, gate_for
from src.llm.model_routing.profiler.probe import ModelProfileStore

logger = logging.getLogger(__name__)

DEFAULT_TRACE = Path("./data/llm_traces.jsonl")
MEASUREMENTS_NAME = "measurements.json"
METRIC_CSV_NAME = "model_metric.csv"


@dataclass(frozen=True)
class OptimizeOutcome:
    plan: dict[str, Any] | None = None
    refused: bool = False

#: Env recommendations the optimizer prints but never sets (spec §8).
ENV_RECOMMENDATIONS = (
    "OLLAMA_NUM_PARALLEL=1           (avoids eviction by parallel slots)",
    "OLLAMA_MAX_LOADED_MODELS=4      (raise only if models still evict)",
    "OLLAMA_FLASH_ATTENTION=1        (faster attention, less VRAM)",
    "OLLAMA_KV_CACHE_TYPE=q8_0       (halves KV-cache VRAM)",
)


# ---------------------------------------------------------------------------
# Config → compile inputs
# ---------------------------------------------------------------------------

def local_bindings(config: AppConfig) -> tuple[dict[str, ProfileBinding], dict[str, tuple[str, str]]]:
    """Split ``models:`` into compile inputs + (profile → provider/model).

    Returns ``(bindings_for_local_profiles, all_profile_models)``; a
    cloud-bound profile appears only in the second mapping (spec §8:
    the optimizer plans over locally bound profiles only).
    """
    bindings: dict[str, ProfileBinding] = {}
    all_models: dict[str, tuple[str, str]] = {}
    for name, route in config.model_routes.items():
        all_models[name] = (route.provider, route.model)
        if route.provider != "ollama":
            continue
        # 17.3: speech/video (and anything excluded) are never planned,
        # benched or loaded — they resolve exactly as today (spec §3).
        if name in fit_mod.PLANNING_EXCLUDED:
            continue
        tools = route.effective_tools()
        bindings[name] = ProfileBinding(
            name=name,
            model=normalize_model(route.model),
            think=route.routing.think,
            expected_out=dict(route.routing.expected_out_tokens or {}),
            lend=route.routing.lend or "any",
            release=route.routing.release,
            uses_tools=route.tools_enabled is not False and tools != (),
            needs_vision=route.vision is True,
            max_seconds_per_item=route.routing.max_seconds_per_item,
        )
    return bindings, all_models


def _model_labels(bindings: Mapping[str, ProfileBinding]) -> dict[str, list[str]]:
    labels: dict[str, list[str]] = {}
    for name, binding in bindings.items():
        labels.setdefault(binding.model, []).append(name)
    return labels


# ---------------------------------------------------------------------------
# The optimize driver (testable core)
# ---------------------------------------------------------------------------

def read_idle_baseline(
    snapshot: Mapping[str, Any] | None,
    base_url: str,
    reader: Callable[[], int | None] | None,
) -> int | None:
    """Read GPU occupancy only when a local Ollama host is confirmed empty."""
    if snapshot != {} or reader is None or not fit_mod._is_local(base_url):
        return None
    try:
        return reader()
    except Exception:  # noqa: BLE001 — baseline is advisory, never blocks optimize
        logger.debug("[cli] GPU baseline read failed", exc_info=True)
        return None


def embedding_vram_overhead(explicit_mb: int | None = None) -> tuple[int, str]:
    """Return fixed Chroma ONNX VRAM use, or zero when only CPU providers exist.

    Accelerator-backed installs need an operator-measured value because
    the default embedding function is not an Ollama model and its footprint
    is not available through /api/ps.
    """
    if explicit_mb is not None:
        return max(0, int(explicit_mb)), "operator-measured"
    try:
        import onnxruntime
        providers = tuple(onnxruntime.get_available_providers())
    except Exception:  # noqa: BLE001 — optional dependency
        return 0, "provider-unavailable; baseline only"
    accelerator_tokens = ("CUDA", "ROCM", "DML", "COREML", "TENSORRT", "OPENVINO")
    accelerated = tuple(
        provider for provider in providers
        if any(token in provider.upper() for token in accelerator_tokens)
    )
    if not accelerated:
        return 0, "CPU-only ONNX providers"
    return 0, "accelerator providers present; size unknown (use --embedding-vram-mb)"


def report_fit_advisor(fit_result: Any, budget: Any, *, report=print) -> None:
    """Explain the measured pair shortfall and the highest-value levers."""
    failed_pair = next((entry for entry in fit_result.trace
                        if len(entry.get("set", ())) >= 2
                        and entry.get("result") == "rejected"), None)
    if failed_pair is None:
        return
    model_sizes = failed_pair.get("floor_sizes_mb") or {}
    pair_mb = int(failed_pair.get("sum_mb") or sum(model_sizes.values()))
    baseline_mb = budget.baseline_mb
    reserve_mb = baseline_mb if baseline_mb is not None else budget.headroom_mb
    embedding_mb = budget.embedding_mb
    total = budget.total_mb
    available = max(0, budget.usable_mb - fit_mod.SLACK_MB)
    cap_note = f" under the {budget.percent}% cap" if budget.percent is not None else ""
    shortfall = max(0, pair_mb - available)
    baseline_note = (
        f"measured baseline {baseline_mb} MB" if baseline_mb is not None
        else f"assumed headroom {reserve_mb} MB"
    )
    report("Fit advisor: no multi-model set verified at the recommended floors.")
    report(f"  Pair estimate {pair_mb} MB + embedding {embedding_mb} MB + "
           f"{baseline_note} + {fit_mod.SLACK_MB} MB slack versus "
           f"{total} MB total{cap_note}; estimated shortfall {shortfall} MB.")
    if shortfall == 0:
        report("  The size estimate fits, so verification failure points to "
               "runtime allocation or a competing process; inspect the server log below.")
    report("  Levers: OLLAMA_FLASH_ATTENTION=1 with "
           "OLLAMA_KV_CACHE_TYPE=q8_0 (roughly halves KV; mistral measures "
           "about 0.13 MB/token); lower context floors; bind analysis to a "
           "3–4B model (about 2.5 GB saved); use a smaller embedding model "
           "if its measured GPU footprint is significant.")
    report("  For the exact required-versus-available allocation, inspect "
           "%LOCALAPPDATA%\\Ollama\\server.log.")


def native_context_caps(state: Any, models, store: Any) -> dict[str, int]:
    """Native context ceiling per model: live ``/api/show`` first.

    The probe cache predating Phase 2 has no ``facts`` block, so the
    cached value alone left growth UNCAPPED — a plan pinned mistral at
    ctx 51200, past its 32k native max (live lesson, 2026-10-10).
    ``/api/show`` is authoritative and free here; probe facts are the
    fallback.
    """
    caps: dict[str, int] = {}
    for model in sorted(set(models)):
        native: Any = None
        show = state.show(model) or {}
        info = show.get("model_info") or {}
        native = info.get("general.context_length")
        if not isinstance(native, (int, float)) or native <= 0:
            profile = store.get(model)
            native = (getattr(profile, "facts", None) or {}).get("native_ctx")
        if isinstance(native, (int, float)) and native > 0:
            caps[model] = int(native)
    return caps


def run_optimize(
    *,
    state: Any,
    config: AppConfig,
    base_url: str,
    vram_mb: int | None = None,
    vram_percent: int | None = fit_mod.DEFAULT_VRAM_PERCENT,
    headroom_mb: int = fit_mod.DEFAULT_HEADROOM_MB,
    spare_ctx: bool = False,
    baseline_reader: Callable[[], int | None] | None = None,
    embedding_mb: int | None = None,
    trace_path: Path | str | None = None,
    prompt_log: Path | str | None = None,
    dry_run: bool = False,
    force: bool = False,
    assume_yes: bool = False,
    report: Callable[[str], None] = print,
) -> OptimizeOutcome:
    """Stages 1–6.  Return the plan or indicate a refusal explicitly."""
    bindings, all_models = local_bindings(config)
    cloud = {n: pm for n, pm in all_models.items() if pm[0] != "ollama"}
    report(f"Profiles: {len(bindings)} local, {len(cloud)} cloud-bound (skipped)")

    installed = state.installed() or {}
    if not bindings:
        report("Every profile is cloud-bound — writing a trivial plan.")
        if dry_run:
            return OptimizeOutcome()
        plan = compile_plan(
            host={"id": host_id(base_url), "url": base_url,
                  "ollama_version": state.version(), "vram_budget_mb": 0,
                  "budget_source": "none"},
            bindings={}, homes={}, resident_ctx={}, benches={},
            floors={}, accept_lists={}, digests={},
            profiles_hash=binding_hash(all_models),
            warnings=["all profiles cloud-bound — no Ollama planning needed"],
        )
        _write_outputs(base_url, plan, None, report)
        return OptimizeOutcome(plan=plan)

    # Stage 1 guards (spec §8): refuse foreign/busy hosts without --force.
    snapshot = state.snapshot()
    if snapshot and not force:
        loaded = ", ".join(sorted(snapshot))
        report("REFUSING: models are currently loaded on the host "
               f"({loaded}).")
        report("  · Stop the CoraCortex app first — optimize unloads and "
               "benches every bound model.")
        report("  · Evict leftovers immediately with: ollama stop <model>")
        report("  · Pass --force only when you are sure nothing is using "
               "the host.")
        return OptimizeOutcome(refused=True)
    baseline_mb = read_idle_baseline(snapshot, base_url, baseline_reader)
    if baseline_mb is not None:
        report(f"Measured GPU baseline: {baseline_mb} MB (Ollama empty)")

    embedding_mb, embedding_source = embedding_vram_overhead(embedding_mb)
    report(f"Embedding GPU overhead: {embedding_mb} MB ({embedding_source})")
    if not assume_yes and not dry_run:
        report("This will unload/bench every locally bound model (minutes). "
               "Re-run with --yes to proceed.")
        return OptimizeOutcome(refused=True)
    if dry_run:
        report("Dry run: would bench "
               f"{', '.join(sorted(b.model for b in bindings.values()))} "
               f"on {base_url}, then fit+gates+compile.")
        return OptimizeOutcome()

    if snapshot and force:
        report("Unloading resident models before measuring idle GPU baseline.")
        for model in snapshot:
            state.unload(model)
        empty_snapshot = state.snapshot()
        baseline_mb = read_idle_baseline(empty_snapshot, base_url, baseline_reader)
        if baseline_mb is not None:
            report(f"Measured GPU baseline: {baseline_mb} MB (Ollama empty)")
        elif empty_snapshot != {}:
            report("WARNING: models remain loaded; using assumed GPU headroom.")

    # Stage 2: floors, then benches at the floor ctx (+ a higher point).
    log_path = resolve_trace_path(prompt_log)
    floors_info = fit_mod.context_floors(
        _model_labels(bindings), trace_path=log_path,
        expected_out={n: max(b.expected_out.values(), default=0)
                      for n, b in bindings.items()},
    )
    floors = {m: f.tokens for m, f in floors_info.items()}
    report("Prompt logs: " + (str(log_path) if log_path else
           "none — using per-profile defaults (17.2)"))
    report("Context floors: " + ", ".join(
        f"{m}@{t}{'(default)' if floors_info[m].used_default else '(logs)'}"
        for m, t in floors.items()))

    caps: dict[str, dict[str, bool]] = {}
    native_caps: dict[str, int] = {}
    benches: dict[str, Any] = {}
    points: dict[str, Any] = {}
    models_to_bench = sorted({b.model for b in bindings.values()})
    probes_per_model = DEFAULT_BENCH_RUNS + 2  # cold + warm runs + high-ctx footprint
    planned_probes = len(models_to_bench) * probes_per_model
    completed_probes = 0

    def report_probe(model: str, phase: str) -> None:
        nonlocal completed_probes
        completed_probes += 1
        percent = completed_probes * 100 // max(1, planned_probes)
        report(f"  [{percent:3d}%] Ollama benchmark probe "
               f"{completed_probes}/{planned_probes}: {model} ({phase})")

    store = ModelProfileStore(Path("./data/model_profiles.json"))
    store.load()

    report(f"Ollama benchmark progress: 0/{planned_probes} probes "
           f"across {len(models_to_bench)} unique models.")
    for model_index, model in enumerate(models_to_bench, start=1):
        report(f"Benchmarking model {model_index}/{len(models_to_bench)}: {model}")
        floor = floors.get(model, fit_mod.DEFAULT_CTX_FLOOR)
        probes_before = completed_probes
        bench = bench_model(
            state, model, ctx=floor, runs=DEFAULT_BENCH_RUNS,
            progress=report_probe,
        )
        if bench is None:
            report(f"WARNING: {model} could not be benchmarked — excluded")
            missing = probes_per_model - (completed_probes - probes_before)
            for _ in range(max(0, missing)):
                report_probe(model, "skipped (model unavailable)")
            continue
        benches[model] = bench
        points[model] = (
            bench_mod_point(bench),
            bench_footprint(
                state, model, min(floor * 4, 131072), progress=report_probe,
            ) or bench_mod_point(bench),
        )
        missing = probes_per_model - (completed_probes - probes_before)
        for _ in range(max(0, missing)):
            report_probe(model, "skipped (no response)")
        profile = store.get(model)
        if profile is not None:
            caps[model] = dict(profile.reported_capabilities)
    report(f"Benchmark probes accounted for: {completed_probes}/{planned_probes}.")
    report("Checking model capabilities and native context limits...")
    refresh_missing_caps(caps, sorted(benches), base_url)
    # Capture /api/show facts for the metrics CSV (params, quant, native ctx).
    report("Fetching model facts (/api/show) for the metrics CSV...")
    measurements_facts = fetch_missing_facts(sorted(benches), base_url, store=store)
    native_caps = native_context_caps(state, benches, store)
    if native_caps:
        report("Native ctx ceilings: " + ", ".join(
            f"{m}@{c}" for m, c in sorted(native_caps.items())))

    # Budget ladder + fit search.
    budget = fit_mod.detect_budget(base_url, vram_mb=vram_mb,
                                   headroom_mb=headroom_mb,
                                   vram_percent=vram_percent,
                                   baseline_mb=baseline_mb,
                                   embedding_mb=embedding_mb)
    if budget.source == "empirical":
        report("No discrete budget detected — probing empirically.")
        budget = fit_mod.probe_budget_empirically(
            state, sorted(benches), floor_ctx=floor_ctx_median(floors),
            headroom_mb=headroom_mb,
            embedding_mb=embedding_mb,
        )
    cap_note = (f", cap {budget.percent}%" if budget.percent is not None
                and budget.source != "empirical" else "")
    reserve_source = "baseline" if budget.baseline_mb is not None else "headroom"
    report(f"Budget: {budget.usable_mb} MB usable "
           f"(total {budget.total_mb}{cap_note}, {reserve_source} "
           f"{budget.reserve_mb} MB, "
           f"embedding {budget.embedding_mb} MB, "
           f"source {budget.source}"
           f"{', ' + budget.gpu if budget.gpu else ''})")

    vision_model = bindings.get("vision_ingest")
    fit_progress_count = 0

    def report_fit_progress(message: str) -> None:
        nonlocal fit_progress_count
        fit_progress_count += 1
        report(f"  Fit verification {fit_progress_count}: {message}")

    report("Searching and verifying resident model sets...")
    fit_result = fit_mod.search(
        state,
        analysis=bindings["analysis"].model if "analysis" in bindings else None,
        synthesis=bindings["synthesis"].model if "synthesis" in bindings else None,
        vision_ingest=vision_model.model if vision_model else None,
        floors=floors_info,
        budget=budget,
        points={m: p for m, p in points.items() if m in benches},
        native_caps=native_caps,
        spare_ctx=spare_ctx,
        progress=report_fit_progress,
    )
    if fit_result.candidate_index >= 2:
        report_fit_advisor(fit_result, budget, report=report)
    report("Fit: resident=" + (", ".join(
        f"{m}@{fit_result.ctx[m]}" for m in fit_result.resident) or "(none)")
        + f" [candidate {fit_result.candidate_index}]")
    for entry in fit_result.trace:
        report("  fit: " + json.dumps(entry, default=str))

    # 17.4: every locally bound model is an accept-list candidate when it
    # can be hot (fits alone within budget) — not just the resident set.
    alone_fits = {
        m: floors.get(m, fit_mod.DEFAULT_CTX_FLOOR)
        for m in benches
        if points.get(m) is not None
        and points[m][0].size_mb + fit_mod.SLACK_MB <= budget.usable_mb
    }

    # Stages 4–5–6: gates, accept lists, compile.
    gates: dict[tuple[str, str], GateResult] = {}
    gate_jobs = [
        (name, binding, candidate)
        for name, binding in bindings.items()
        for candidate in fit_result.resident
        if candidate != binding.model
    ]
    report(f"Running quality gates: {len(gate_jobs)} profile/model checks.")
    ask = _ask_transport()
    for index, (name, binding, candidate) in enumerate(gate_jobs, start=1):
        report(f"  Quality gate {index}/{len(gate_jobs)}: {name} via {candidate}")
        result = gate_for(
            name, candidate, binding.model,
            uses_tools=binding.uses_tools,
            ask=ask,
            trace_path=trace_path,
            replay_label=name,
        )
        gates[(name, candidate)] = result
        report(f"    Gate result: {result.verdict}")
    report("Compiling normal/image accept lists and routing plan...")
    accept, rejections = build_accept_lists(
        bindings=bindings,
        homes={n: b.model for n, b in bindings.items()},
        resident_ctx=fit_result.ctx,
        benches=benches,
        floors=floors,
        gates=gates,
        caps=caps,
        alone_fits=alone_fits,
        with_rejections=True,
    )
    image_accept, image_rejections = build_accept_lists(
        bindings=bindings,
        homes={n: b.model for n, b in bindings.items()},
        resident_ctx=fit_result.ctx,
        benches=benches,
        floors=floors,
        gates=gates,
        caps=caps,
        alone_fits=alone_fits,
        images=True,
        with_rejections=True,
    )
    rejections.extend(image_rejections)
    for rejection in rejections:
        report(f"  reject: {rejection}")

    digests = {m: str((installed.get(m) or {}).get("digest", ""))
               for m in fit_result.resident}
    warnings = list(fit_result.warnings)
    warnings.extend(
        f"fit trace: {json.dumps(entry, default=str)}" for entry in fit_result.trace
    )
    warnings.extend(f"rejected: {r}" for r in rejections)
    ungated = [f"{p}/{c}" for (p, c), g in gates.items() if g.verdict == "none"]
    if ungated:
        warnings.append("ungated accept-lists (decision steps only): "
                        + ", ".join(sorted(ungated)))
    if budget.source == "empirical" or fit_result.candidate_index > 0:
        warnings.extend(ENV_RECOMMENDATIONS[:2])
    if any(not benches[m].fully_offloaded for m in fit_result.resident):
        warnings.extend(ENV_RECOMMENDATIONS[2:])

    homes = {n: b.model for n, b in bindings.items()}
    analysis_candidates = {
        item["model"] for item in accept.get("analysis", {}).get("decision", [])
    }
    synthesis_home = homes.get("synthesis")
    workhorse = (synthesis_home if synthesis_home in analysis_candidates
                 else homes.get("analysis") or synthesis_home)
    cold_start: dict[str, Any] = {}
    if synthesis_home and synthesis_home in analysis_candidates:
        load_s = float(getattr(benches.get(synthesis_home), "load_s", 0.0) or 0.0)
        cold_start = {
            "profile": "analysis", "step_kind": "decision",
            "model": synthesis_home,
            "seconds_saved": round(max(0.0, load_s), 2),
            "ctx": fit_result.ctx.get(synthesis_home)
            or alone_fits.get(synthesis_home)
            or floors.get(synthesis_home, fit_mod.DEFAULT_CTX_FLOOR),
        }
        report(f"Workhorse candidate: {workhorse}; cold-start alternative would save "
               f"{cold_start['seconds_saved']:.1f}s, but runtime honors profile homes")
    elif workhorse:
        report(f"Workhorse candidate: {workhorse}; no eligible cold-start alternative")
    if fit_result.candidate_index != 0 and workhorse:
        warnings.append("Co-residency unavailable; workhorse policy selected from measured accept lists")

    plan = compile_plan(
        host={"id": host_id(base_url), "url": base_url,
              "ollama_version": state.version(),
              "vram_budget_mb": budget.total_mb, "budget_source": budget.source,
              "vram_percent_cap": budget.percent,
              "baseline_vram_mb": budget.baseline_mb,
              "vram_reserve_mb": budget.reserve_mb,
              "embedding_vram_mb": budget.embedding_mb,
              "embedding_vram_source": embedding_source,
              "gpu": budget.gpu},
        bindings=bindings,
        homes={n: b.model for n, b in bindings.items()},
        resident_ctx=fit_result.ctx,
        benches=benches,
        floors=floors,
        accept_lists=accept,
        digests=digests,
        profiles_hash=binding_hash(all_models),
        warnings=warnings,
        image_accept_lists=image_accept,
        workhorse=workhorse,
        cold_start=cold_start,
        verified_resident_set=fit_result.resident,
        footprints=points,
    )
    raw_overrides = OverrideFile().current()
    plan = apply_compile_overrides(plan, raw_overrides)

    measurements = measurements_dict(
        host=plan["host"], budget=budget, floors=floors_info,
        benches=benches, gates=gates, bindings=bindings, fit=fit_result,
    )
    measurements["fit_trace"] = [dict(e) for e in fit_result.trace]
    measurements["caps"] = {m: dict(c) for m, c in caps.items()}
    measurements["facts"] = {m: dict(f) for m, f in measurements_facts.items()}
    measurements["rejections"] = list(rejections)
    _write_outputs(base_url, plan, measurements, report)
    return OptimizeOutcome(plan=plan)


def resolve_trace_path(option: Path | str | None) -> Path | None:
    """Where prompt logs live (§17.2): --prompt-log, then CORA_TRACE_FILE,
    then data/llm_traces.jsonl when it exists.  The app writes these
    when started with CORA_TRACE_FILE set (plus CORA_TRACE_PROMPTS=1 for
    gate-replay bodies)."""
    if option:
        return Path(option)
    env = os.getenv("CORA_TRACE_FILE")
    if env:
        return Path(env)
    return DEFAULT_TRACE if DEFAULT_TRACE.exists() else None


def refresh_missing_caps(caps: dict, models, base_url: str) -> None:
    """Refresh Ollama's thinking capability from authoritative show metadata.

    The OpenAI-compatible endpoint can silently ignore ``think: false``, so
    accepting that request does not establish that a model supports thinking.
    Refresh existing values too: older profiles may contain that false
    positive.  A failed/malformed metadata read leaves the capability unknown.
    """
    from src.llm.model_routing.profiler import probe
    for model in models:
        entry = caps.setdefault(model, {})
        try:
            reported = probe.fetch_show_facts(base_url, model).get("capabilities")
            if isinstance(reported, list):
                entry["thinking"] = "thinking" in reported
            else:
                entry.pop("thinking", None)
        except Exception:  # noqa: BLE001 — best-effort refresh
            logger.debug("[cli] think-refresh failed for %s", model, exc_info=True)


def fetch_missing_facts(models, base_url: str,
                        store: Any = None) -> dict[str, dict[str, Any]]:
    """``/api/show`` facts per benched model for the metrics CSV.

    Cached profile facts are used when present; models without them get a
    live best-effort ``/api/show`` read (cheap, and optimize already talks
    to this host).  A failed probe writes NO facts, so without this the
    params column would stay blank for exactly the models the user is
    comparing.  Never raises: facts are metadata.
    """
    from src.llm.model_routing.profiler import probe
    result: dict[str, dict[str, Any]] = {}
    for model in models:
        cached: dict[str, Any] = {}
        if store is not None:
            try:
                profile = store.get(model)
                cached = dict(getattr(profile, "facts", None) or {})
            except Exception:  # noqa: BLE001 — metadata only
                cached = {}
        if cached.get("param_size"):
            result[model] = cached
            continue
        try:
            fetched = probe.fetch_show_facts(base_url, model)
        except Exception:  # noqa: BLE001 — best-effort metadata
            fetched = {}
        if fetched:
            # Cached non-empty keys (e.g. native_ctx) survive; fresh wins.
            merged = dict(cached)
            merged.update(fetched)
            result[model] = merged
        elif cached:
            result[model] = cached
    return result


def bench_mod_point(bench) -> Any:
    from src.llm.model_routing.profiler.bench import FootprintPoint
    return FootprintPoint(ctx=bench.ctx, size_mb=bench.size_mb or 0,
                          size_vram_mb=bench.size_vram_mb or bench.size_mb or 0)


def floor_ctx_median(floors: Mapping[str, int]) -> int:
    values = sorted(floors.values()) or [fit_mod.DEFAULT_CTX_FLOOR]
    return values[len(values) // 2]


def _ask_transport() -> Callable[[str, str], str]:
    """The gate replay transport: a bare ChatAgent on the candidate."""
    from src.llm.llmrequest import ChatAgent

    def ask(model: str, prompt: str) -> str:
        agent = ChatAgent(provider="ollama", model=model,
                          options={"keep_alive": "10m"})
        text, _ = agent.run(prompt)
        return text
    return ask


# ---------------------------------------------------------------------------
# Model metrics CSV (one row per benched model)
# ---------------------------------------------------------------------------

#: model_metric.csv columns. One row per benchmarked model so operators can
#: compare bindings by measured speed/footprint/capabilities (e.g. share one
#: model between the tools and vision profiles).
METRIC_COLUMNS = (
    "model", "vram_gb", "load_s", "tok_s", "params_b", "ctx",
    "gpu_pct", "cpu_pct", "tools", "vision", "thinking", "completion",
    "audio",
)


def _metric_facts(profiles: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Bare model name → ``facts`` block (param_size, embedding, ...).

    ``profiles`` is the profile store's ``all()`` mapping; when None the
    on-disk store is loaded (best-effort — facts are metadata, never a
    reason to fail the CSV).
    """
    if profiles is None:
        store = ModelProfileStore(Path("./data/model_profiles.json"))
        store.load()
        profiles = store.all()
    facts: dict[str, dict[str, Any]] = {}
    for profile in profiles.values():
        model = normalize_model(str(getattr(profile, "model", "")))
        block = getattr(profile, "facts", None) or {}
        if model and block:
            facts.setdefault(model, dict(block))
    return facts


def _yes_no(value: Any) -> str:
    """Capability cell: yes/no, or blank when the probe never reported."""
    if value is None:
        return ""
    return "yes" if value else "no"


def write_model_metric_csv(
    root: Path,
    measurements: Mapping[str, Any],
    *,
    profiles: Mapping[str, Any] | None = None,
    report: Callable[[str], None] | None = None,
) -> Path:
    """Write ``<root>/model_metric.csv`` — one row per benchmarked model.

    GPU/CPU % mirror what ``ollama ps`` reports: the share of the model's
    measured footprint that sits in VRAM (``size_vram / size``) and the
    remainder, from the post-generation snapshot.  Facts (parameter size)
    prefer the measurements' own ``facts`` block (captured live at optimize
    time), then the capability profile store; unknown cells stay blank rather
    than guessed — except ``completion``: a benched model completed a real
    generation, so it is ``yes`` unless its facts say it is an embedding
    model.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    facts_by_model = _metric_facts(profiles)
    # Measurements-carried facts win: they were fetched live for THIS run,
    # while the store can lag (a failed probe writes no facts at all).
    for model, block in (measurements.get("facts") or {}).items():
        if isinstance(block, dict) and block:
            facts_by_model[normalize_model(str(model))] = dict(block)
    caps_by_model = {
        normalize_model(str(model)): dict(caps or {})
        for model, caps in (measurements.get("caps") or {}).items()
    }
    rows: list[dict[str, str]] = []
    for model_key in sorted(measurements.get("benches") or {}):
        bench = measurements["benches"][model_key] or {}
        model = normalize_model(str(bench.get("model") or model_key))
        caps = caps_by_model.get(model, {})
        facts = facts_by_model.get(model, {})
        size_mb = bench.get("size_mb")
        vram_mb = bench.get("size_vram_mb")
        gpu_pct: Any = ""
        cpu_pct: Any = ""
        if (isinstance(size_mb, (int, float)) and size_mb > 0
                and isinstance(vram_mb, (int, float))):
            gpu_pct = round(100 * min(vram_mb, size_mb) / size_mb)
            cpu_pct = 100 - gpu_pct
        caps_list = facts.get("capabilities")
        if isinstance(caps_list, (list, tuple)):
            completion = "yes" if "completion" in caps_list else "no"
        elif facts.get("embedding") is True:
            completion = "no"
        else:
            completion = "yes"
        rows.append({
            "model": model,
            "vram_gb": (f"{vram_mb / 1024:.2f}"
                        if isinstance(vram_mb, (int, float)) else ""),
            "load_s": (f"{float(bench['load_s']):.2f}"
                       if isinstance(bench.get("load_s"), (int, float)) else ""),
            "tok_s": (f"{float(bench['decode_tps']):.1f}"
                      if isinstance(bench.get("decode_tps"), (int, float)) else ""),
            "params_b": str(facts.get("param_size") or ""),
            "ctx": (str(int(bench["ctx"]))
                    if isinstance(bench.get("ctx"), (int, float)) else ""),
            "gpu_pct": str(gpu_pct) if gpu_pct != "" else "",
            "cpu_pct": str(cpu_pct) if cpu_pct != "" else "",
            "tools": _yes_no(caps.get("tools")),
            "vision": _yes_no(caps.get("vision")),
            "thinking": _yes_no(caps.get("thinking")),
            "completion": completion,
            "audio": _yes_no(caps.get("audio")),
        })
    path = root / METRIC_CSV_NAME
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(METRIC_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    if report is not None:
        report(f"Wrote {path} ({len(rows)} model(s))")
    return path


def _write_outputs(base_url: str, plan: Mapping[str, Any],
                   measurements: Mapping[str, Any] | None,
                   report: Callable[[str], None]) -> None:
    root = Path("./data/routing") / host_id(base_url)
    plan_path = root / "plan.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    report(f"Wrote {plan_path}")
    if measurements is not None:
        path = root / MEASUREMENTS_NAME
        write_measurements(path, measurements)
        report(f"Wrote {path}")
        write_model_metric_csv(root, measurements, report=report)


# ---------------------------------------------------------------------------
# Transition matrix (show)
# ---------------------------------------------------------------------------

#: Names never planned — mirrors fit.PLANNING_EXCLUDED for plan dicts (§17.3).
PLANNING_EXCLUDED_NAMES = frozenset({"speech", "video"})


def transition_matrix(plan: Mapping[str, Any]) -> list[tuple[str, str, str, str]]:
    """``(from_profile, to_home, kind, consequence)`` — §17.5: BOTH step
    kinds, same-profile rows (hot / cold), and only PLANNED profiles
    (speech/video never appear)."""
    rows: list[tuple[str, str, str, str]] = []
    profiles = {
        n: e for n, e in (plan.get("profiles") or {}).items()
        if n not in PLANNING_EXCLUDED_NAMES
    }
    resident = {normalize_model(m) for m in (plan.get("resident_set") or [])}
    stats = plan.get("stats") or {}
    for source, entry in sorted(profiles.items()):
        for kind in ("decision", "final"):
            accepted = {
                normalize_model(str(item["model"]))
                for item in (entry.get("accept_resident") or {}).get(kind, [])
            }
            for target, target_entry in sorted(profiles.items()):
                home = normalize_model(str(target_entry.get("home") or ""))
                if source == target:
                    rows.append((source, home, kind,
                                 "hot, no swap" if home in resident else "cold"))
                elif home in accepted:
                    rows.append((source, home, kind, "no swap"))
                else:
                    load_s = (stats.get(home) or {}).get("load_s")
                    cost = (f"~{load_s:.1f}s cold load"
                            if isinstance(load_s, (int, float))
                            else "swap (unmeasured)")
                    rows.append((source, home, kind, cost))
    return rows


def typical_turn_summary(plan: Mapping[str, Any]) -> str:
    """Summary computed from the same simulation displayed by ``show``."""
    planned = simulate_turn(plan)
    baseline = simulate_turn(plan, use_plan=False)
    return (f"typical turn: {planned['swaps']} swap(s), "
            f"{planned['swap_seconds']:.1f}s under plan vs "
            f"{baseline['swaps']} swap(s), {baseline['swap_seconds']:.1f}s with no plan")


def simulate_turn(
    plan: Mapping[str, Any],
    *,
    start_model: str | None = None,
    use_plan: bool = True,
    sequence: list[str] | None = None,
    vram_mb: int | None = None,
) -> dict[str, Any]:
    """Simulate routing against a VRAM-limited fake Ollama host."""
    profiles = plan.get("profiles") or {}
    profile_sequence = sequence or ["analysis", "synthesis", "analysis"]
    steps = tuple(
        (profile, "decision" if profile == "analysis" else "final")
        for profile in profile_sequence
    )
    host = FakeOllama.from_plan(plan, vram_mb=vram_mb)
    stats = plan.get("stats") or {}
    contexts = {
        normalize_model(str(model)): int(ctx)
        for model, ctx in (plan.get("ctx") or {}).items()
        if isinstance(ctx, (int, float)) and ctx > 0
    }
    cold_start = plan.get("cold_start") or {} if use_plan else {}
    if start_model:
        start = normalize_model(start_model)
        start_ctx = contexts.get(start)
        if start_ctx is None and cold_start.get("model") == start:
            start_ctx = cold_start.get("ctx")
        host.load(start, ctx=int(start_ctx or 4096))
    events: list[dict[str, Any]] = []
    swaps = 0
    swap_seconds = 0.0
    turn_loaded: set[str] = set()

    for profile, kind in steps:
        entry = profiles.get(profile) or {}
        home = normalize_model(str(entry.get("home") or ""))
        choice = home
        reason = "home"
        loaded = set(host.snapshot())
        if use_plan and home in loaded:
            pass
        elif use_plan:
            accepts = entry.get("accept_resident") or {}
            candidate = next((item for item in accepts.get(kind, [])
                              if normalize_model(str(item.get("model") or "")) in loaded
                              and (item.get("scope", "any") != "same_turn"
                                   or normalize_model(str(item.get("model") or ""))
                                   in turn_loaded)), None)
            if candidate:
                choice = normalize_model(str(candidate.get("model") or ""))
                reason = "resident_accept"
        ctx = contexts.get(choice)
        if ctx is None:
            model_stats = stats.get(choice) or {}
            ctx = int(model_stats.get("ctx") or 4096)
        was_loaded = host.is_loaded(choice, ctx)
        loaded_ok = host.load(choice, ctx=ctx)
        load_s = float((stats.get(choice) or {}).get("load_s") or 0.0)
        evicted = list(host.last_evicted)
        if evicted:
            swaps += 1
            swap_seconds += load_s
        if loaded_ok:
            turn_loaded.add(choice)
        else:
            reason = "load_failed"
        events.append({
            "profile": profile, "kind": kind, "model": choice,
            "reason": reason, "ctx": ctx,
            "swap_seconds": load_s if evicted else 0.0,
            "load_seconds": load_s if not was_loaded and loaded_ok else 0.0,
            "swap": bool(evicted), "evicted": evicted,
            "loaded_after": sorted(host.snapshot()),
        })
    return {
        "events": events, "swaps": swaps, "swap_seconds": swap_seconds,
        "load_seconds": host.load_seconds,
        "loaded": sorted(host.snapshot()), "vram_budget_mb": host.budget_mb,
    }


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

@click.group()
def cli() -> None:
    """Model routing: optimize, inspect, verify."""
    # cp1252 consoles cannot encode the box glyphs this CLI prints; UTF-8
    # (with replacement as the floor) keeps piped and live output intact.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001 — cosmetic
            pass


@cli.command()
@click.option("--vram-mb", type=int, default=None, help="Explicit VRAM budget (skips detection).")
@click.option("--vram-percent", type=click.IntRange(50, 100),
              default=fit_mod.DEFAULT_VRAM_PERCENT, show_default=True,
              help="Cap usable VRAM at this % of total; the rest is left for "
                   "the desktop (DWM, browsers, multi-monitor framebuffers). "
                   "100 disables the cap.")
@click.option("--headroom-mb", type=int, default=fit_mod.DEFAULT_HEADROOM_MB, show_default=True)
@click.option("--embedding-vram-mb", type=click.IntRange(min=0), default=None,
              help="Measured Chroma embedding GPU overhead in MiB (for accelerator-backed ONNX).")
@click.option("--spare-ctx", is_flag=True,
              help="Allow context growth above floors (otherwise stay at floors).")
@click.option("--host", "base_url", default=None, help="Ollama base URL (default: from app.yaml).")
@click.option("--yes", is_flag=True, help="Actually run (otherwise prints the plan of action).")
@click.option("--force", is_flag=True, help="Proceed even with models loaded / jobs running.")
@click.option("--dry-run", is_flag=True, help="Print what would happen; touch nothing.")
@click.option("--prompt-log", type=click.Path(path_type=Path), default=None,
              help="Prompt-log JSONL for context floors (default: CORA_TRACE_FILE or data/llm_traces.jsonl).")
def optimize(vram_mb, vram_percent, headroom_mb, embedding_vram_mb, spare_ctx, base_url,
             yes, force, dry_run, prompt_log):
    """Measure the host and write a routing plan (spec §8)."""
    config = AppConfig.from_file(Path("./config/app.yaml"))
    ollama_cfg = (config.providers or {}).get("ollama")
    url = base_url or getattr(ollama_cfg, "base_url", "") or "http://localhost:11434"
    state = OllamaState(url)
    outcome = run_optimize(
        state=state, config=config, base_url=url,
        vram_mb=vram_mb, vram_percent=vram_percent, headroom_mb=headroom_mb,
        spare_ctx=spare_ctx,
        baseline_reader=fit_mod.nvidia_used_mb,
        embedding_mb=embedding_vram_mb,
        prompt_log=prompt_log,
        dry_run=dry_run, force=force, assume_yes=yes,
    )
    if outcome.refused or (outcome.plan is None and not dry_run):
        raise SystemExit(1)


@cli.command("compile")
@click.option("--from-measurements", "measurements_path", is_flag=False,
              flag_value="auto", default=None,
              type=click.Path(path_type=Path),
              help="Rebuild from saved measurements (no host access); "
                   "optionally pass an explicit path.")
@click.option("--host", "base_url", default=None,
              help="Ollama base URL (default: from app.yaml).")
def compile_cmd(measurements_path, base_url):
    """Rebuild a plan from measurements + current overrides."""
    config = AppConfig.from_file(Path("./config/app.yaml"))
    ollama_cfg = (config.providers or {}).get("ollama")
    url = base_url or getattr(ollama_cfg, "base_url", "") or "http://localhost:11434"
    _default = Path("./data/routing") / host_id(url) / MEASUREMENTS_NAME
    path = (_default if measurements_path is None
            or str(measurements_path) in ("auto", ".", "")
            else Path(measurements_path))
    data = load_measurements(path)
    if data is None:
        click.echo(f"No usable measurements at {path} — run optimize first.", err=True)
        raise SystemExit(1)
    from src.llm.model_routing.profiler.bench import ModelBench
    benches = {m: ModelBench(**b) for m, b in (data.get("benches") or {}).items()}
    bindings = {n: ProfileBinding(**b) for n, b in (data.get("bindings") or {}).items()}
    gates = {}
    for key, g in (data.get("gates") or {}).items():
        profile, _, candidate = key.partition("|")
        gates[(profile, candidate)] = GateResult(**g)
    fit_data = data.get("fit") or {}
    ctx = {m: int(c) for m, c in (fit_data.get("ctx") or {}).items()}
    floors = {m: int(f.get("tokens", 4096)) for m, f in (data.get("floors") or {}).items()}
    accept = build_accept_lists(
        bindings=bindings,
        homes={n: b.model for n, b in bindings.items()},
        resident_ctx=ctx,
        benches=benches, floors=floors, gates=gates,
        caps=_caps_from_measurements(data),
    )
    image_accept = build_accept_lists(
        bindings=bindings,
        homes={n: b.model for n, b in bindings.items()},
        resident_ctx=ctx,
        benches=benches, floors=floors, gates=gates,
        caps=_caps_from_measurements(data), images=True,
    )
    homes = {n: b.model for n, b in bindings.items()}
    analysis_candidates = {
        item["model"] for item in accept.get("analysis", {}).get("decision", [])
    }
    synthesis_home = homes.get("synthesis")
    workhorse = (synthesis_home if synthesis_home in analysis_candidates
                 else homes.get("analysis") or synthesis_home)
    cold_start = {}
    if synthesis_home and synthesis_home in analysis_candidates:
        cold_start = {
            "profile": "analysis", "step_kind": "decision",
            "model": synthesis_home,
            "seconds_saved": round(float(benches.get(synthesis_home).load_s or 0.0), 2)
            if benches.get(synthesis_home) else 0.0,
            "ctx": ctx.get(synthesis_home)
            or floors.get(synthesis_home, fit_mod.DEFAULT_CTX_FLOOR),
        }
    digests = dict((data.get("fit") or {}).get("digests") or {})
    plan = compile_plan(
        host=data.get("host") or {}, bindings=bindings,
        homes=homes,
        resident_ctx=ctx, benches=benches, floors=floors,
        accept_lists=accept, digests=digests,
        profiles_hash=str((data.get("host") or {}).get("profiles_hash", "")),
        warnings=["compiled from measurements — no host verification"],
        image_accept_lists=image_accept,
        workhorse=workhorse,
        cold_start=cold_start,
    )
    plan = apply_compile_overrides(plan, OverrideFile().current())
    _write_outputs(url, plan, None, click.echo)
    # Refresh the model metrics CSV from the same measurements (file-only;
    # measurements.json itself is left untouched so a compile from an
    # explicit --from-measurements path cannot overwrite the canonical one).
    write_model_metric_csv(Path("./data/routing") / host_id(url), data,
                           report=click.echo)


def _caps_from_measurements(data: Mapping[str, Any]) -> dict[str, dict[str, bool]]:
    """Capabilities captured at optimize time (§17: measurements carry
    ``caps``); absent in pre-§17 files → strict empty (conservative)."""
    return {m: dict(c) for m, c in (data.get("caps") or {}).items()}


@cli.command()
def show():
    """Print the effective plan with planned/overridden badges."""
    from src.config import AppConfig
    config = AppConfig.from_file(Path("./config/app.yaml"))
    ollama_cfg = (config.providers or {}).get("ollama")
    url = getattr(ollama_cfg, "base_url", "") or "http://localhost:11434"
    path = default_plan_path(url)
    raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if raw is None:
        click.echo("No plan yet — run: python -m src.llm.model_routing optimize --yes")
        return
    installed = OllamaState(url).installed()
    plan = load_plan(path, installed=installed)
    if plan is None:
        click.echo(f"Plan at {path} is unusable (see warnings above) — legacy routing.", err=True)
        return
    effective = apply_overrides(plan, OverrideFile().current(), installed=installed)
    p = effective.plan
    badge = effective.overridden_keys
    verified_resident = {
        normalize_model(str(model))
        for model in raw.get("verified_resident_set", raw.get("resident_set", []))
    }
    resident_changed = set(p.resident_set) != verified_resident
    resident_badge = " (overridden)" if "resident_set" in badge or resident_changed else ""
    click.echo(f"Host {p.host_id}  resident: "
               f"{', '.join(p.resident_set) or '(none)'}{resident_badge}")
    if resident_changed:
        click.echo("UNVERIFIED OVERRIDE: resident_set differs from the optimizer-verified set")
    if p.workhorse:
        click.echo(f"Workhorse candidate (advisory): {p.workhorse}")
    if p.cold_start:
        click.echo("Cold-start candidate (advisory; runtime honors profile homes): "
                   + json.dumps(p.cold_start, sort_keys=True))
    for name, entry in sorted(p.profiles.items()):
        home_mark = " (overridden)" if f"profiles.{name}.home" in badge else ""
        click.echo(f"  {name:<16} → {entry.home}{home_mark}")
        for kind, items in sorted(entry.accept_resident.items()):
            for item in items:
                click.echo(f"      {kind:<8} via {item.model} "
                           f"[{item.scope}, margin {item.margin_s:.1f}s, gate {item.gate}]")
    simulation_plan = _plan_dict(p)
    click.echo("Turn simulation (starting empty):")
    _print_simulation(simulation_plan)
    warm_start = p.workhorse or (p.resident_set[0] if p.resident_set else None)
    click.echo(f"Turn simulation (steady state, starting {warm_start or 'empty'}):")
    steady_plan = simulate_turn(simulation_plan, start_model=warm_start)
    _print_simulation(simulation_plan, start_model=warm_start)
    no_plan_entry = p.profiles.get("synthesis") or p.profiles.get("analysis")
    no_plan_warm = no_plan_entry.home if no_plan_entry else warm_start
    steady_baseline = simulate_turn(
        simulation_plan, start_model=no_plan_warm, use_plan=False,
    )
    click.echo(_simulation_summary("steady turn", steady_plan, steady_baseline))
    click.echo(typical_turn_summary(simulation_plan))
    # Refresh the model metrics CSV from saved measurements (no host access).
    data = load_measurements(path.parent / MEASUREMENTS_NAME)
    if data is not None:
        write_model_metric_csv(path.parent, data, report=click.echo)


def _print_simulation(
    plan: Mapping[str, Any], *, start_model: str | None = None,
    sequence: list[str] | None = None, vram_mb: int | None = None,
) -> None:
    result = simulate_turn(plan, start_model=start_model, sequence=sequence,
                          vram_mb=vram_mb)
    for event in result["events"]:
        swap = f"swap ~{event['swap_seconds']:.1f}s" if event["swap"] else "no swap"
        click.echo(f"  {event['profile']:<10} {event['kind']:<8} → "
                   f"{event['model']}@{event['ctx']} "
                   f"[{event['reason']}, load {event['load_seconds']:.1f}s, {swap}; "
                   f"loaded: {', '.join(event['loaded_after']) or '(none)'}]")


def _simulation_summary(label: str, planned: Mapping[str, Any],
                        baseline: Mapping[str, Any]) -> str:
    return (f"{label}: {planned['swaps']} swap(s), "
            f"{planned['swap_seconds']:.1f}s under plan vs "
            f"{baseline['swaps']} swap(s), "
            f"{baseline['swap_seconds']:.1f}s with no plan; cumulative load time "
            f"{planned['load_seconds']:.1f}s vs {baseline['load_seconds']:.1f}s")


def _plan_dict(plan) -> dict[str, Any]:
    """RoutingPlan → the dict shape transition_matrix expects."""
    return {
        "host": dict(plan.host),
        "profiles": {
            name: {
                "home": entry.home,
                "accept_resident": {
                    kind: [asdict(item) for item in items]
                    for kind, items in entry.accept_resident.items()
                },
                "accept_resident_images": {
                    kind: [asdict(item) for item in items]
                    for kind, items in entry.accept_resident_images.items()
                },
            }
            for name, entry in plan.profiles.items()
        },
        "stats": {m: dict(v) for m, v in plan.stats.items()},
        "resident_set": list(plan.resident_set),
        "ctx": dict(plan.ctx),
        "workhorse": plan.workhorse,
        "cold_start": dict(plan.cold_start),
    }


@cli.command()
@click.option("--strict", is_flag=True,
              help="Fail (exit 2) when local analysis and synthesis homes are not co-resident.")
def verify(strict):
    """Check the plan against the live host.

    Verify installation, digests, residency, and context limits. Report when
    local analysis and synthesis homes are not co-resident; ``--strict``
    makes that residency trade-off a verification failure.
    """
    config = AppConfig.from_file(Path("./config/app.yaml"))
    ollama_cfg = (config.providers or {}).get("ollama")
    url = getattr(ollama_cfg, "base_url", "") or "http://localhost:11434"
    state = OllamaState(url)
    path = default_plan_path(url)
    installed = state.installed() or {}
    plan = load_plan(path, installed=installed)
    if plan is None:
        click.echo("No usable plan to verify.", err=True)
        raise SystemExit(1)
    # Effective view: the user's overrides decide what runtime will use.
    from src.llm.model_routing.plan import RoutingPlan
    effective_result = apply_overrides(
        plan, OverrideFile().current(), installed=installed
    )
    effective = effective_result.plan
    ok = True
    expected_resident = set(plan.verified_resident_set or plan.resident_set)
    resident_changed = set(effective.resident_set) != expected_resident
    if resident_changed:
        click.echo("OVERRIDE ERROR [resident_set]: effective residency differs "
                   "from the set verified by optimize; verifying the override now.")
    for model, digest in plan.digests.items():
        live = str((installed.get(model) or {}).get("digest", ""))
        if digest and live and digest != live:
            click.echo(f"STALE: {model} digest changed — re-run optimize")
            ok = False
    fits = {
        model: fit_mod.ModelFit(model=model, ctx=effective.ctx[model], size_mb=0)
        for model in effective.resident_set if model in effective.ctx
    }
    missing_ctx = set(effective.resident_set) - set(fits)
    for model in sorted(missing_ctx):
        key = "resident_set" if resident_changed else "ctx"
        click.echo(f"OVERRIDE ERROR [{key}]: {model} has no planned context; "
                   "residency cannot be verified.")
        ok = False
    if effective.resident_set and not fits:
        click.echo("OVERRIDE ERROR [resident_set]: no model has a verifiable context.")
        ok = False
    if (resident_changed and not effective.resident_set
            and expected_resident):
        click.echo("OVERRIDE ERROR [resident_set]: override removed every resident "
                   "model; nothing can be verified.")
        ok = False
    passed, warnings = fit_mod.verify_residency(state, fits, discrete_budget=True)
    for warning in warnings:
        ctx_keys = sorted(key for key in effective_result.overridden_keys
                      if key.startswith("ctx."))
        prefix = ("OVERRIDE ERROR [resident_set]: " if resident_changed
                else f"OVERRIDE ERROR [{ctx_keys[0]}]: " if ctx_keys
                else "  ! ")
        click.echo(prefix + warning)
    if not passed:
        ok = False
    workhorse = effective.workhorse
    if workhorse and workhorse not in fits:
        cold = effective.cold_start or {}
        wh_ctx = effective.ctx.get(workhorse) or (
            cold.get("ctx") if cold.get("model") == workhorse else None
        )
        if not wh_ctx:
            click.echo(f"OVERRIDE ERROR [ctx]: workhorse {workhorse} has no planned "
                       "context; cold start cannot be verified.")
            ok = False
        else:
            wh_fits = {workhorse: fit_mod.ModelFit(model=workhorse, ctx=int(wh_ctx), size_mb=0)}
            wh_passed, wh_warnings = fit_mod.verify_residency(state, wh_fits, discrete_budget=True)
            for warning in wh_warnings:
                click.echo(f"  ! workhorse: {warning}")
            if not wh_passed:
                click.echo(f"WORKHORSE: {workhorse} did not stay fully in VRAM at ctx {wh_ctx}.")
                ok = False
    # §17.5 residency trade-off check.
    residency_tradeoff = False
    _, all_models = local_bindings(config)
    local_text = {
        n for n, (provider, _) in all_models.items()
        if provider == "ollama" and n in ("analysis", "synthesis")
    }
    resident = set(effective.resident_set)
    if local_text == {"analysis", "synthesis"}:
        homes = {
            normalize_model(effective.profiles[n].home)
            for n in local_text if n in effective.profiles
        }
        if not homes <= resident:
            missing_homes = ", ".join(sorted(homes - resident))
            cold_start = effective.cold_start
            if workhorse and cold_start.get("model") == workhorse:
                cold_route = (f" Workhorse candidate: {workhorse}; runtime still starts "
                              "each request on its configured profile home.")
            elif workhorse:
                cold_route = f" Workhorse candidate: {workhorse}."
            else:
                cold_route = " Requests for a nonresident home may need a model load."
            click.echo("RESIDENCY TRADE-OFF: analysis and synthesis homes are not "
                       f"both resident; missing: {missing_homes}.{cold_route}")
            residency_tradeoff = True
    native_caps = native_context_caps(state, effective.ctx, ModelProfileStore(path.parent.parent.parent / "nonexistent"))
    for model, ctx_value in effective.ctx.items():
        ceiling = native_caps.get(model)
        if ceiling and ctx_value > ceiling:
            click.echo(f"⚠ num_ctx {ctx_value} for {model} exceeds its native "
                       f"ceiling {ceiling} — re-run optimize.")
            ok = False
    if ok and not residency_tradeoff:
        loaded = "resident set and workhorse load" if workhorse else "resident set loads"
        click.echo(f"Plan verified: models installed, digests match, {loaded} "
                   "fully in VRAM, ctx within native caps.")
    elif strict:
        click.echo("Verification FAILED (--strict).", err=True)
        raise SystemExit(2)
    elif not ok:
        click.echo("Verification found problems (see above).", err=True)
        raise SystemExit(1)
    else:
        click.echo("Plan verified with residency trade-off noted; use --strict to fail on it.")


@cli.command()
@click.option("--log", "log_path", type=click.Path(path_type=Path), default=None,
              help="JSONL trace to replay (defaults to the configured prompt log).")
@click.option("--vram-mb", type=click.IntRange(min=1), default=None,
              help="Simulate a different total VRAM size (uses the plan's reserve and cap).")
def simulate(log_path, vram_mb):
    """Simulate the plan's turn choices from empty and steady-state hosts."""
    config = AppConfig.from_file(Path("./config/app.yaml"))
    ollama_cfg = (config.providers or {}).get("ollama")
    url = getattr(ollama_cfg, "base_url", "") or "http://localhost:11434"
    path = default_plan_path(url)
    plan = load_plan(path)
    if plan is None:
        click.echo("No usable plan to simulate.", err=True)
        raise SystemExit(1)
    raw_overrides = OverrideFile().current()
    effective = apply_overrides(plan, raw_overrides).plan
    plan_data = _plan_dict(effective)
    trace_path = Path(log_path) if log_path else resolve_trace_path(None)
    sequence: list[str] = []
    if trace_path and trace_path.exists():
        for line in trace_path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            label = str(record.get("output_label") or record.get("label") or "")
            if label in effective.profiles and label not in PLANNING_EXCLUDED_NAMES:
                sequence.append(label)
    if not sequence:
        sequence = ["analysis", "synthesis", "analysis"]
        click.echo("No profile calls found in the prompt log; using the canonical turn.")
    else:
        click.echo(f"Replaying {len(sequence)} profile call(s) from {trace_path}.")
    click.echo("Starting empty:")
    if vram_mb is not None:
        click.echo(f"Simulated total VRAM: {vram_mb} MB")
    planned = simulate_turn(plan_data, sequence=sequence, vram_mb=vram_mb)
    baseline = simulate_turn(plan_data, use_plan=False, sequence=sequence,
                             vram_mb=vram_mb)
    _print_simulation(plan_data, sequence=sequence, vram_mb=vram_mb)
    click.echo(_simulation_summary("Simulation summary", planned, baseline))
    warm_start = effective.workhorse or (
        effective.resident_set[0] if effective.resident_set else None
    )
    click.echo(f"Steady state (starting {warm_start or 'empty'}):")
    steady_plan = simulate_turn(plan_data, start_model=warm_start,
                                sequence=sequence, vram_mb=vram_mb)
    _print_simulation(plan_data, start_model=warm_start, sequence=sequence,
                      vram_mb=vram_mb)
    no_plan_warm = (effective.profiles["synthesis"].home
                    if "synthesis" in effective.profiles else warm_start)
    steady_baseline = simulate_turn(
        plan_data, start_model=no_plan_warm, use_plan=False, sequence=sequence,
        vram_mb=vram_mb,
    )
    click.echo(_simulation_summary("Steady-state summary", steady_plan, steady_baseline))


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
