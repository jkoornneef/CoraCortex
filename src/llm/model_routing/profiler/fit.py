"""Context and resident-set search (plan Phase 5, TASK-041; spec §8 stage 3).

The decision core of the optimizer: given measured footprints, per-model
context floors and a VRAM budget, pick the largest contexts that let a
candidate model set co-reside — then verify that claim empirically on
the real host.

Generality contract (REQ-008/009/010), enforced in design:

* **No vendor assumptions.** The budget ladder is: explicit ``--vram-mb``
  flag → ``nvidia-smi`` (only when the host is local AND the tool exists;
  it simply reports nothing on AMD/Apple/Intel machines) → **empirical
  probe as a first-class path** — load models until eviction is observed.
  Every hardware ends up with a usable budget or a clearly-marked
  empirical one.  Nothing here errors because a vendor tool is absent.
* **No model assumptions.** Candidate sets derive from the caller's
  LOCAL bindings; footprint math is generic linear interpolation of the
  measured points.
* **The empirical verification pass is the final authority** (spec §8):
  predicted fit means nothing until the models were actually loaded
  together and none evicted.  On hosts without a discrete budget the
  offload rule is not applied (REQ-010) — the cost test governs later.

Candidate sets, in the SPEC's priority order (user-confirmed): the
interactive analysis+synthesis pair first, the pair + vision_ingest
second, analysis alone third, none last.  Background ingest residency is
a bonus; it never squeezes the interactive pair.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping


def _floor_attempts(
    models: Iterable[str], floors: Mapping[str, FloorInfo],
) -> list[dict[str, int]]:
    """Default floors first, then guessed floors down to 4096.

    Logged p95 floors (`hard_floor`) never move. Each guessed floor's
    first retry is 0.75x rounded down to a 1024-token boundary, then
    descends by 1024 to the minimum.
    """
    canonical = list(dict.fromkeys(normalize_model(m) for m in models))
    base: dict[str, int] = {}
    starts: dict[str, int] = {}
    minima: dict[str, int] = {}
    for model in canonical:
        info = floors.get(model, FloorInfo(DEFAULT_CTX_FLOOR, True))
        base[model] = _round_ctx_up(info.tokens)
        hard_floor = _round_ctx_up(info.hard_floor) if info.hard_floor else 0
        minimum = max(4096, hard_floor)
        minima[model] = min(base[model], minimum)
        starts[model] = max(
            minima[model], (base[model] * 3 // 4 // _CTX_STEP) * _CTX_STEP,
        ) if info.used_default else base[model]

    attempts = [base]
    for offset in range(32):
        candidate = {
            model: max(minima[model], starts[model] - offset * _CTX_STEP)
            if starts[model] < base[model] else base[model]
            for model in canonical
        }
        if candidate == attempts[-1]:
            break
        attempts.append(candidate)
    return attempts
from src.llm.model_routing.ollama_state import normalize_model

logger = logging.getLogger(__name__)

_MB = 1024 * 1024

#: Default context floor when no prompt logs exist (spec §8) — recorded
#: as a default in the plan warnings, never silently.
DEFAULT_CTX_FLOOR = 4096
#: Tokens ≈ chars/4 proxy for log-derived floors (chars is what the
#: trace sink records; see docs/routing/RECON.md §6).
_CHARS_PER_TOKEN = 4
#: Prefill safety margin above the observed p95 (spec §8).
FLOOR_MARGIN_TOKENS = 256
#: Growth granularity when distributing leftover budget (ctx units).
_CTX_STEP = 1024
#: Hard cap when the host reports no native context ceiling.
_NATIVE_CAP_FALLBACK = 131072
#: Default desktop/display headroom (spec §8; configurable, small cards
#: may want less).
DEFAULT_HEADROOM_MB = 1024
#: Cap usable VRAM at this percentage of the GPU total (CLI default).
#: Desktop consumers — DWM composition, browsers, multi-monitor
#: framebuffers — hold real VRAM the moment Ollama reaches for the
#: models; a sum-of-sizes budget that ignores them passes arithmetic
#: and fails live verification (pair evicted at floors, 2026-10-10).
#: 100 disables the cap; headroom still applies.
DEFAULT_VRAM_PERCENT = 80

# ── Spec §17 (takes precedence over §8/§9 where they conflict) ──────────
#: Context growth steps relative to the floor (§17.1.2).
CTX_STEPS = (1.0, 1.5, 2.0)
#: Global context cap; a profile may lower it via its routing metadata
#: (§17.1.2: ``min(native_ctx, ctx_cap)``, cap defaults 16384).
DEFAULT_CTX_CAP = 16384
#: Slack kept under the budget at every step (§17.1.2).
SLACK_MB = 512
#: Per-profile floor defaults when no prompt logs exist (§17.2).
DEFAULT_PROFILE_FLOORS: dict[str, int] = {
    "analysis": 6144,
    "sensitive": 4096,
    "synthesis": 8192,
    "reasoning": 16384,
    "reasoning_strong": 16384,
    "vision": 8192,
    "vision_ingest": 4096,
}
#: Profiles never planned, benched, or loaded (§17.3).  They resolve
#: exactly as today (spec §3).
PLANNING_EXCLUDED: frozenset[str] = frozenset({"speech", "video"})


# ---------------------------------------------------------------------------
# Budget detection — the vendor-neutral ladder
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Budget:
    """What may be occupied at once, and how that was determined.

    ``usable_mb`` is the *lesser* of two caps: total minus reserve, and
    ``percent`` of the total (desktop consumers — DWM, browsers,
    multi-monitor framebuffers — keep a slice no plan may take).

    The reserve is the MEASURED baseline (``baseline_mb`` —
    ``nvidia-smi`` memory.used with every Ollama model unloaded, spec
    §18.1.2) when available, else the assumed ``headroom_mb``.
    """

    total_mb: int                       # usable = min(total − reserve, percent)
    headroom_mb: int
    source: str                         # flag | nvidia-smi | empirical
    gpu: str = ""                       # description when known, else ""
    percent: int | None = None          # 50–100; None = no percent cap
    baseline_mb: int | None = None      # measured desktop usage, else None
    embedding_mb: int = 0                # fixed GPU embedder overhead, if measured

    @property
    def reserve_mb(self) -> int:
        return self.baseline_mb if self.baseline_mb is not None else self.headroom_mb

    @property
    def usable_mb(self) -> int:
        usable = max(0, self.total_mb - self.reserve_mb - self.embedding_mb)
        if self.percent is not None and self.total_mb > 0:
            usable = min(usable, self.total_mb * self.percent // 100)
        return usable


def _is_local(base_url: str) -> bool:
    host = str(base_url or "").split("//")[-1].split(":")[0].strip().lower()
    return host in ("", "localhost", "127.0.0.1", "::1")


def nvidia_total_mb() -> tuple[int, str] | None:
    """(total_mb, gpu_name) from nvidia-smi, or None.

    Absence of the tool, absence of a GPU, or any failure all return
    None — this is one rung on the ladder, not a requirement.  It sees
    NVIDIA hardware only by nature; AMD/Apple/Intel hosts fall to the
    empirical rung.
    """
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        result = subprocess.run(
            [exe, "--query-gpu=name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
    except Exception:  # noqa: BLE001 — a broken tool is simply absent
        return None
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[1].isdigit() and int(parts[1]) > 0:
            return int(parts[1]), parts[0]
    return None


def nvidia_used_mb() -> int | None:
    """``memory.used`` (MB) from nvidia-smi, or None.

    Spec §18.1.2: the desktop baseline (DWM, browsers, monitors) is
    MEASURED, not assumed — call it with every Ollama model unloaded.
    Same vendor scoping as :func:`nvidia_total_mb`.
    """
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        result = subprocess.run(
            [exe, "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
    except Exception:  # noqa: BLE001
        return None
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        value = line.strip()
        if value.isdigit():
            return int(value)
    return None


def detect_budget(
    base_url: str,
    *,
    vram_mb: int | None = None,
    headroom_mb: int = DEFAULT_HEADROOM_MB,
    vram_percent: int | None = None,
    baseline_mb: int | None = None,
    embedding_mb: int = 0,
) -> Budget:
    """The budget ladder: flag → nvidia-smi (local only) → empirical.

    ``vram_percent`` (when given) caps usable VRAM at that percentage of
    the total on every rung; None leaves the cap off (reserve only).
    ``baseline_mb`` — the MEASURED desktop usage (§18.1.2) — replaces
    the assumed ``headroom_mb`` when the caller could measure it.

    This function never returns None; the empirical rung is chosen by the
    caller when this returns ``source="empirical"`` with a sentinel, so
    the decision trail is explicit in the plan.
    """
    if vram_mb is not None and vram_mb > 0:
        return Budget(total_mb=int(vram_mb), headroom_mb=headroom_mb,
                      source="flag", percent=vram_percent,
                      baseline_mb=baseline_mb, embedding_mb=embedding_mb)
    if _is_local(base_url):
        detected = nvidia_total_mb()
        if detected is not None:
            total, gpu = detected
            return Budget(total_mb=total, headroom_mb=headroom_mb,
                          source="nvidia-smi", gpu=gpu, percent=vram_percent,
                          baseline_mb=baseline_mb, embedding_mb=embedding_mb)
    return Budget(total_mb=0, headroom_mb=headroom_mb, source="empirical",
                      percent=vram_percent, baseline_mb=baseline_mb,
                      embedding_mb=0)


# ---------------------------------------------------------------------------
# Context floors — from logs, or an honest default
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FloorInfo:
    tokens: int
    used_default: bool
    hard_floor: int | None = None


def _round_ctx_up(tokens: int) -> int:
    tokens = max(1, int(tokens))
    return ((tokens + _CTX_STEP - 1) // _CTX_STEP) * _CTX_STEP


def context_floors(
    model_profiles: Mapping[str, Iterable[str]],
    *,
    trace_path: Path | str | None = None,
    expected_out: Mapping[str, int] | None = None,
    defaults: Mapping[str, int] | None = None,
    default: int = DEFAULT_CTX_FLOOR,
) -> dict[str, FloorInfo]:
    """Per-model context floor: max over its profiles of (p95 logged
    prompt tokens + output + margin), else the PER-PROFILE default
    (§17.2) — never one global value.  A model bound to several profiles
    takes the highest floor among them.  ``used_default`` is per-model
    (any label falling back marks it)."""
    expected_out = expected_out or {}
    defaults = dict(DEFAULT_PROFILE_FLOORS) | dict(defaults or {})
    per_label: dict[str, list[int]] = {}
    path = Path(trace_path) if trace_path else None
    if path is not None and path.exists():
        import json
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            label = str(record.get("label") or "")
            tokens = record.get("prompt_tokens")
            chars = record.get("prompt_chars")
            if label and isinstance(tokens, (int, float)) and tokens > 0:
                per_label.setdefault(label, []).append(int(tokens))
            elif label and isinstance(chars, (int, float)) and chars > 0:
                per_label.setdefault(label, []).append(
                    int(chars) // _CHARS_PER_TOKEN
                )

    floors: dict[str, FloorInfo] = {}
    for model, labels in model_profiles.items():
        canonical = normalize_model(model)
        best: FloorInfo | None = None
        hard_floor = 0
        for label in labels:
            observed = per_label.get(label, [])
            out = int(expected_out.get(label, 0) or 0)
            if observed:
                observed.sort()
                # Nearest-rank p95.
                p95 = observed[min(len(observed) - 1, max(0, int(len(observed) * 0.95)))]
                floor_tokens = max(p95 + out + FLOOR_MARGIN_TOKENS, 1024)
                info = FloorInfo(tokens=floor_tokens, used_default=False)
                hard_floor = max(hard_floor, floor_tokens)
            else:
                info = FloorInfo(
                    tokens=defaults.get(label, default), used_default=True,
                )
            if best is None or info.tokens > best.tokens:
                best = info
        selected = best or FloorInfo(tokens=default, used_default=True)
        rounded_floor = _round_ctx_up(max(selected.tokens, hard_floor))
        floors[canonical] = FloorInfo(
            tokens=rounded_floor,
            used_default=selected.used_default,
            hard_floor=_round_ctx_up(hard_floor) if hard_floor else None,
        )
    return floors


# ---------------------------------------------------------------------------
# Empirical budget — first-class path (REQ-009)
# ---------------------------------------------------------------------------

def probe_budget_empirically(
    state: Any,
    models: Iterable[str],
    *,
    floor_ctx: int,
    keep_alive: Any = "10m",
    headroom_mb: int = DEFAULT_HEADROOM_MB,
    vram_percent: int | None = None,  # noqa: ARG001 — deliberately unused
    embedding_mb: int = 0,
) -> Budget:
    """Load models one by one until eviction is observed (spec §8).

    The measured sum of the co-resident models IS the budget estimate —
    deliberately conservative (no slack invented), marked
    ``source="empirical"`` so the plan and ``show`` say how it was
    derived.  Works identically on AMD, Apple, Intel and CPU-only hosts.

    No percentage cap applies here: the eviction boundary was measured
    WITH the desktop's DWM/browser/monitor consumers already competing
    for VRAM — unlike ``nvidia-smi``'s idle total, which cannot see them.
    """
    from src.llm.model_routing.profiler.bench import bench_footprint

    loaded: list[tuple[str, int]] = []
    total = 0
    for model in dict.fromkeys(normalize_model(m) for m in models):
        point = bench_footprint(state, model, floor_ctx, keep_alive=keep_alive)
        if point is None:
            continue
        snapshot = state.snapshot() or {}
        evicted = [name for name, _ in loaded if name not in snapshot]
        if evicted:
            logger.info(
                "[fit] Empirical budget: %s evicted %s — budget ≈ %d MB",
                model, ", ".join(evicted), total,
            )
            state.unload(model)
            # Estimate includes only what stayed resident.
            return Budget(total_mb=total, headroom_mb=headroom_mb, source="empirical",
                          embedding_mb=embedding_mb)
        loaded.append((model, point.size_mb))
        total += point.size_mb
    return Budget(total_mb=total, headroom_mb=headroom_mb, source="empirical",
                  embedding_mb=embedding_mb)


# ---------------------------------------------------------------------------
# Two-point interpolation (spec §8: measure floor + one higher, interpolate)
# ---------------------------------------------------------------------------

def interpolate_max_ctx(low: Any, high: Any, budget_mb: int) -> int:
    """Largest ctx whose footprint fits *budget_mb*, from two points.

    ``low``/``high`` are ``FootprintPoint``s.  Degenerate slopes (no
    measurable growth — weights dominate) fall back to a generous
    multiple of the low ctx: if 4x the context costs nothing extra, the
    cap is the model's native ceiling, not the budget.
    """
    if high.ctx <= low.ctx or high.size_mb < low.size_mb:
        low, high = high, low  # tolerate reversed input
    if budget_mb <= low.size_mb:
        return low.ctx
    if high.size_mb == low.size_mb:
        return min(high.ctx * 4, _NATIVE_CAP_FALLBACK)
    per_ctx = (high.size_mb - low.size_mb) / (high.ctx - low.ctx)
    grown = low.ctx + int((budget_mb - low.size_mb) / per_ctx)
    return max(low.ctx, grown)


# ---------------------------------------------------------------------------
# Fit search
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelFit:
    model: str
    ctx: int
    size_mb: int


@dataclass(frozen=True)
class FitResult:
    resident: tuple[str, ...]
    ctx: dict[str, int]
    fits: dict[str, ModelFit] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    candidate_index: int = 3          # 0..3; 3 = nothing fits (legacy)
    budget: Budget | None = None
    #: Spec §17.5: one entry per set tried — models, contexts, summed
    #: measured size vs budget, verification result, rejection reason.
    trace: tuple[dict, ...] = ()


def _candidate_sets(
    analysis: str | None,
    synthesis: str | None,
    vision_ingest: str | None,
) -> list[tuple[str, ...]]:
    """SPEC §8 order: pair → pair+vision_ingest → analysis → none.

    Deduplicated; cloud-bound profiles arrive as None (caller filters).
    """
    pair = tuple(dict.fromkeys(m for m in (analysis, synthesis) if m))
    with_vision = tuple(
        dict.fromkeys(pair + ((vision_ingest,) if vision_ingest else ()))
    )
    sets = [pair, with_vision]
    if len(pair) < 2:
        # No pair to protect — don't present the same set twice.
        sets = [pair]
    if analysis:
        sets.append((analysis,))
    sets.append(())
    # Dedupe consecutive identical sets (e.g. vision_ingest == synthesis
    # model).  The terminal empty set ("nothing fits") must survive — it
    # is the branch that produces the legacy-routing result.
    deduped: list[tuple[str, ...]] = []
    for candidate in sets:
        if not deduped or deduped[-1] != candidate:
            deduped.append(candidate)
    return deduped or [()]


def fit_set(
    state: Any,
    models: Iterable[str],
    floors: Mapping[str, FloorInfo],
    budget_mb: int,
    *,
    points: Mapping[str, tuple[Any, Any]],
    native_caps: Mapping[str, int] | None = None,
    keep_alive: Any = "10m",
    grow: bool = True,
) -> tuple[dict[str, ModelFit] | None, list[str]]:
    """Largest contexts at which *models* co-reside within *budget_mb*.

    ``points`` maps model → (low FootprintPoint, high FootprintPoint) —
    the two measurement passes from bench.py.  Returns ``(fits, warnings)``
    or ``(None, warnings)`` when the set cannot fit even at its floors.

    Growth rule: a uniform Δctx over the set (total footprint is linear
    in ctx, so Δ = remaining / Σslope), capped by each model's native
    ceiling; leftover budget then goes round-robin in ``_CTX_STEP``
    increments.  Deterministic and model-agnostic.
    """
    warnings: list[str] = []
    canonical = list(dict.fromkeys(normalize_model(m) for m in models))
    native_caps = native_caps or {}

    floors_mb: dict[str, int] = {}
    slopes: dict[str, float] = {}
    caps: dict[str, int] = {}
    for model in canonical:
        low, high = points[model]
        # The low point is measured AT the model's floor ctx by
        # construction of the bench plan; its size anchors the line.
        floors_mb[model] = low.size_mb
        floor_tokens = floors[model].tokens if model in floors else DEFAULT_CTX_FLOOR
        if high.ctx != low.ctx and high.size_mb >= low.size_mb:
            slopes[model] = (high.size_mb - low.size_mb) / (high.ctx - low.ctx)
        else:
            slopes[model] = 0.0
        caps[model] = min(int(native_caps.get(model, _NATIVE_CAP_FALLBACK)),
                          max(floor_tokens * 16, _CTX_STEP))

    total_floor = sum(floors_mb.values())
    if total_floor > budget_mb:
        warnings.append(
            f"set {', '.join(canonical)} needs {total_floor} MB at floors, "
            f"budget is {budget_mb} MB — does not fit"
        )
        return None, warnings

    ctxs = {m: (floors[m].tokens if m in floors else DEFAULT_CTX_FLOOR) for m in canonical}
    if not grow:
        # Floor-only mode: the verification-retry path (a grown set that
        # failed empirical verification gets one honest second chance at
        # its guaranteed-at-floors contexts before the set is abandoned).
        fits = {
            m: ModelFit(model=m, ctx=ctxs[m], size_mb=int(floors_mb[m]))
            for m in canonical
        }
        return fits, warnings
    slope_sum = sum(slopes.values())
    remaining = budget_mb - total_floor
    if slope_sum > 0:
        delta = int(remaining / slope_sum // _CTX_STEP * _CTX_STEP)
        if delta > 0:
            for model in canonical:
                ctxs[model] = min(ctxs[model] + delta, caps[model])
    # Greedy leftover distribution, fixed order, until nothing more fits.
    progress = True
    while progress:
        progress = False
        for model in canonical:
            if ctxs[model] >= caps[model]:
                continue
            projected = floors_mb[model] + slopes[model] * _CTX_STEP
            used = sum(
                floors_mb[m] + slopes[m] * (ctxs[m] - (floors[m].tokens if m in floors else DEFAULT_CTX_FLOOR))
                for m in canonical
            )
            if used + slopes[model] * _CTX_STEP <= budget_mb or projected <= floors_mb[model]:
                ctxs[model] += _CTX_STEP
                progress = True

    fits: dict[str, ModelFit] = {}
    for model in canonical:
        floor_tokens = floors[model].tokens if model in floors else DEFAULT_CTX_FLOOR
        size = int(floors_mb[model] + slopes[model] * (ctxs[model] - floor_tokens))
        fits[model] = ModelFit(model=model, ctx=ctxs[model], size_mb=size)
    predicted = sum(f.size_mb for f in fits.values())
    if predicted > budget_mb:
        warnings.append(
            f"interpolation overshoot for {', '.join(canonical)} "
            f"({predicted} MB > {budget_mb} MB) — verification will decide"
        )
    return fits, warnings


def verify_residency(
    state: Any,
    fits: Mapping[str, ModelFit],
    *,
    discrete_budget: bool,
    keep_alive: Any = "10m",
    progress: Callable[[str], None] | None = None,
) -> tuple[bool, list[str]]:
    """The final authority (spec §8): load the set and watch /api/ps.

    Every model must be present after a short real generation on each;
    with a discrete budget, present AND fully offloaded (REQ-010 scopes
    the offload rule to such hosts).  ``(ok, warnings)`` — a failed
    verification drops the caller to the next candidate set.  §18.4: the
    /api/ps snapshot is logged after EVERY load so the eviction trigger
    is visible.
    """
    warnings: list[str] = []
    # Least-important-first loading is the caller's ordering concern; here
    # we simply load in the given (deterministic) order.
    total = len(fits)
    for index, (model, fit) in enumerate(fits.items(), start=1):
        state.load(model, ctx=fit.ctx, keep_alive=keep_alive)
        snapshot = state.snapshot() or {}
        logger.info("[fit] ps after loading %s @%d: %s", model, fit.ctx,
                    json.dumps(snapshot, sort_keys=True, default=str))
        if progress:
            progress(f"loaded {model} ({index}/{total}); inspected /api/ps")
    for index, (model, fit) in enumerate(fits.items(), start=1):
        if state.generate(model, "OK", ctx=fit.ctx, keep_alive=keep_alive) is None:
            warnings.append(f"{model} produced no generation during verification")
        if progress:
            progress(f"generated verification prompt for {model} ({index}/{total})")

    snapshot = state.snapshot() or {}
    ok = True
    for model, fit in fits.items():
        entry = snapshot.get(model)
        if not isinstance(entry, dict):
            warnings.append(f"{model} was evicted during verification")
            ok = False
            continue
        size = entry.get("size")
        vram = entry.get("size_vram")
        if (discrete_budget and isinstance(size, (int, float))
                and isinstance(vram, (int, float)) and vram < size):
            warnings.append(
                f"{model} is partially offloaded after verification "
                f"({int(vram / _MB)} MB of {int(size / _MB)} MB in VRAM)"
            )
            ok = False
    return ok, warnings


def _size_at(low: Any, high: Any, ctx: int) -> int:
    """Linear-interpolated footprint at *ctx* from the two bench points."""
    if high.ctx <= low.ctx or high.size_mb < low.size_mb:
        low, high = high, low
    if high.ctx == low.ctx:
        return int(low.size_mb)
    per_ctx = (high.size_mb - low.size_mb) / (high.ctx - low.ctx)
    return max(0, int(low.size_mb + per_ctx * (ctx - low.ctx)))


def _capped_ctx(floor: int, step: float, native: int, cap: int) -> int:
    """floor × step, rounded down to ctx units, ≤ min(native, cap) (§17.1)."""
    raw = int(floor * step)
    rounded = max(floor, raw // _CTX_STEP * _CTX_STEP)
    return max(floor, min(rounded, native, cap))


def search(
    state: Any,
    *,
    analysis: str | None,
    synthesis: str | None,
    vision_ingest: str | None,
    floors: Mapping[str, FloorInfo],
    budget: Budget,
    points: Mapping[str, tuple[Any, Any]],
    native_caps: Mapping[str, int] | None = None,
    ctx_caps: Mapping[str, int] | None = None,
    spare_ctx: bool = False,
    keep_alive: Any = "10m",
    progress: Callable[[str], None] | None = None,
) -> FitResult:
    """Choose the resident set at floors; grow contexts only on request.

    Spec §18.1.1: context beyond the floor is not worth VRAM by default.
    ``spare_ctx=True`` opts into the earlier stepped-growth behavior,
    capped by ``min(native_ctx, ctx_cap)`` and re-verified after every
    increase.

    Every set tried — and why it was rejected — lands in ``trace``
    (§17.5) and is mirrored into plan warnings.
    """
    native_caps = native_caps or {}
    ctx_caps = ctx_caps or {}
    all_warnings: list[str] = []
    trace: list[dict] = []
    usable = budget.usable_mb

    for index, candidate in enumerate(_candidate_sets(analysis, synthesis, vision_ingest)):
        if not candidate:
            entry = {"set": (), "result": "rejected",
                     "reason": "no candidate set fits — legacy routing"}
            trace.append(entry)
            all_warnings.append(entry["reason"])
            return FitResult(resident=(), ctx={}, warnings=tuple(all_warnings),
                             candidate_index=3, budget=budget,
                             trace=tuple(trace))

        missing = [m for m in candidate if m not in points]
        if missing:
            reason = f"no benchmark data for {', '.join(missing)}"
            trace.append({"set": candidate, "result": "rejected", "reason": reason})
            all_warnings.append(reason)
            continue

        # Step 1: the set at FLOORS must fit with slack (§17.1.1).
        floor_sizes = {m: points[m][0].size_mb for m in candidate}
        floor_sum = sum(floor_sizes.values())
        fits = {
            m: ModelFit(model=m, ctx=floors[m].tokens if m in floors else DEFAULT_CTX_FLOOR,
                        size_mb=floor_sizes[m])
            for m in candidate
        }
        fits: dict[str, ModelFit] | None = None
        for attempt_index, contexts in enumerate(_floor_attempts(candidate, floors)):
            floor_sizes = {
                model: _size_at(*points[model], contexts[model])
                for model in candidate
            }
            floor_sum = sum(floor_sizes.values())
            over_native = [
                model for model in candidate
                if contexts[model] > native_caps.get(model, _NATIVE_CAP_FALLBACK)
            ]
            attempt = {
                "set": candidate, "attempt": attempt_index,
                "ctx": dict(contexts), "floor_sizes_mb": floor_sizes,
                "sum_mb": floor_sum, "budget_mb": usable,
            }
            if over_native:
                reason = f"context exceeds native ceiling for {', '.join(over_native)}"
                attempt.update(result="rejected", reason=reason)
                trace.append(attempt)
                all_warnings.append(f"{', '.join(candidate)}: {reason}")
                continue
            if floor_sum + SLACK_MB > usable:
                reason = (f"needs {floor_sum} MB + {SLACK_MB} MB slack, "
                          f"budget is {usable} MB")
                attempt.update(result="rejected", reason=reason)
                trace.append(attempt)
                all_warnings.append(f"{', '.join(candidate)} @ {contexts}: {reason}")
                continue

            candidate_fits = {
                model: ModelFit(model=model, ctx=contexts[model],
                                size_mb=floor_sizes[model])
                for model in candidate
            }
            ok, verify_warnings = verify_residency(
                state, candidate_fits,
                discrete_budget=budget.source != "empirical",
                keep_alive=keep_alive,
                progress=progress,
            )
            all_warnings.extend(verify_warnings)
            if not ok:
                attempt.update(result="rejected", reason="failed verification")
                trace.append(attempt)
                all_warnings.append(f"{', '.join(candidate)} @ {contexts}: failed verification")
                for model in candidate:
                    state.unload(model)
                continue
            attempt.update(result="verified")
            trace.append(attempt)
            fits = candidate_fits
            break

        if fits is None:
            continue

        ok, verify_warnings = verify_residency(
            state, fits, discrete_budget=budget.source != "empirical",
            keep_alive=keep_alive,
            progress=progress,
        )
        all_warnings.extend(verify_warnings)
        if not ok:
            reason = "failed verification at floors"
            trace.append({"set": candidate, "result": "rejected",
                          "floor_sizes_mb": floor_sizes, "sum_mb": floor_sum,
                          "budget_mb": usable, "reason": reason})
            all_warnings.append(f"{', '.join(candidate)}: {reason}")
            for model in candidate:
                state.unload(model)
            continue

        # Step 2: optional stepped growth with re-verification.
        best = fits
        for step in CTX_STEPS[1:] if spare_ctx else ():
            grown_ctx = {
                m: _capped_ctx(best[m].ctx, step,
                               native_caps.get(m, _NATIVE_CAP_FALLBACK),
                               ctx_caps.get(m, DEFAULT_CTX_CAP))
                for m in candidate
            }
            if all(grown_ctx[m] <= best[m].ctx for m in candidate):
                break  # everything already at its cap
            grown_sizes = {m: _size_at(*points[m], grown_ctx[m]) for m in candidate}
            grown_sum = sum(grown_sizes.values())
            step_trace = {"set": candidate, "step": step,
                          "ctx": dict(grown_ctx), "sum_mb": grown_sum,
                          "budget_mb": usable}
            if grown_sum + SLACK_MB > usable:
                keeping = tuple(sorted(best[m].ctx for m in candidate))
                step_trace.update(result="stopped",
                                  reason=(f"{step:g}x growth needs {grown_sum} MB "
                                          f"+ slack > {usable} MB; keeping {keeping}"))
                trace.append(step_trace)
                break
            grown_fits = {
                m: ModelFit(model=m, ctx=grown_ctx[m], size_mb=grown_sizes[m])
                for m in candidate
            }
            ok, grow_warnings = verify_residency(
                state, grown_fits, discrete_budget=budget.source != "empirical",
                keep_alive=keep_alive,
                progress=progress,
            )
            all_warnings.extend(grow_warnings)
            if not ok:
                step_trace.update(result="stopped",
                                  reason=f"{step:g}x growth failed verification; keeping previous contexts")
                trace.append(step_trace)
                for model in candidate:
                    state.unload(model)
                # Re-establish the last good set.
                verify_residency(state, best,
                                 discrete_budget=budget.source != "empirical",
                                 keep_alive=keep_alive, progress=progress)
                break
            best = grown_fits
            step_trace.update(result="ok")
            trace.append(step_trace)

        if not spare_ctx:
            trace.append({"set": candidate, "result": "floor_only",
                          "ctx": {m: fit.ctx for m, fit in best.items()},
                          "reason": "context growth disabled; use --spare-ctx to expand"})

        resident = tuple(best)
        logger.info("[fit] Chose candidate %d: %s", index,
                    ", ".join(f"{m}@{best[m].ctx}" for m in resident))
        return FitResult(
            resident=resident,
            ctx={m: best[m].ctx for m in resident},
            fits=best,
            warnings=tuple(all_warnings),
            candidate_index=index,
            budget=budget,
            trace=tuple(trace),
        )
    return FitResult(resident=(), ctx={}, warnings=tuple(all_warnings),
                     candidate_index=3, budget=budget, trace=tuple(trace))
