"""Per-model benchmarks: load time, tok/s, footprint, vision timing.

Plan Phase 5, TASK-040 (spec §8, stage 2).  Everything here MEASURES;
nothing here decides — the fit search (fit.py) consumes these numbers.

Generality contract (REQ-008): no model name, GPU vendor or VRAM size
appears here.  Every function takes a *state* object (anything with the
``OllamaState`` surface) and works purely from what it returns, which is
also what makes the whole stage testable against a fake.

Measurement notes
-----------------
* **Cold load** is measured as ``load_duration`` from an unload → real
  generation cycle; the very first run also pays model-load, the speed
  runs that follow are warm.
* **Footprint** comes from ``/api/ps`` AFTER real generations, never
  after an empty load — compute buffers allocate on first use (spec §8).
* **Speed** is the median of ``runs`` warm passes: prefill tok/s from
  ``prompt_eval_count / prompt_eval_duration``, decode tok/s from
  ``eval_count / eval_duration``.  Median, because one pass can be
  disturbed by a background job.
* **Partial offload** (``size_vram_mb < size_mb``) is recorded, not
  judged: the disqualification rule is scoped to discrete-VRAM hosts
  (REQ-010) and belongs to the fit search.
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass
from typing import Any, Callable

from src.llm.model_routing.ollama_state import normalize_model

logger = logging.getLogger(__name__)

_MB = 1024 * 1024
DEFAULT_BENCH_RUNS = 3
BENCH_MAX_PREDICT = 128

#: Fixed benchmark prompt: big enough that prefill timing is meaningful,
#: ending in a directive for a SHORT reply so decode timing is bounded.
BENCH_PROMPT = (
    "You are a benchmark fixture. Summarise the following reference text "
    "in exactly one short sentence.\n\n"
    + ("The quick brown fox jumps over the lazy dog while the sun sets "
       "behind the distant mountains and the river carries fallen leaves "
       "toward the quiet harbour town. ") * 60
    + "\n\nSummary:"
)
#: Expected decode length for the fixed prompt, used only to sanity-check
#: that decode timing was observed at all.
BENCH_EXPECTED_OUT = 40


@dataclass(frozen=True)
class ModelBench:
    """Measured characteristics of one model at one ``num_ctx``."""

    model: str                       # normalized
    ctx: int
    load_s: float
    prefill_tps: float               # 0.0 when the host reported no timing
    decode_tps: float
    size_mb: int | None              # footprint after REAL generation
    size_vram_mb: int | None
    sec_per_image: float | None = None

    @property
    def fully_offloaded(self) -> bool:
        """True when the whole footprint sits in VRAM (or unknown → treat
        as full; a host that reports nothing gets the benefit of the doubt
        and the cost test still governs — REQ-010)."""
        if self.size_mb is None or self.size_vram_mb is None:
            return True
        return self.size_vram_mb >= self.size_mb


@dataclass(frozen=True)
class FootprintPoint:
    """One (ctx, footprint) measurement — the fit search measures two and
    interpolates linearly (spec §8)."""

    ctx: int
    size_mb: int
    size_vram_mb: int


def _median(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


def _footprint_from_snapshot(state: Any, model: str) -> tuple[int | None, int | None]:
    """(size_mb, size_vram_mb) for *model* from the live snapshot."""
    snapshot = state.snapshot() or {}
    entry = snapshot.get(normalize_model(model))
    if not isinstance(entry, dict):
        return None, None

    def _mb(value: Any) -> int | None:
        if not isinstance(value, (int, float)) or value <= 0:
            return None
        return int(round(value / _MB))

    return _mb(entry.get("size")), _mb(entry.get("size_vram"))


def bench_footprint(
    state: Any,
    model: str,
    ctx: int,
    *,
    keep_alive: Any = "30m",
    progress: Callable[[str, str], None] | None = None,
) -> FootprintPoint | None:
    """Footprint at one ctx via a short real generation.

    The primitive behind the fit search's two-point interpolation:
    measure at the context floor and at one higher value, interpolate,
    then verify the chosen set empirically (spec §8, stage 3).
    """
    canonical = normalize_model(model)
    payload = state.generate(canonical, "OK", ctx=ctx, keep_alive=keep_alive)
    if payload is None:
        if progress:
            progress(canonical, f"footprint @ctx {ctx} (no response)")
        return None
    if progress:
        progress(canonical, f"footprint @ctx {ctx}")
    size_mb, size_vram_mb = _footprint_from_snapshot(state, canonical)
    if size_mb is None:
        return None
    return FootprintPoint(ctx=int(ctx), size_mb=size_mb, size_vram_mb=size_vram_mb or size_mb)


def bench_model(
    state: Any,
    model: str,
    *,
    ctx: int,
    runs: int = DEFAULT_BENCH_RUNS,
    keep_alive: Any = "30m",
    progress: Callable[[str, str], None] | None = None,
) -> ModelBench | None:
    """Full benchmark of *model* at *ctx*: cold load, speeds, footprint.

    ``None`` means the model could not be benchmarked at all (not
    installed, rejected the prompt) — callers record a warning and skip
    it, never guess numbers.
    """
    canonical = normalize_model(model)
    if state.unload(canonical) is False:
        logger.warning("[bench] Could not unload %s before benching", canonical)

    cold = state.generate(
        canonical, BENCH_PROMPT, ctx=ctx, num_predict=BENCH_MAX_PREDICT,
        keep_alive=keep_alive,
    )
    if progress:
        progress(canonical, "cold load")
    if cold is None:
        logger.warning("[bench] %s produced no response at ctx=%d — not benchmarked",
                       canonical, ctx)
        return None
    load_s = float(cold.get("load_duration") or 0) / 1e9

    prefill_runs: list[float] = []
    decode_runs: list[float] = []
    for run_index in range(max(1, runs)):
        payload = state.generate(
            canonical, BENCH_PROMPT, ctx=ctx, num_predict=BENCH_MAX_PREDICT,
            keep_alive=keep_alive,
        )
        if progress:
            progress(canonical, f"speed sample {run_index + 1}/{max(1, runs)}")
        if payload is None:
            break
        prompt_count = payload.get("prompt_eval_count") or 0
        prompt_ns = payload.get("prompt_eval_duration") or 0
        if prompt_count and prompt_ns > 0:
            prefill_runs.append(prompt_count / (prompt_ns / 1e9))
        eval_count = payload.get("eval_count") or 0
        eval_ns = payload.get("eval_duration") or 0
        if eval_count and eval_ns > 0:
            decode_runs.append(eval_count / (eval_ns / 1e9))

    size_mb, size_vram_mb = _footprint_from_snapshot(state, canonical)
    bench = ModelBench(
        model=canonical,
        ctx=int(ctx),
        load_s=round(load_s, 3),
        prefill_tps=round(_median(prefill_runs), 1),
        decode_tps=round(_median(decode_runs), 1),
        size_mb=size_mb,
        size_vram_mb=size_vram_mb,
    )
    logger.info(
        "[bench] %s @ctx=%d load=%.2fs prefill=%.0f tok/s decode=%.1f tok/s "
        "footprint=%sMB (vram %sMB)%s",
        canonical, bench.ctx, bench.load_s, bench.prefill_tps, bench.decode_tps,
        bench.size_mb, bench.size_vram_mb,
        "" if bench.fully_offloaded else "  ← PARTIALLY OFFLOADED",
    )
    return bench


def bench_vision(
    state: Any,
    model: str,
    images: list[bytes],
    *,
    keep_alive: Any = "30m",
) -> float | None:
    """Median seconds per image, or ``None`` (no fixtures / rejection).

    Spec §8: an empty fixture list is not an error — record ``null`` and
    let the plan say so.
    """
    if not images:
        return None
    canonical = normalize_model(model)
    timings: list[float] = []
    for image in images:
        import time as _time
        started = _time.monotonic()
        payload = state.generate(
            canonical, "Describe this image in one short sentence.",
            keep_alive=keep_alive, images=[image],
        )
        if payload is None:
            return None
        timings.append(_time.monotonic() - started)
    median_s = round(_median(timings), 2)
    logger.info("[bench] %s vision: %.2fs/image over %d image(s)",
                canonical, median_s, len(images))
    return median_s
