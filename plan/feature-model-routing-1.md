---
goal: Model routing profiler, optimizer and runtime plan router (fix LLM model-swap thrashing on limited VRAM)
version: 1.0
date_created: 2026-10-09
last_updated: 2026-10-09
owner: Jim
status: 'Planned'
tags: [feature, architecture, llm, routing, performance]
---

![Status: Planned](https://img.shields.io/badge/status-Planned-blue)

Implements the spec in `personal_notes/Model Routing Profiler, Optimizer and Router (Implementation Spec).md`: a profiler/optimizer that measures the Ollama host and compiles a per-host routing plan, a runtime router that uses the plan to avoid 10-30 s model swaps, a user override file, a `force` argument for ingestion, and consolidation of the existing capability profiler. Measured motivation (2026-10-08): a statement reply cost ~98 s because `mistral` (8.1 GB resident @ 32k ctx) and `qwen3.5` (6.6 GB) cannot co-reside on the 12 GB RTX 3060; every turn pays a cold load.

## 1. Requirements & Constraints

- **REQ-001**: With no plan file and no overrides, runtime behavior is byte-identical to today (`legacy_no_plan` path). Every failure in plan loading, validation, or Ollama state reads degrades to legacy with a logged warning. Routing never raises into a user request.
- **REQ-002**: Routing picks a model, never a contract. The requested profile still decides tools/allow-list, `requested_tools`, think, response format, sampling. `analysis` never receives tools regardless of the serving model (test-required).
- **REQ-003**: Cloud-bound profiles (non-Ollama provider) resolve exactly as today with zero Ollama calls.
- **REQ-004**: Per-request `num_ctx` pinning: every request to a model (incl. prewarm) sends the plan's single `num_ctx` for that model, so Ollama never reloads on option drift.
- **REQ-005**: Ingest firewall: text ingest is locked to `analysis`, image ingest to `vision_ingest`; ingest calls pass `force='home'`, `priority='background'`. Enforced in code with tests, not convention.
- **REQ-006**: Output schema of `data/model_profiles.json` stays backward compatible; additions additive (`reported_capabilities.thinking`, `facts` block).
- **REQ-007**: Optimizer never rebinds a profile to a model the user did not configure; it only plans around existing bindings.
- **REQ-008 (generality contract)**: The optimizer takes ALL hardware and model facts as INPUTS — VRAM budget via `nvidia-smi`/`--vram-mb`/empirical probe, models via the user's `models:` bindings and measured stats. No model name, GPU vendor, or VRAM size may appear in optimizer/router code outside tests and doc examples. The optimizer plans ONLY over models the profile system declares; non-profile machinery (RAG internals, server env vars) is out of scope. If the profile vocabulary ever includes an embedding profile, the budget loop picks it up with no code change.
- **REQ-009 (degradation ladder)**: Budget detection degrades in order: discrete total (`nvidia-smi`, local only) → `--vram-mb` flag → **empirical probe as a first-class path** (load progressively until eviction, `budget_source: empirical`) — never an error, so AMD/iGPU/CPU-only hosts (laptops, shared memory) work identically.
- **REQ-010 (offload rule scoped)**: `size_vram < size` (partial offload) disqualifies a model from interactive profiles ONLY when a discrete VRAM budget is in effect. Without one, the measured cost test decides alone — on CPU/iGPU hosts RAM swaps are cheap and the cost test naturally declines slow models instead of blanket-banning them.
- **Small-card honesty**: when two bound models cannot co-reside at any context (common on 8 GB), the optimizer degrades to analysis-only residency, emits that warning, and the runtime behaves correctly (swaps + prewarm, no accept-lists that pretend otherwise). This is correct behavior, not failure — `show` must explain it.
- **SEC-001**: No new network surfaces. Ollama calls stay on configured `base_url` (localhost or LAN). Override/plan files are read-only inputs at runtime; code never writes `config/routing_overrides.json`.
- **CON-001**: Non-goals (per spec §1): ingest scheduling, streaming changes, tool/prompt/sampling changes, "one model for everything" presets.
- **CON-002**: `speech` and `video` profiles resolve exactly as today (out of scope).
- **GUD-001**: Hermetic tests only — `FakeOllama` double, no real Ollama in unit tests. Live-host tests use the existing `integration` marker (`pyproject.toml` `addopts = "-m 'not integration'"`).
- **GUD-002**: Match existing code style: dataclasses, `logger = logging.getLogger(__name__)`, click CLI, httpx for HTTP (already a dependency).
- **PAT-001**: Follow the repo's proven seam pattern (dependency injection over module-global monkeypatching) and the atomic-write pattern used by `data/model_profiles.json`.
- **PAT-002**: Tests run as `.\.venv\Scripts\python.exe -m pytest tests\<file> -q -p no:randomly` (see `/memories/repo/test-running-rules.md`).

### Verified recon findings (2026-10-09, inform every phase)

| # | Finding | Consequence for this plan |
|---|---------|---------------------------|
| F-01 | `llm_call()` (`src/llm/llm_call.py:645`) is the profile-aware entry, but **not the only path to the LLM**. `RoutedModel.generate`/`generate_with_tools` (`src/llm/model_router.py`) are called directly (e.g. `ResponseGenerator._synthesis_model` → `ModelRouter._model(route)` → `.generate()`); `src/ingestion/metadata_extractor.py:62` calls `llm.generate()` on its **own locally-built `ModelRouter(config)`**, bypassing llm_call, capability resolver and resource lock; `src/plugins/skills/base.py:231`, `calendar_ops.py:271`, `road_trip_planner.py:4754` construct `ChatAgent(provider="ollama", model="mistral")` directly. | Router resolution sits at `ModelRouter._model()`/`RoutedModel` construction — the convergence point for all profile-routed traffic. llm_call adds `step_kind`/`force`/`priority` plumbing on top. **All side doors rewired per D-003**: metadata_extractor + generic_processor via the router with ingest lock + `force` (TASK-016/017); hardcoded skill calls → `analysis` profile (TASK-027). |
| F-02 | `num_ctx` appears **nowhere** in `src/`. The 32k context observed on `mistral` (`/api/ps`) is Ollama's native-default, not app config. | Context pinning (Phase 4) is the first code to ever send `num_ctx`; it is also the change that directly fixes the measured thrash. No "find the 32k source" mystery remains. |
| F-03 | The RAG embedding model is **ChromaDB's built-in** (ONNX all-MiniLM-L6-v2, in-process) — not an Ollama model, not in the profile system. | Fit search budgets **no Ollama embedding model**; record in RECON per spec §16. |
| F-04 | No prompt logs exist: `llm_trace.py` prints to console only; `data/cora.log` is INFO without prompts. | Context floors fall back to 4096 defaults and quality gates degrade to `gate: none` unless a trace sink is added. TASK-002 adds an opt-in `CORA_TRACE_FILE` JSONL sink. |
| F-05 | `model_profiles.json` readers: `src/llm/capability_resolver.py` (imports symbols from `model_profiles`), `src/llm/model_profiles.py` (`ModelProfileStore`), `src/main.py:497-501` (store construction). | Consolidation blast radius is small; enumerate exact symbol usage in RECON (TASK-001). |
| F-06 | Profile names travel as `request.model_category` strings ("analysis", "synthesis", "vision_ingest", …); routes load from the `models:` block of `config/app.yaml` into `ModelRoute` dataclasses (`src/llm/modality.py:33`). | The spec's "per-profile `routing:` block" extends the `models:` loader in `src/config.py` + `src/llm/modality.py`. |
| F-07 | The web server is a `ThreadingHTTPServer`; LLM calls are serialized by `ResourceLock` (`src/llm/resource_lock.py`), which tracks `_held_by`. | `TurnContext` via contextvar is safe per-request-thread. Prewarm "skip when busy" consults the ResourceLock. |
| F-08 | Hardware: RTX 3060 12 GB; `mistral` resident = 8.1 GB @ 32k ctx (4.4 GB weights + KV), `qwen3.5` = 6.6 GB. Expected fit at 8k ctx: ~5.0 + ~4.5 ≈ 9.5 GB ≤ ~11 GB budget. | First real optimize run should produce resident set {analysis home, synthesis home} and eliminate the swap. Acceptance target: statement reply < 25 s (from ~98 s). |

### Decisions (confirmed 2026-10-09 by Jim)

- **D-001 (was Q-001)**: The new runtime resolver class is named **`OptimalModelRouter`** (user rejected `PlanRouter` — reads like road-trip routing; `ModelOptimizer` reads like the offline optimizer). It lives in `src/llm/routing/router.py`; the existing `src/llm/model_router.py:ModelRouter` stays the public facade and delegates to it. Zero import churn.
- **D-002 (was Q-002)**: `CORA_TRACE_FILE` JSONL sink is in scope (TASK-002). It feeds context floors, quality gates and `simulate --log`.
- **D-003 (was Q-003)**: **All** side doors get rewired, not just ingest: `metadata_extractor`/`generic_processor` use the model router with the ingest profile lock + `force` (the spec's ingest "override"), and the three hardcoded `ChatAgent(ollama/mistral)` skill call sites (TASK-027) map to the `analysis` profile. Rationale: a cloud-only deployment (OpenRouter, no Ollama) must never resolve a hardcoded `ollama/mistral`.
- **D-004 (2026-10-09, forced by recon during Phase 2)**: The new package is **`src/llm/model_routing/`**, NOT the spec's `src/llm/routing/` — that name belongs to the existing road-trip route module `src/llm/routing.py` (`Route`, `RoutePoint`, `get_service`; imported by `trip_plan.py`, `geocoding.py`, `exit_match.py`, `road_trip_planner.py`). A package directory silently shadows a sibling module, which broke those imports until the rename. Every `src/llm/routing/` path in this plan (D-001, TASK-020+, FILE-001/002, TEST-012) should be read as `src/llm/model_routing/`.

## 2. Implementation Steps

### Implementation Phase 1 — Recon & trace sink

- GOAL-001: Produce `docs/routing/RECON.md` and an opt-in prompt/telemetry log so later phases have data.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-001 | Write `docs/routing/RECON.md` documenting F-01…F-08 with exact file:line evidence, every reader of `data/model_profiles.json` and its fields (esp. `text_routing_fallback`/`text_execution_fallback`), all ingest LLM call sites, where `keep_alive`/`think` are (not) set, and where prompt logs (don't) live. | ✅ | 2026-10-09 |
| TASK-002 | Add opt-in JSONL telemetry sink to `src/llm/llm_trace.py`: env `CORA_TRACE_FILE` (path); append `{ts, label, model, prompt_chars, prompt_tokens?, reply_chars, elapsed_s, load_duration?, prompt_eval_count?, eval_count?}` per call. Must never raise (same guard discipline as console trace). Reuse the `_say`-style fallback. | ✅ | 2026-10-09 |
| TASK-003 | Verify live (one-off, recorded in RECON, not code): does the OpenAI-compat client pass `keep_alive` and `options.num_ctx` to Ollama via `extra_body`? Send one request each way and read `/api/ps` `context_length`. Decide Phase 4 mechanism (`extra_body` vs native `/api/chat`). | ✅ | 2026-10-09 |
| TASK-004 | Document the three hardcoded `ChatAgent` call sites (RECON detail for TASK-027): exact line, what each call does, which model it needs, and the analysis-profile mapping that replaces it. Rewiring itself happens in Phase 3 (TASK-027). | ✅ | 2026-10-09 |

Phase exit: RECON.md reviewed; `pytest tests/test_llm_trace_and_retries.py` still green; new sink covered by one test (writes a line, survives a broken path).

**Phase 1 status (2026-10-09): DONE IN FULL.** TASK-003 verdict: `keep_alive` works on the compat endpoint (extra_body); `options.num_ctx` is **ignored** there — native `/api/generate` honors it (2048 vs 32768 observed). Phase 4 mechanism = **hybrid**: keep_alive/think via compat extra_body; `num_ctx` pinning uses the native `/api/chat` transport for Ollama only when pinned options are present (ALT-004 partial). Eviction anomaly resolved — a separate ingest process was the cause (user, confirmed live). `OLLAMA_CONTEXT_LENGTH=65536` removed from machine env by the user; the running serve keeps it until an Ollama restart (pinned num_ctx overrides regardless — RECON §4/§9).

### Implementation Phase 2 — Profiler consolidation

- GOAL-002: Move capability probing into `src/llm/routing/profiler/probe.py`, extend the schema additively, delete the old path.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-010 | Create package skeleton `src/llm/model_routing/` (`__init__.py`, `profiler/__init__.py`). ⚠ Renamed from the spec's `src/llm/routing/` — see D-004. | ✅ | 2026-10-09 |
| TASK-011 | Move probe logic from `src/llm/model_profiles.py` + the probing half of `src/llm/capability_resolver.py` into `src/llm/model_routing/profiler/probe.py`. Output schema backward compatible; add `reported_capabilities.thinking` (probe-verified think toggle) and `facts` from `/api/show`: `family`, `param_size`, `quant`, `native_ctx`, `embedding`. | ✅ | 2026-10-09 |
| TASK-012 | Re-probe rules: digest change or `probed_at` older than `profile_max_age_days` (default 30, overridable via env `CORA_PROFILE_MAX_AGE_DAYS`, read at call time). | ✅ | 2026-10-09 |
| TASK-013 | Rewire consumers (`capability_resolver.py`, `main.py:497-501`) to the new probe/store; the resolver keeps `_probe_is_stale` as a thin delegate and its drift-refresh now preserves probe-added keys (`thinking`) and `facts`. | ✅ | 2026-10-09 |
| TASK-014 | Delete old profiler code (`src/llm/model_profiles.py` removed — no shim); port tests (updated patch targets + new `tests/test_routing_probe.py`); static guard asserts no `src/` file imports the old module. Also fixed `tests/test_llm_call.py`'s old import. | ✅ | 2026-10-09 |
| TASK-015 | `ProfileRouting` + `ROUTING_DEFAULTS` + `routing_meta()` in `src/llm/modality.py`; `ModelRoute.routing` field; loader parses the optional `routing:` block in `config.py` (`route()` + `__post_init__` defaults); documented in `config/app.yaml`; tests in `tests/test_routing_meta.py`. | ✅ | 2026-10-09 |

Phase exit: startup probing works from the new module; `data/model_profiles.json` written with additive fields only; capability tests green.

**Phase 2 status (2026-10-09): DONE IN FULL** — 290 tests green across the new probe/meta suites plus the downstream config, profile, llm_call and two-phase suites. One mid-phase correction: the spec's package path `src/llm/routing/` collided with the existing road-trip module `src/llm/routing.py` (packages shadow modules; `trip_plan`/`geocoding`/`road_trip_planner` imports broke and were restored by the rename). See D-004 — **all later-phase references to `src/llm/routing/` in this plan mean `src/llm/model_routing/`.**

### Implementation Phase 3 — State, plan, overrides, router (legacy fallback)

- GOAL-003: Runtime resolution with `PlanRouter`, `force`, `step_kind`, `TurnContext`, plan/override loaders. No plan exists yet → behavior unchanged.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-020 | `src/llm/model_routing/ollama_state.py`: `snapshot()` (`/api/ps`, 2 s cache), `installed()` (`/api/tags`), `show(model)`, `load(model, ctx, keep_alive, think)` (native `/api/generate` per TASK-003 verdict), `unload(model)`; name normalization (`ollama/` prefix strip, `:latest` equivalence) + `host_id()`. | ✅ | 2026-10-09 |
| TASK-021 | `src/llm/model_routing/plan.py`: schema-1 load/validate (models installed, digest fingerprint with NORMALIZED keys, per-entry drop-on-stale with warning, never whole-plan discard). | ✅ | 2026-10-09 |
| TASK-022 | `src/llm/model_routing/overrides.py`: `config/routing_overrides.json` load/merge semantics (present replaces, `null` removes, absent falls through; unknown profile/model/host → warn + ignore entry). `OverrideFile` re-reads on mtime change; `EffectivePlan.overridden_keys` feeds `show` badges. | ✅ | 2026-10-09 |
| TASK-023 | `src/llm/model_routing/router.py`: `OptimalModelRouter.resolve(profile, *, step_kind, force, priority, has_images, turn)` implementing spec §11 decision order; `Resolution(provider, model, options, reason)`; central `DEFAULT_STEP_KIND`; binding-mismatch staleness guard; `observe()` staleness watcher (>2x over 10 calls → one warning). | ✅ | 2026-10-09 |
| TASK-024 | `TurnContext` (contextvar: turn_id, loaded set, excursion) + `begin_turn`/`end_turn`; wired in `src/channels/web.py` and `src/channels/email.py` around the user-priority block. | ✅ | 2026-10-09 |
| TASK-025 | `ModelRouter.set_optimal_router()` + `_model(route, *, profile, step_kind, force, priority)` consults the router (any failure → legacy); `_unique_profile_name` reverse lookup; `llm_call` gains `step_kind`/`force`/`priority` kwargs (defaulted, existing callers unaffected); `main.py` constructs + wires the router (no plan → passthrough). | ✅ | 2026-10-09 |
| TASK-026 | `src/llm/model_routing/ingest.py` (`ingest_profile()` lock + `INGEST_CALL_DEFAULTS={force:home, priority:background}`) + static test: `src/ingestion/**` may request only the two locked profiles and may never construct an agent. | ✅ | 2026-10-09 |
| TASK-016 | Rewire `src/ingestion/metadata_extractor.py`: was `TaskCategory.ENTITY_EXTRACTION` → the SYNTHESIS model via a local router; now the locked `analysis` profile via `_model(..., **INGEST_CALL_DEFAULTS)`. ⚠ Recon found it has ZERO callers (the OneNote plugin uses its own path-based extractor) — rewired for contract correctness, not behavior. **→ DELETED 2026-10-09 (user-approved):** confirmed dead (only historical mention is an aspirational planning note); OneNote's `OneNoteMetadataExtractor` is unrelated path-parsing code. | ✅ | 2026-10-09 |
| TASK-017 | `src/ingestion/generic_processor.py`: removed the dead `ModelRouter(config)` construction + import (side door closed; the class makes no LLM calls). | ✅ | 2026-10-09 |
| TASK-027 | Rewired the three hardcoded `ChatAgent(ollama/mistral)` sites → shared `SkillPlugin._extract_params_via_analysis()` helper (llm_call, analysis profile, `requested_tools=[]`, `step_kind=decision`); no router injected → extraction skipped (never a hardcoded model); `main.py` injects the app router into all six skills; static guard test pins the allow-list. | ✅ | 2026-10-09 |

Phase exit: with no plan on disk, full suite green (behavioral no-op); `FakeOllama`-unit tests for decision order pass.

**Phase 3 status (2026-10-09): DONE IN FULL** — 613 tests green across the new router suite (41 decision-order/validation/override tests against an injected fake state) plus every downstream surface (llm_call, two-phase routing, vision routing, web/email adapters, plugin mode, road-trip follow-ups, API suites). Bugs caught and fixed during the phase: fingerprint digest keys needed the same normalization as home ids (plan.py); a test stub of `_model` needed the new kwargs. `metadata_extractor` rewired but confirmed UNCALLED (RECON §1). Legacy equivalence verified: unwired router, wired-router-without-plan and broken-router paths all return the configured binding unchanged.

### Implementation Phase 4 — Context pinning (immediate pain relief)

- GOAL-004: Every Ollama request carries plan/override `num_ctx` + think + `keep_alive`; measured thrash disappears.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-030 | `ChatAgent` (`src/llm/llmrequest.py`): accept `options: dict | None` (num_ctx, think) and `keep_alive`. **Mechanism per TASK-003 verdict: hybrid** — `keep_alive`/`think` via `extra_body` on the existing OpenAI-compat client; `num_ctx` pinning switches the call to the native `/api/chat` transport (Ollama only, only when pinned options present; compat stays the default; accumulated messages stay OpenAI-format — conversion at the wire boundary both ways, incl. tool_calls args str→dict and tool-result tool_call_id→tool_name). Native responses are OpenAI-shaped shims so the tool loop, text-tool parsing and usage accounting are untouched. Per-call load/prefill/decode stats logged `[ollama.native]` (spec §7). | ✅ | 2026-10-09 |
| TASK-031 | `Resolution.options` flows: `ModelRouter._model` → `RoutedModel.options` → `ChatAgent(options=...)` in all four construction branches. Without a plan: empty options, compat path, nothing sent (legacy, REQ-001). | ✅ | 2026-10-09 |
| TASK-032 | No-reload invariant tested at three layers: identical pins ⇒ identical native request bodies; compat never receives num_ctx; router options deterministic across resolves (`tests/test_routing_pinning.py`, 23 tests). | ✅ | 2026-10-09 |
| TASK-033 | Live integration (Ollama 0.40.0, `-m integration`): ChatAgent pinned num_ctx=2048 → `/api/ps` reports context_length 2048; second call on identical pins is warm (no reload); host left clean. 2/2 pass, 22s. | ✅ | 2026-10-09 |
| TASK-034 | Generality hygiene: the integration test must SKIP (not fail) when its model is not installed on the host — check `/api/tags` first; a contributor's machine must not break on an opt-in test. | ✅ | 2026-10-11 |

Phase exit: unit + integration checks pass; with a minimal hand-written override (ctx for mistral/qwen3.5), a live statement turn completes without a swap.

**Phase 4 status (2026-10-09): DONE IN FULL** — 636 tests green (23 new pinning tests + full regression) and the mechanism VERIFIED LIVE on Ollama 0.40.0: pinned ctx=2048 reported by `/api/ps`, warm second call, clean host. The full live statement-turn acceptance (TEST-011) is exercised once the optimizer (Phase 5) writes a real plan; the plan-less hand-written-override variant was validated at the transport level by the integration test instead. Also this phase: `src/ingestion/metadata_extractor.py` DELETED (dead code, user-approved — see TASK-016).

### Implementation Phase 5 — Optimizer & CLI

- GOAL-005: `optimize` runs stages 1-6 of spec §8 and writes `data/routing/<host_id>/plan.json` + `measurements.json`; CLI exposes `optimize|compile|show|verify|simulate`.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-040 | `profiler/bench.py`: cold load (unload→real generate→`load_duration`), prefill/decode tok/s (3-run median), `size`/`size_vram` after a real generation (partial-offload RECORDED, disqualification left to fit per REQ-010), vision sec/image on fixture images (skip+`null` when none). `OllamaState.generate()` added as the benchmark primitive (real prompt, optional images, returns raw ns timings). | ✅ | 2026-10-10 |
| TASK-041 | `profiler/fit.py`: VRAM budget ladder — `--vram-mb` flag → `nvidia-smi` (local only; absence is normal, never an error) → **empirical probe as first-class path** (`probe_budget_empirically`: load until eviction, budget = sum of what stayed). Context floors from `CORA_TRACE_FILE` p95 (nearest-rank) + output + margin, else 4096 + `used_default` flag. Two-point linear interpolation (`interpolate_max_ctx`, degenerate-slope guard). **Candidate sets in SPEC §8 order:** (1) pair, (2) pair+vision_ingest, (3) analysis-only, (4) none — pair protected first. Uniform-Δ growth + greedy leftover; native-ceiling caps. Empirical verification pass is the final authority (eviction or partial-offload-on-discrete-budget ⇒ drop to next set; a lied `--vram-mb` degrades all the way to legacy, pinned by test). | ✅ | 2026-10-10 |
| TASK-042 | `profiler/gates.py`: `agreement_gate` replays logged classifier prompts (≥95% intent agreement; unparseable replies count as disagreement; a crash is a fail, never an exception); `load_replay_prompts` reads the opt-in `CORA_TRACE_PROMPTS=1` body capture added to llm_trace (char counts alone cannot replay — with the default sink the verdict is honestly `none` per §16); golden tool-call cases consulted (none exist → `none`). | ✅ | 2026-10-10 |
| TASK-043 | `profiler/compile.py`: `ProfileBinding` + the §8.4 eligibility walk (branch firewall incl. vision/vision_ingest never crossing, capabilities incl. think toggle, TEXT_RANK tier ladder with model tier = max home rank, lend scopes, fit-floor check, cost test with `None` = prove-nothing = reject, gate verdicts with `none` ⇒ decision-only); `cost_margin` (prefill/decode + cold-load; unmeasured speeds prove nothing); `compile_plan` emits the spec §9 dict with ALL model ids canonicalized; `derive_prewarm` from ladder order; `apply_compile_overrides` treats ctx/resident_set/home as hard constraints (§10); measurements persist helpers for `compile --from-measurements`. | ✅ | 2026-10-10 |
| TASK-044 | `src/llm/model_routing/cli.py` + `__main__.py`: `optimize [--vram-mb N] [--headroom-mb N] [--host URL] [--yes] [--force] [--dry-run]` (driver `run_optimize` wires stages 1–6 with injectable state/ask/outputs; refuse-without-`--yes`, refuse-on-resident-models-without-`--force`, cloud-only trivial plan, dry-run touches nothing), `compile --from-measurements`, `show` (badges + profile table + `transition_matrix`), `verify` (digests + residency on the live host), `simulate` (Phase 7 stub). | ✅ | 2026-10-10 |
| TASK-045 | Router emits `reason="override"` when the home came from an overridden key; tested both directions. | ✅ | 2026-10-10 |

Phase exit: `optimize` against `FakeOllama` produces the expected plan for the spec §14 scenarios incl. "nothing fits"; `show`/`verify` accept a real-host plan (integration).

**Phase 5 status (2026-10-29): CODE COMPLETE; host plan generated and tested.** This supersedes the 2026-10-10 note that live acceptance was still pending. The saved `data/routing/5fbca2/plan.json` was generated on 2026-10-14 for the RTX 3060 host and records a verified one-model resident set (`gemma4:e4b`, ctx 16384) across the interactive profiles. The user confirms this mono-model plan has been tested. It does not claim multi-model co-residency; older experimental plans remain separate artifacts. TASK-040–045 remain covered by their implementation and tests. Bugs caught by tests along the way: two stale loop vars in fit, a dedupe guard eating the legacy branch, missing httpx-style import in the fake, untagged model ids needing canonicalization in compile, and an accepted-list normalization gap in the matrix.

### Implementation Phase 6 — Prewarm & release

- GOAL-006: Overlap the next model's load with the current turn's other work; release excursion models.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-050 | `src/llm/model_routing/prewarm.py`: fire-and-forget empty `/api/generate` with plan ctx/keep_alive; hooks `after:<profile>` + `after:turn`; skip when target resident, when another request is in flight (consult `ResourceLock._held_by`), or when loading would evict a `resident_set` model. | ✅ | 2026-10-29 |
| TASK-051 | Release: `release: after_turn` → `unload` at turn end unless in resident set; resident set keep_alive default 30m (`CORA_RESIDENT_KEEP_ALIVE`), excursion safety net 60 s. | ✅ | 2026-10-29 |
| TASK-052 | `priority='background'` triggers no prewarm, no release, does not count toward `turn.loaded`. | ✅ | 2026-10-29 |
| TASK-053 | Spec-compliance gap 2: two-phase skill routing resolves its MODEL once per `llm_call`, so the routing probe (a DECISION step) is served by the FINAL resolution. Fix in the two-phase branch of `llm_call`: resolve the routing probe with `step_kind="decision"` and phase 2 with `step_kind="final"` so the spec §11 sentence ("agent-loop tool-calling turns are decision, and the last model call that writes the reply is final") holds inside the loop. | ✅ | 2026-10-11 |

Phase exit: FakeOllama scenario "statement turn" asserts synthesis prewarm fires after analysis and the next turn finds synthesis resident.

### Implementation Phase 7 — Simulator & scenario suite

- GOAL-007: `FakeOllama` engine + every scenario of spec §14.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-060 | `src/llm/model_routing/simulator.py`: `FakeOllama` (VRAM budget, per-model size at ctx, LRU eviction, per-model load time, tps, `/api/ps` shape) shared by tests and `simulate --log`. | ✅ | 2026-10-29 |
| TASK-061 | Scenario suite (one test module per cluster): cloud-never-touches; legacy fallback; overrides apply/bad entries ignored; zero swaps over 10-turn co-resident chat; trip sequence (strong model serves decisions, not final); ingest firewall both directions; analysis tools-off/think-off regardless of server; partial offload never accepted; pinned ctx never reloads; stale digest drops only affected entries; background no-prewarm; optimizer fit incl. nothing-fits. **Generality scenarios (REQ-008/009/010):** offline coverage includes the 8 GB analysis-only compiled plan, synthesis swap warning, and FakeOllama swap; vendor-less CPU/iGPU/AMD-style empirical budget and partial-offload plan; and renamed bindings compiled and loaded with expected profile homes/accept candidates. The user confirms the current mono-resident host plan has been tested; it does not demonstrate multi-model co-residency. Physical acceptance on separate CPU/iGPU/AMD hosts remains additional follow-up. | ✅ | 2026-10-29 |
| TASK-062 | `simulate --log PATH` in `src/llm/model_routing/cli.py` replays a `CORA_TRACE_FILE` JSONL under legacy vs plan policy and prints swap counts + cumulative load time. | ✅ | 2026-10-29 |

**Phase 7 status (2026-10-29): COMPLETE.** The simulator, trace replay, and scenario suite are implemented and tested. The currently tested host plan is mono-resident; don't interpret its success as evidence that the earlier multi-model resident-set configuration is currently active or has the same behavior.

### Implementation Phase 8 — Docs

- GOAL-008: User-facing docs + config comments.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-070 | `docs/ROUTING.md`: run optimize, read `show`, write overrides, recommended Ollama server settings (`OLLAMA_FLASH_ATTENTION`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS`), trace-file env vars. **A "Small cards & laptops" section**: what an 8 GB card can expect (analysis-only residency + swap-on-answer + prewarm; when KV-cache q8_0 changes the math), iGPU/CPU hosts (empirical budget, cost-test-governed), and how `--vram-mb`/`--headroom-mb` override detection. | | |
| TASK-071 | README pointer + `app.yaml` `routing:` block comments; RECON.md phase notes appended. | | |

## 3. Alternatives

- **ALT-001**: Replace `ModelRouter` with the spec's new class of the same name. Rejected: ~20 import sites, high churn, zero behavioral gain. `PlanRouter`-under-facade keeps the public API stable.
- **ALT-002**: Set `OLLAMA_KEEP_ALIVE` server-side only (no code). Rejected: prevents idle eviction but not VRAM-pressure eviction — the binding constraint on 12 GB (measured 2026-10-08: 8.1 + 6.6 GB cannot co-reside at current contexts). Still recommended as a complement in docs.
- **ALT-003**: Route greetings/trivial statements through analysis outright (no plan). Rejected as the *only* fix: helps statements, not the classify→synthesize swap on real answers; the plan fixes the class of problem.
- **ALT-004**: Native `/api/chat` client for Ollama instead of the OpenAI-compat SDK. Rejected unless TASK-003 proves `extra_body` cannot carry `num_ctx`/`keep_alive`; it would fork the transport for every provider.
- **ALT-005**: Shrink `num_ctx` globally via env (`OLLAMA_NUM_CTX`). Rejected: one-size context floors are what the fit search exists to compute per model; a global env also breaks REQ-004's deterministic options.

## 4. Dependencies

- **DEP-001**: httpx (already a dependency) for Ollama API calls.
- **DEP-002**: click (already a dependency) for the CLI.
- **DEP-003**: `nvidia-smi` on PATH for local VRAM budget (graceful fallbacks per TASK-041).
- **DEP-004**: `CORA_TRACE_FILE` data (TASK-002) for context floors, gates and `simulate --log`; defaults apply until logs accumulate.
- **DEP-005**: Ollama ≥ 0.5 for `keep_alive`/`think` fields on the OpenAI-compat endpoint (verify in TASK-003; fallback ALT-004).

## 5. Files

- **FILE-001** `src/llm/model_routing/__init__.py`, `router.py`, `plan.py`, `overrides.py`, `ollama_state.py`, `prewarm.py`, `ingest.py`, `simulate.py`, `cli.py` — new package (spec §5, path per D-004).
- **FILE-002** `src/llm/model_routing/profiler/{probe,bench,fit,gates,compile}.py` — profiler stages (`probe.py` shipped in Phase 2).
- **FILE-003** `src/llm/model_router.py` — delegate `_model()` to `PlanRouter`; keep facade.
- **FILE-004** `src/llm/llm_call.py` — optional `step_kind`/`force`/`priority` kwargs; wire `TurnContext`.
- **FILE-005** `src/llm/llmrequest.py` — `options`/`keep_alive` passthrough (TASK-030).
- **FILE-006** `src/llm/model_profiles.py`, `src/llm/capability_resolver.py` — probe moved out; shim then delete.
- **FILE-007** `src/llm/llm_trace.py` — `CORA_TRACE_FILE` sink (TASK-002).
- **FILE-008** `src/config.py`, `src/llm/modality.py`, `config/app.yaml` — `routing:` block (TASK-015).
- **FILE-009** `src/ingestion/metadata_extractor.py`, `src/ingestion/generic_processor.py` — use app-level router/entry (TASK-016/017, Phase 3); `src/plugins/skills/base.py`, `src/plugins/skills/calendar_ops.py`, `src/plugins/skills/road_trip_planner.py` — hardcoded `ChatAgent` → analysis profile (TASK-027).
- **FILE-010** `src/channels/web.py`, `src/channels/email.py` — `TurnContext` creation (TASK-024).
- **FILE-011** `data/routing/<host_id>/{measurements,plan}.json` (generated), `config/routing_overrides.json` (user, created only if absent, with an example).
- **FILE-012** `docs/routing/RECON.md`, `docs/ROUTING.md`, `README.md`.
- **FILE-013** `tests/test_routing_*.py` (new modules per phase), ported profiler tests.

## 6. Testing

- **TEST-001**: Legacy equivalence — with no plan/overrides on disk, a full targeted run of existing LLM tests (`test_llm_call.py`, `test_llm_trace_and_retries.py`, `test_two_phase_routing.py`, `test_vision_routing.py`, `test_no_llm_after_the_answer.py`) stays green.
- **TEST-002**: Router decision-order matrix against `FakeOllama` (each of the 8 spec §11 branches).
- **TEST-003**: Contract firewall — an `analysis` request carries no tools and think off no matter which model serves; profile tool policy is never widened by resolution (REQ-002).
- **TEST-004**: Ingest firewall — `vision` never served by `vision_ingest` model and vice versa; ingest module statically + dynamically constrained to the two profiles (REQ-005).
- **TEST-005**: Fit search on `FakeOllama` picks expected sets/contexts incl. nothing-fits and partial-offload-disqualified cases.
- **TEST-006**: Pinned ctx ⇒ no reload; option drift reload is detected and warned.
- **TEST-007**: Plan validation — stale digest drops only affected entries; bad override entries warn + are ignored; unknown schema version ⇒ legacy.
- **TEST-008**: Trip scenario (spec §14) — hot `reasoning_strong` serves `decision`, never `final`; excursion released after turn.
- **TEST-009**: Zero-swap 10-turn simulated chat with plan; ≥4 swaps without.
- **TEST-010**: Integration-marked live-host test: `optimize` dry-run + `verify` against the real Ollama (opt-in only, never in default runs — GUD-001).
- **TEST-011**: Acceptance on real hardware (manual, recorded in RECON): statement reply < 25 s wall clock via `cora.bat chat --once`, `/api/ps` shows both text models resident.
- **TEST-012**: Static guard — `ChatAgent(` constructed outside the allowed files (`src/llm/llmrequest.py`, `src/llm/model_router.py`, `src/llm/routing/**`) fails; guards D-003 against regressions.

## 7. Risks & Assumptions

- **RISK-001 (RESOLVED 2026-10-09)**: OpenAI-compat client cannot pin `num_ctx` per request (verified live: compat ignored `options.num_ctx=2048`, native honored it). Phase 4 uses the hybrid mechanism in TASK-030 (native `/api/chat` for pinned num_ctx; `keep_alive`/`think` via extra_body). Not a blocker — an implementation choice with a known, tested path.
- **RISK-002**: Quality gates without prompt logs are `none` until `CORA_TRACE_FILE` accumulates data → accept-lists are conservative (same-or-higher tier, decision-only) at first. Documented, not silently widened.
- **RISK-003**: Optimizer benchmarks take minutes and load/unload models on a live host → guarded by `--yes`, refuse-on-foreign-models, `--dry-run` (spec §8).
- **RISK-004**: `mistral` at 8k ctx may still be larger than the fit search expects (KV-cache scaling is not perfectly linear) → empirical verification pass in TASK-041 catches it; plan then degrades to analysis-only resident set (candidate 3) rather than thrash.
- **RISK-005**: Background statement routing (thread added 2026-10-08) races the turn's model state → `priority='background'` isolation (TASK-052) plus `ResourceLock` serialization already held by that path.
- **ASSUMPTION-001**: Ollama remains the only local provider of interest; other providers are cloud-win (REQ-003).
- **ASSUMPTION-002**: The user runs optimize interactively on the same host that serves the app (localhost:11434).
- **ASSUMPTION-003**: `qwen3.5` think toggle exists and is probe-verified; if not, `reported_capabilities.thinking=false` excludes it from think-off profiles rather than failing.

## 8. Related Specifications / Further Reading

- `personal_notes/Model Routing Profiler, Optimizer and Router (Implementation Spec).md` — the authoritative spec (this plan implements and adjusts it per F-01…F-08).
- `docs/WEB-API.md`, `docs/ROUTING.md` (to be created).
- `/memories/repo/cold-model-load-timeout.md` — measured cold-load behavior and the 60 s timeout fix already shipped.
- `/memories/repo/cora-cli.md` — CLI and `POST /chat` choice plumbing (acceptance path TEST-011 uses it).
- Ollama API reference: `/api/ps`, `/api/show`, `keep_alive`, `options.num_ctx`.


