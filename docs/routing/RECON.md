# Routing Recon — verified facts for the model-routing plan

Source task: `plan/feature-model-routing-1.md` TASK-001/TASK-004 (Phase 1).
All facts verified against the code on 2026-10-09. `file:line` references are
exact at the time of writing. The spec's symbol names were treated as hints
and corrected where reality differed.

## 1. Central LLM call path — and the side doors

**Entry:** `llm_call()` — `src/llm/llm_call.py:645`. Resolves the profile via
`model_router._configured_route(route_name)` + `model_router._model(route)`
(`llm_call.py:~705`), where `route_name = request.model_category`
("analysis", "synthesis", "vision", "vision_ingest", …).

**Convergence point:** `ModelRouter._model(route)` (`src/llm/model_router.py:316`)
returns a lazy `RoutedModel` adapter; both `llm_call` and direct callers go
through it. This is where the plan's runtime router (`OptimalModelRouter`)
will be consulted — it is the only seam that covers all profile-routed
traffic.

**Side doors (all confirmed, all to be rewired per D-003):**

| Site | What it does | Resolves to today | Problem |
|------|--------------|-------------------|---------|
| `src/ingestion/metadata_extractor.py:19,62` | Tier-1 document metadata extraction (JSON) | `ModelRouter(config).get_model(TaskCategory.ENTITY_EXTRACTION)` → **"synthesis"** (model_router.py:164-168 maps only INTENT_DETECTION→analysis, OCR→special; everything else→synthesis) | **DELETED 2026-10-09** — confirmed ZERO callers (the only historical mention is an aspirational note in `notes/Plan Step 1.txt`); the OneNote plugin uses its own unrelated path-based extractor (`OneNoteMetadataExtractor`). Dead code removed with user approval. |
| `src/ingestion/generic_processor.py:147` | Document processor | Own `ModelRouter(config)` | Same local-construction problem. |
| `src/plugins/skills/base.py:~231` | Tier-1 skill param extraction (`execute_from_query` fallback) | Hardcoded `ChatAgent(provider="ollama", model="mistral")` | Cloud-only deployment breaks: no local Ollama → hard failure. Map → `analysis` profile. |
| `src/plugins/skills/calendar_ops.py:~271` | Tier-1 calendar param extraction | Same hardcoded `ChatAgent` | Same fix. |
| `src/plugins/skills/road_trip_planner.py:~4754` | Follow-up param extraction mid-planning | Same hardcoded `ChatAgent` | Same fix. |
| `ResponseGenerator._synthesis_model` (`src/response/generator.py:334`) | Statement/answer synthesis | `model_router._model(route)` → `.generate()` | Not a door to fix — it already converges through `_model()`. Router seam placement covers it. |

## 2. `models:` config loader

- Parsed in `AppConfig` — `src/config.py:1337` (`models = data.get("models")`),
  `ModelRoute` constructed at `src/config.py:1466`.
- Built-in defaults when the block is absent: `src/config.py:1240-1247`
  (all eight profiles default to `ollama/llama3.1`).
- `ModelRoute` dataclass: `src/llm/modality.py:33` — `provider`, `model`,
  `tier` (+ tools/vision config). Provider binding is simply
  `route.provider`/`route.model`; provider credentials/base_url come from
  the `providers:` block (`AppConfig.providers`, see
  `src/llm/llmrequest.py:_resolve_providers`).
- The spec's per-profile `routing:` block extends the loader here
  (config.py:1337-1466 + modality.py dataclass) with code defaults.

## 3. `data/model_profiles.json` — writers and readers

- **Store:** `ModelProfileStore` — `src/llm/model_profiles.py`
  (`_DEFAULT_PROFILE_PATH = ./data/model_profiles.json`, line 48).
- **Constructed at startup:** `src/main.py:497-501` (passed into the
  `CapabilityResolver`).
- **Probing:** `src/llm/capability_resolver.py` imports symbols from
  `model_profiles` (line 28); probe timeout `_PROBE_TIMEOUT = 120`
  (`model_profiles.py:49`, "a cold local model can be slow to load").
- **`text_routing_fallback` / `text_execution_fallback` readers:**
  - `src/llm/capability_resolver.py:348,550,564-565,577` — copied into
    resolved capabilities.
  - `src/skills/prompts.py:16` — referenced (comment/docstring) as the
    signal for two-phase text tool-calls.
  - Defined/serialised in `src/llm/model_profiles.py:25-26,72-73,98-113`.
- `src/llm/currency.py:27` mentions the file in a comment only (shared
  atomic-write helper), not a field reader.
- **Implication:** consolidation blast radius is small (resolver + main +
  the store itself); keep the schema additive per REQ-006.

## 4. `num_ctx`, `keep_alive`, `think` — set nowhere by the app

- Grep over `src/**`: `num_ctx` — **0 hits**. `keep_alive|keep-alive|keepalive`
  — 1 hit, a comment in `src/llm/llmrequest.py:50`. No `think` option is ever
  sent.
- **Correction from live recon (2026-10-09): the 32k context is NOT Ollama's
  native default — it is a machine environment variable:
  `OLLAMA_CONTEXT_LENGTH=65536`** (set at the Windows machine level;
  `OLLAMA_MODELS=D:\ai\Ollama_models`, `OLLAMA_API_BASE` also set). Ollama
  applies it to every request that does not pin `options.num_ctx`, clamped
  to the model's native ceiling (32768 for mistral) — which is exactly the
  8.1 GB residency observed. This **strengthens** the case for plan
  Phase 4: pinned `num_ctx` must override this env per request, or every
  model pays max-ctx KV cache forever.
- The OpenAI-compat client (`openai` SDK, `ChatAgent`
  `src/llm/llmrequest.py:271,435`) will need `extra_body` passthrough —
  **TASK-003 VERDICT (2026-10-09, live-tested on Ollama 0.40.0):**
  - `keep_alive` **works** on the compat endpoint via top-level body field
    (resident model showed a 5-minute `expires_at`; warm call 0.2 s).
  - `options.num_ctx` is **IGNORED** on the compat endpoint: a clean load
    with `options.num_ctx=2048` via `/v1/chat/completions` came back with
    `context_length=32768`, while the identical options via native
    `/api/generate` produced `context_length=2048`.
  - **Phase 4 mechanism decided (hybrid):** `keep_alive` and `think` ride
    the existing OpenAI-compat client via `extra_body`; **`num_ctx` pinning
    requires the native `/api/chat` transport for Ollama** (partial
    adoption of spec ALT-004 — only when pinned options are present; the
    compat path stays the default).

## 5. Embedding model

- RAG uses **ChromaDB's built-in embedding function** (ONNX
  all-MiniLM-L6-v2, in-process). `chromadb.PersistentClient` is constructed
  with **no** `embedding_function` at `src/main.py:626` (app) and
  `src/cli.py:83,118` (admin CLI).
- The installed ONNX Runtime reports `AzureExecutionProvider` and
  `CPUExecutionProvider`; this environment's embedder therefore has no GPU
  footprint. The optimizer checks installed providers and subtracts an
  operator-measured amount supplied with `--embedding-vram-mb` when an
  accelerator-backed provider is present. Provider presence alone does not
  imply a measurable GPU allocation.

## 6. Prompt / telemetry logs

- `src/llm/llm_trace.py` prints to **console only** (opt-in
  `CORA_TRACE_LLM=1`); `data/cora.log` is INFO-level and contains no
  prompts.
- `CORA_TRACE_FILE` enables the JSONL sink in `llm_trace.py`; records include
  timestamp, output label, model, elapsed time, character counts and a
  `prompt_tokens` estimate (combined prompt/system characters divided by
  four). It is explicitly an estimate, not Ollama's tokenizer count.
- `CORA_TRACE_ANALYSIS_PROMPTS=1` opts in to retaining analysis prompt and
  system bodies. Without `CORA_TRACE_FILE`, the sink writes
  `data/llm_traces.jsonl`. Prompt bodies can contain personal context.
- Optimizer `--prompt-log` defaults to `CORA_TRACE_FILE`, then to
  `data/llm_traces.jsonl` when that file exists. Context-floor derivation
  prefers recorded token estimates and remains compatible with older
  character-only records. Provider usage values (`prompt_eval_count`,
  `eval_count`, `load_duration`) remain separate in
  `usage_from_response` (`src/llm/llmrequest.py`).

## 7. Turn concurrency model

  is its own thread, so a `contextvar`-based `TurnContext` is per-request
  safe.
  which tracks `_held_by` — prewarm's "skip when busy" check consults this.
  (`src/channels/web.py:_user_priority`); background priority must never
  claim it (spec §11 ingest contract aligns with this).
 busy hosts, concurrent user turns, unverified resident-set overrides,
 foreign resident models, eviction-risk targets, and models without a pinned context. Offline tests
- GPU: NVIDIA RTX 3060, 12288 MiB total.
- Resident measurement: `mistral` 8.1 GB in VRAM **at 32k context**
  (4.4 GB weights + ~3.7 GB KV). `qwen3.5:latest` 6.6 GB on disk.
- They cannot co-reside at native context (14.7 GB > 12 GB). Estimated at 8k
  ctx: ~5.0 + ~4.5 ≈ 9.5 GB — expected to fit; the optimizer's empirical
  verification pass (TASK-041) confirms.
- Measured costs (2026-10-08): cold `qwen3.5` load 25.3 s, warm call 9.1 s;
  statement turn end-to-end ~98 s. Acceptance target: < 25 s.

## 9. Environment / operational notes

- Ollama **0.40.0**, running as the desktop-app-managed pair
  (`ollama app.exe` + `ollama.exe serve`, both started 2026-10-07 21:23).
  Requests spawn a `lib\ollama\llama-server.exe` runner (llama.cpp backend;
  observed args include `--flash-attn auto`, `--keep 4`, `-c` from serve).
- Machine-level env: `OLLAMA_CONTEXT_LENGTH=65536`,
  `OLLAMA_MODELS=D:\ai\Ollama_models`, `OLLAMA_API_BASE` (see section 4).
  No `OLLAMA_KEEP_ALIVE` set.
- **Anomaly RESOLVED (2026-10-09):** the instant eviction was caused by a
  **separate ingest process** the user had running (user diagnosis,
  confirmed by behavior returning to normal once it was stopped: a
  `keep_alive:"5m"` call left `mistral` resident with a 5-minute
  `expires_at`, and a follow-up "warm" call took 0.2 s vs 14.1 s cold).
  Desktop VRAM pressure (10.0 → 11.7 GiB of 12.3 GiB overnight) remains a
  background concern for the fit search's headroom default, not a blocker.
- **`OLLAMA_CONTEXT_LENGTH=65536` was removed from the machine env by the
  user on 2026-10-09.** ⚠ The running `serve` process (started 2026-10-07)
  still carries the old value until Ollama is restarted — observed
  immediately after removal: a compat request still clamped to 32768.
  Pinned `num_ctx` overrides it per request regardless (once Phase 4
  ships), so a restart is a cleanup step, not a blocker.
- `CORA_SKIP_ROUTING_PROBE=1` already exists to skip startup probes
  (documented in `config/app.yaml` skill_docs comment) — the consolidated
  profiler must preserve this switch.
- Existing integration-test convention: `-m integration` marker,
  deselected by default (`pyproject.toml` addopts) — live-host optimizer
  tests follow it.

## 10. Package-name collision: `src/llm/routing.py` already exists (plan F-09)

`src/llm/routing.py` is the **road-trip route lattice** — `Route`,
`RoutePoint`, `get_service`, `format_hours`, `RouteError` — imported by
`src/llm/trip_plan.py:56`, `src/llm/geocoding.py:64`,
`src/llm/exit_match.py:420` and
`src/plugins/skills/road_trip_planner.py:802/3529/3625/3793`.

A package directory silently **shadows** a sibling module of the same
basename. Creating `src/llm/routing/` (the spec's suggested path) broke
every road-trip import above until the package was renamed to
**`src/llm/model_routing/`** (plan decision D-004). The old module was
never touched — `git status` showed it clean, and recovery was the rename
plus consumer-import updates.

Rule for every later phase: the new package is `src/llm/model_routing/`;
never reintroduce `src/llm/routing/` as a package, and check
`TestOldModuleIsGone` in `tests/test_routing_probe.py` keeps holding the
line on the deleted profiler module.

## Phase notes

- **2026-10-09 (Phase 1):** RECON written. `CORA_TRACE_FILE` JSONL sink
  added to `llm_trace.py` with tests (`tests/test_llm_trace_file.py`,
  6 tests; 36 total green with the existing trace/retry suite).
  TASK-003 **complete**: hybrid mechanism decided (see section 4 verdict);
  eviction anomaly resolved (separate ingest process, section 9).
  Discovered `OLLAMA_CONTEXT_LENGTH=65536` (section 4) — the true source
  of the 32k context; removed from the machine env by the user, restart
  pending. **Phase 1 done in full.**
- **2026-10-09 (Phase 2):** Profiler consolidation done in full. Probe,
  store and staleness moved to `src/llm/model_routing/profiler/probe.py`
  (package renamed per F-09/D-004); `src/llm/model_profiles.py` deleted
  with no shim; additive schema (`facts`, `reported_capabilities.thinking`)
  round-trips and old files load unchanged; resolver drift-refresh now
  preserves probe-added keys; `ProfileRouting` + `routing_meta()` wired
  through `config.py`/`app.yaml`. 290 tests green (new
  `tests/test_routing_probe.py`, `tests/test_routing_meta.py`, updated
  `test_model_profiles.py` + downstream `test_llm_call.py` old-import fix).
- **2026-10-09 (Phase 3):** Runtime router core done in full —
  `ollama_state.py` (native endpoints; snapshot cache 2 s), `plan.py`
  (per-entry drop-on-stale), `overrides.py` (mtime-re-read merge),
  `router.py` (`OptimalModelRouter` + `Resolution` + `TurnContext`),
  `ingest.py` (profile lock). Wired under `ModelRouter._model()` with
  `llm_call(step_kind/force/priority)`; TurnContext in web+email
  adapters; `main.py` injects the router into all six skills. All side
  doors closed: `metadata_extractor` on the locked analysis profile
  (⚠ confirmed UNCALLED — RECON §1), `generic_processor`'s dead router
  removed, the three hardcoded skill extractions replaced by the shared
  `_extract_params_via_analysis` helper (no router → skip, never a
  hardcoded model). 613 tests green; no plan on disk = behavioral no-op
  (legacy equivalence verified through the facade).
- **2026-10-09 (Phase 4):** Context pinning shipped and verified LIVE —
  `ChatAgent` gained pinned options; hybrid transport per §4 verdict:
  `num_ctx` ⇒ native `/api/chat` (messages stay OpenAI-format
  internally, converted at the wire boundary both ways incl. tool
  calls/results), `keep_alive`/`think` ⇒ compat `extra_body`. Options
  flow Resolution → RoutedModel → ChatAgent. 636 tests green; live
  integration: pinned ctx=2048 confirmed by `/api/ps`, warm second call
  on identical pins, host left clean. Per-call `[ollama.native]` stats
  logged (load/prefill/decode, spec §7). Also deleted the dead
  `src/ingestion/metadata_extractor.py` (user-approved).
- **2026-10-11 (Lifecycle hooks):** Successful `RoutedModel` calls now
  schedule plan prewarm hooks after releasing the shared LLM lock. Turn-end
  callbacks schedule release of touched `after_turn` models outside the
  effective resident set, then the `after:turn` prewarm. Maintenance uses
  nonblocking `ResourceLock.try_acquire()`; prewarm skips background calls,
  busy hosts, unverified resident-set overrides, foreign resident models,
  eviction-risk targets, and models without a pinned context. Offline tests
  cover lock contention, resident protection, cold-start workhorse context,
  turn release, and completion-hook ordering. This does not run live Ollama.
- **2026-10-11 (Simulator):** Added `FakeOllama` with context-specific measured
  VRAM footprints, LRU eviction, failed oversized loads, timing-shaped
  generation results, and `/api/ps` snapshots. Plan compilation preserves the
  low/high context GPU footprint probes; `simulate` replays trace labels through
  the fake host and accepts an offline `--vram-mb` override. Focused scenario
  tests cover LRU behavior, context reloads, alternate budgets, and a 10-call
  co-resident turn. Validation: focused simulator, CLI, compiler, and router
  tests passed; no live Ollama/GPU/browser/network access.
- **2026-10-11 (Scenario coverage):** Added focused regressions for the
  discrete-host partial-offload rejection versus empirical-host acceptance,
  same-turn `reasoning_strong` decision reuse without final-step reuse, and
  offline `simulate --log --vram-mb` replay. The CLI test explicitly fails if
  it constructs `OllamaState`. Validation: 106 focused fit, router, CLI,
  simulator, and prewarm tests passed; no live Ollama/GPU/browser/network
  access. Remaining §14 generality permutations are not claimed complete.
- **2026-10-11 (Two-phase step kinds):** `llm_call` now resolves the skill
  routing probe with `step_kind="decision"` and the executed skill with
  `step_kind="final"`; single-phase calls keep their existing resolution.
  Regression: `tests/test_two_phase_routing.py` asserts distinct resolutions.
  Validation: 147 two-phase, `llm_call`, and router tests passed; no live
  Ollama/GPU/browser/network access.
- **2026-10-11 (Integration preflight and trip scenario):** The pinned-context
  integration fixture now checks `/api/tags` before unloading; it skips when
  Ollama is unreachable or the configured model is absent. Added the complete
  seven-call trip sequence regression, including turn-end excursion release
  notification. Validation: 231 focused offline fit, router, CLI, simulator,
  prewarm, two-phase, `llm_call`, and pinning tests passed. The integration
  test was compiled but not run; no live host was contacted.
- **2026-10-11 (Text ingest call path):** Added a mocked flow-level regression
  through `MetadataExtractor.extract`, asserting that text extraction resolves
  the `analysis` home with `force="home"` and `priority="background"` and
  returns parsed metadata without live model access. The complete router
  module passed 48 tests. Composed vision/text branch and analysis think-off
  scenarios remain outstanding.
- **2026-10-11 (Binding generality):** Added compiler
  coverage with renamed CPU/GPU model identifiers; analysis eligibility still
  follows profile rank and lender policy, and the vision-ingest firewall
  remains intact. The focused compiler/router/`llm_call` subset passed 153
  tests; the expanded offline routing regression set passed 259 tests.
  Hardware-specific host acceptance remains outstanding.
- **2026-10-11 (Analysis tool firewall):** §14 now states that `analysis` is
  no-tools regardless of serving-model capability and that tool-bearing
  callers use `synthesis`. `llm_call` rejects tool capability declarations,
  requested tool names, explicit schemas, or handlers on `analysis` before
  route resolution. `SubagentRunner` and `PluginToolPolicy` choose `synthesis`
  when tools survive and no profile was specified; explicit tool-free analysis
  remains unchanged. Tool-bearing tests/examples were migrated to `synthesis`;
  its configured allow-list was not broadened. Validation: 176 focused
  LLM-call, two-phase, subagent, tool-policy-config, and policy-cascade tests
  passed.
- **2026-10-11 (Phase 7 composed scenarios):** Added an offline regression
  through text metadata extraction, image-ingest description, and chat vision;
  each reaches its distinct `analysis`, `vision_ingest`, or `vision` fake
  model. Added a facade-to-provider-adapter regression proving the plan's
  `analysis.think=false` option survives routing. Validation: 336 focused
  offline routing/scenario tests passed, including fit, compiler, router,
  simulator, prewarm, pinning, skill, and tool-policy suites. No live host or
  provider was contacted. Physical CPU/iGPU/AMD acceptance remains open.
- **2026-10-12 (Profile-home cold start and residency evidence):** Live app
  logs showed analysis calls using the synthesis model because the router
  treated optimizer `cold_start` metadata as a runtime override. Runtime and
  simulator now always begin with the requested profile home; eligible
  resident alternatives remain available afterward. Routing INFO logs record
  profile/model/reason, and lifecycle prewarm logs the actual post-load
  resident snapshot or warns when an existing planned resident was evicted.
  Tests cover empty-start analysis → synthesis → analysis home selection,
  resident-alternative fallback, tight-budget steady state, and fake-host
  co-residency. The optimizer's verified set remains a capacity result, not a
  claim about live residency. Live Ollama acceptance is still required.
