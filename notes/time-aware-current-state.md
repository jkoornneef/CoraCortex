# Time awareness — current state & what's left

**Status: 2 of 5 tranches shipped. Suite: 2061 passed, 62 skipped, 0 failures.**

Last updated: 2026-10-01

---

## 1. Why this exists

An LLM is a function, not a process. It has no clock, no timer, and no memory
between calls, so its only sense of "now" is its training cutoff. Two failure
modes follow:

1. It answers with a stale or invented date.
2. It cannot tell that ten minutes passed between two messages — the history is
   an ordered list with no timestamps, and generation takes the same few
   seconds whether the real gap was 1 second or 3 hours.

The governing principle:

> **The framework owns the clock; the model reads time and requests waits,
> it never keeps time itself.**

Concretely: the model never does date arithmetic (it is bad at it, especially
on small local models). The framework precomputes and tells it.

---

## 2. Shipped so far

### Tranche 1 — read side ✅

| Piece | Location |
|---|---|
| `monotonic()` + `sleep()` coherent across all 3 clock modes | `src/clock.py` |
| Core module: `fmt_duration`, `resolve_local_tz`, `time_header`, `stamp_prompt`, `TIME_SYSTEM_RULES`, `TimeState` | `src/llm/time_awareness.py` (new) |
| `get_current_time` agent tool (21st → 22nd tool) | `src/llm/agent_tools.py` |
| `_stamp_time_header()` — one choke point before all branches | `src/llm/llm_call.py:374-420` |
| `TimeState` / `time_awareness` on the request | `src/llm/modality.py` |
| `TimeAwarenessConfig` block; `system_event_tick_seconds` 60 → 10 | `src/config.py`, both YAMLs |
| `timezone: ""` key | all 3 `data/memory.json*` files |

Design decisions locked in:

- **Header on the user message, never the system prompt.** A system prompt that
  changes each turn goes stale mid-conversation and defeats prompt caching.
- **Both local and UTC, always precomputed.** The machine's timezone is
  authoritative. A user-reported timezone must never shift the header; the UTC
  value is always present as an unambiguous reference. The model never converts.
- **Elapsed, not just absolute.** `"since last turn: +4m12s"` beats two ISO
  timestamps the model would have to subtract.
- **One clock.** All time flows through `src/clock`, which is injectable and
  freezable for tests. Never call `datetime.now()` in LLM code.

### Tranche 2 — `_timing` on tool results ✅

`attach_timing()` in `src/llm/time_awareness.py`. Every tool result now carries
`{"tool", "started_at", "duration"}` so the model can tell a 200 ms lookup from
a slow network fetch. Threaded through `llm_call` / `generator` →
`RoutedModel.generate_with_tools` → `ChatAgent.run` as `time_awareness: bool`.

Three decisions worth not re-litigating:

1. **Sibling injection, not nesting.** `_timing` is added as a *sibling* key, so
   the tool's own contract is untouched (`result["content"]` still works). Only
   scalars and dicts that already carry a `_timing` key get nested under
   `result`. The first attempt nested everything and broke every consumer.
2. **The two dispatch paths are deliberately NOT unified** (see §4).
3. **Timing can never eat a tool result** — `attach_timing` is called outside
   the handler's `try/except`. Metadata must not destroy data.

---

## 3. What still needs doing

### Tranche 2.5 — wire up `TimeState` ⚠️ *do this next*

**`TimeState` is built and tested, but nothing constructs one.** Every path
currently emits `now`-only headers because the conversation layer does not own
an instance. Until this lands, the `[note: last turn was 4m12s ago]` behaviour
never fires in production.

The conversation layer must hold one per conversation (same pattern as
`SkillSession` — never a module singleton) and pass `time_state=`. This is
small work but it is what makes the feature actually do anything beyond
telling the model today's date.

### Tranche 3 — date/time arithmetic tool

Give the model a way to *compute* rather than guess: "what's the date 3 weeks
from now", "how many days until X". This is the payoff of the precomputation
discipline — the tool does the arithmetic, the model reads the answer.

### Tranche 4 — waiting and deferral

- `wait` — block in-turn, **10 s cap**, then fall back to scheduling
- `schedule_followup` — via `SystemEventRunner` (`scope='system'` calendar rows,
  already has `fired_at`, downtime catch-up, resource-lock backoff; tick is now
  10 s)
- `wait_until` — deferred variant

### Tranche 5 — named timers + promised-wait nudge

- `mark()` named timers
- A nudge when the model says it will wait but doesn't

---

## 4. LLM layer rework — what the time work exposed

The tranche-2 work required adding one boolean to three layers and touched
**8 edit points across 4 files**, breaking **5 test doubles**. That friction is
the real signal. There is genuine duplication here, and it is worth a dedicated
rework pass rather than accumulating more forks.

### 4.1 The big one: two parallel answer paths

**These are near-fully disjoint in production:**

| Path | Purpose | Production callers |
|---|---|---|
| `src/llm/llm_call.py` | Policy + routing choke point for any LLM call | `main.py:1913` (orchestrator path only) |
| `src/response/generator.py` | RAG answer-synthesis over retrieved evidence | `main.py:1696, 1802, 1823` (the user-facing chat path) |

The user-facing chat answer goes through `generator.py`. The orchestrator goes
through `llm_call`. The generator **bypasses `llm_call` entirely** and calls
`generate_with_tools` directly at `generator.py:462`.

### 4.2 What the two paths duplicate

Only skill *selection* has been de-duplicated (shared
`resolve_skill_for_prompt`). Everything else is forked:

| Concern | `llm_call.py` | `generator.py` | Status |
|---|---|---|---|
| Skill resolution | `557-568` | `401-407` | ✅ shared |
| Time header stamping | `492-494` | `415-417` | ⚠️ helper shared, call site duplicated; generator hardcodes `time_state=None` |
| "Is time awareness on" flag | `500-503` | `418-421` | ❌ near-identical 3 lines, written differently |
| System-prompt assembly | `632-641` | `422-459` | ❌ duplicated and divergent |
| Choosing which tools to expose | `511-534` | `296-350` | ❌ two independent implementations |
| Stripping `load_skill` | `581-590` | `430-447` | ❌ re-implemented inline, as a bare `"load_skill"` literal |

### 4.3 Real bugs found while mapping (all verified)

These are not stylistic — each is a behavioural defect.

1. **🔴 The timezone override never reaches the LLM.**
   `llm_call.py:397` calls `resolve_local_tz()` with **no arguments**. The
   `memory_store` and `config` parameters of `resolve_local_tz`
   (`time_awareness.py:95`) are therefore **dead** — no production caller ever
   passes them. A timezone the user sets in the UI **never appears in the
   `[now: ...]` header**. Meanwhile the UI reads the timezone through a
   *different* algorithm (`main.py:_detect_local_tz`), so the two disagree.

2. **🔴 Capability allow-list doesn't constrain synthesis.**
   `llm_call.py:528-531` passes `caps_allowed=caps.tools_allowed` to
   `resolve_agent_tools`. `generator.py:344-348` passes only `caps_tools` and
   `caps_disallowed`. So a model profile's `tools.allowed` constrains the
   orchestrator path but **silently does nothing on the user-facing synthesis
   path** — a policy hole, not just an inconsistency.

3. **🟡 Dead third `generate_with_tools` — `generator.py:729-828`.**
   No production caller. It is stale relative to everything: doesn't pass
   `time_awareness`/`text_tool_calls`/`stop_after_tool_call`, reaches the model
   via a *different route* (`get_tools_route()` vs the live path's
   `get_synthesis_route()`), and inlines a **fourth** time source at `:780`.

4. **🟡 `datetime.now()` called directly, bypassing `src/clock`.**
   `_today_iso()` is defined **twice**, byte-identically:
   `generator.py:831` and `src/query/action_classifier.py:321`. Both call
   `datetime.now(timezone.utc)` directly, violating the one-clock rule — which
   means these are **untestable under freeze** and silently wrong in tests that
   simulate a date. `src/clock.py:82` already provides the correct call.

5. **🟡 A fourth, independent time-stamping path.**
   `src/plugins/skills/calendar_ops.py:242-243` injects its own
   `"Today's date is {today}."` into the extraction prompt, built from
   `_clock_now().strftime("%Y-%m-%d")`. Unaware of the header system; a
   parallel mechanism.

6. **🟡 Three copies of the Windows→IANA timezone map.**
   `time_awareness.py:143`, `main.py:260`, `microsoft/calendar_sync.py:126`.
   They **do not agree**: `main.py`'s map has `India Standard Time`,
   `Arabian Standard Time`, `New Zealand Standard Time` which
   `time_awareness`'s lacks. The docstring at `time_awareness.py:141`
   documents the duplication rather than removing it.

7. **🟡 Two route-selection methods disagree.**
   `_synthesis_model` (`generator.py:264-280`) and `_synthesis_route`
   (`generator.py:284-294`) both select a model. `_generate_with_calculate`
   uses **both** (`:365` for tools, `:377` for the model) — so tool schemas can
   come from one route while the model comes from another.

8. **🟡 Both answer paths reach into `ModelRouter` privates.**
   `generator.py:331, 341, 377` and `llm_call.py:546`. No public boundary
   exists, which is why the two drift.

9. **🟢 Inconsistent plumbing style for the same value.**
   `ResponseGenerator.time_awareness` is a loosely-typed attribute set
   *after* `__init__` (`main.py:462`) and read defensively via
   `getattr(self, ..., None)`. `llm_call` receives `request.time_awareness`
   explicitly. Same value, two styles — the `getattr` defensiveness exists
   only because tests build the generator via `__new__`.

### 4.4 The threading tax (concrete)

Adding one boolean required edits at:

```
llmrequest.py:240      ChatAgent.run  — declaration
llmrequest.py:291,335  — two use sites
model_router.py:60     RoutedModel.generate_with_tools — declaration
model_router.py:101    — forwarded in the LOCKED branch
model_router.py:115    — forwarded in the UNLOCKED branch  (same method!)
model_router.py:232    _FactoryRoutedModel.generate_with_tools — full re-declaration
model_router.py:247    — forwarded
llm_call.py:500-503    enabled-flag computation
llm_call.py:604,627    two call sites
generator.py:418-421   duplicated enabled-flag computation
generator.py:469       call site
generator.py:816       MISSED (dead code)
```

Note `RoutedModel.generate_with_tools` forwards the flag **twice** because it
has a locked and unlocked branch — every future flag pays that cost twice in a
single method.

### 4.5 Test-double brittleness

Five test doubles across four files hand-mirror the 9-parameter signature:

- `test_phase_b_integration.py` — `FakeModel:50`, `FakeToolModel:75`
- `test_two_phase_routing.py` — `ScriptedModel:51`
- `test_tool_allowlist.py` — `_FakeModel:252`
- `test_generator_synthesis_prompt.py:34` — uses `**kwargs`, **immune**

That one immune double is the tell: the enumerating style was already failing to
be maintained before this change.

---

## 5. Suggested rework shape

Roughly in dependency order. Each item is independently valuable, so this can
be sliced.

### Step 1 — Fix the two red bugs (small, high value, no rework needed)

- Thread the `memory_store`/config into `resolve_local_tz` so the user's
  timezone actually reaches the header. Ideally: resolve the timezone **once**
  at startup and pass the resolved `tz_name` down, rather than each call site
  re-deriving it.
- Pass `caps_allowed` in `generator.py:_route_tools`.

### Step 2 — Replace the flag threading with an options object

A `ToolRunOptions` / `GenerationOptions` dataclass passed as one kwarg collapses
~8 edit points to ~3 and makes the next flag free. Also collapses the
locked/unlocked double-forwarding and de-brittles the five test doubles.

### Step 3 — Unify the two dispatch paths in `llmrequest.py`

`~20 of ~22 lines are duplicated`. They also **diverge in three ways beyond the
error string**:

| | `_dispatch_tool` | inline native loop |
|---|---|---|
| Missing handler | JSON payload (`:165`) | bare string, **not JSON** (`:323`) |
| `attach_timing` guarded | **no** — a bug eats the result | **yes** (`:335-346`) |
| Elapsed measured | before the attach call | at the attach site |

The wording difference (`"No handler registered for tool 'X'"` vs
`"Error: Tool X not found"`) is a **user-visible string** and is pinned by test.
Unify behind one function with an explicit `not_found_message` parameter, and
adopt the safer guarded-timing semantics in both.

### Step 4 — Converge on one answer path

The real prize. `generator.py` should become a *caller* of `llm_call` rather
than a parallel implementation — keeping its synthesis-specific concerns
(context formatting, citation enforcement) as inputs to the shared path, not as
a fork of the routing/time/tool machinery. This retires duplication in §4.2 in
one move and makes future cross-cutting features (time, memory, plugins)
apply to the user-facing path automatically instead of needing two edits.

### Step 5 — Delete the dead code and converge the time helpers

- Delete `generator.py:729-828` (after confirming nothing external uses it).
- Collapse `_today_iso()` to one definition on `src/clock`.
- Fold `calendar_ops.py`'s date injection into the header system, or document
  why it must stay separate.
- One Windows→IANA map, imported everywhere.
- Decide which of `_synthesis_model` / `_synthesis_route` is authoritative.

---

## 6. Open questions

1. **Is `_resolve_tz` the right owner?** `time_awareness._tzinfo_for` delegates
   to `src/stores/calendar_store._resolve_tz` for IANA→tzinfo — a *store*
   owning a general utility. Worth promoting to `src/clock.py` or a new
   `src/tz.py` so both the calendar and LLM layers can depend on it without
   reaching sideways into a store.
2. **Should the timezone be resolved once at startup** rather than per call?
   Currently every `_stamp_time_header` re-derives it. If a user changes their
   timezone mid-session, when should the header notice?
3. **Does the synthesis path *want* `caps_allowed`?** Fixing bug #2 assumes the
   answer is yes. If synthesis is deliberately meant to bypass model-profile
   tool allow-lists, that's a legitimate design choice — but it should be
   explicit and documented, not an accident of which kwargs were passed.
4. **How much does `TimeState` buy?** Before building tranche 4/5, it's worth
   confirming the model actually uses the elapsed interval. If tranche 2.5 is
   wired and the interval doesn't change behaviour, the wait/tranche-4 tooling
   may be premature.

---

## Appendix — file map

| Path | Role |
|---|---|
| `src/clock.py` | Single time source. 3 modes: real / offset / freeze |
| `src/llm/time_awareness.py` | Tranche 1 + 2. Header, formatting, `TimeState`, `attach_timing` |
| `src/llm/llmrequest.py` | `ChatAgent`, two tool-dispatch paths |
| `src/llm/model_router.py` | `RoutedModel`, `_FactoryRoutedModel` — two `generate_with_tools` |
| `src/llm/llm_call.py` | Path A. Policy + routing choke point |
| `src/response/generator.py` | Path B. RAG synthesis (bypasses A) |
| `src/llm/agent_tools.py` | 22 tools incl. `get_current_time` |
| `src/scheduler/system_events.py` | `SystemEventRunner` — backing for tranche 4 |
| `src/stores/calendar_store.py` | `_resolve_tz` — IANA→tzinfo |
| `src/main.py` | Wiring; `_detect_local_tz` (duplicate detector) |
| `tests/test_time_awareness.py` | Tranche 1 + 2 tests |
| `tests/test_generator_synthesis_prompt.py` | Pins `_SYNTHESIS_GROUNDING` |
| `tests/test_tool_pipeline.py` | Dispatch-path tests incl. timing guards |