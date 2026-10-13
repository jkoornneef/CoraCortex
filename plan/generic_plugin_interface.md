# Generic Plugin Interface — Research

> Status: research + **implemented** (2026-10-17) — see `src/plugins/host.py`,
> `src/plugins/builtins.py`, and the registration block in `src/main.py`.
> Scope: **capability plugins (SkillPlugin)** and **orchestrator plugins**.
> Out of scope: ingestion plugins (DocumentPlugin) and file converters (ConversionRegistry).
> Date: 2026-10-17.

Goal: measure how much of each family is hard-coded today (invocation
triggers, launch wiring, config shapes, folder layout) versus already soft,
and how much could become launch-time enumeration of named files under a
central include line — with re-launch required to pick up new plugins.

---

## 0. Design philosophy (confirmed)

**Code-first, LLM second.** The two families differ in *who leads*:

| Family | LLM role | Plugin role | Example |
|---|---|---|---|
| **Orchestrator** | **Recognize** which plugin should handle the turn; then **assist** (extract entities, draft prose) | **Direct and control** the workflow — state machine, next question, side effects | “I want to plan a driving vacation” → LLM picks `road_trip` orchestrator → plugin asks “to where?” → user: “the US capitol” → LLM extracts *Washington DC* → plugin stores it and continues the phase |
| **SkillPlugin** | **First by nature** — the LLM decides to call the tool during a turn | **Assist / enhance** the LLM (deterministic side effect or lookup) | math, time, currency conversion, weather |

Implications for soft-coding:

1. Soft discovery must not turn orchestrators into LLM-driven free-form
   agents. Activation stays “LLM picks by description”; once active, the
   **plugin owns the turn** (already true in `_answer` step 0).
2. SkillPlugins stay LLM-invoked; the soft path is *registration and
   config*, not changing who calls whom.
3. **SKILL.md-backed skills** are intentionally tied to base code / skill
   docs roots — they do **not** need self-discovery. Leave that path alone.
4. Hard problem to extract: **launch wiring in `main.py`** (construct +
   register). Secondary: **config.py AppConfig fields** per plugin.
5. **Config shape (agreed direction):** one named file per plugin under
   `config/` — e.g. `config/road_trip_planner.yaml` (or `.json`). The
   **plugin code** reads that file and returns a **common config** that
   always includes `is_enabled`. Extended settings stay inside the
   plugin’s own config object and are used only by that plugin. Host code
   must not need a new AppConfig field per plugin.

---

## 1. Where we are today

### 1.1 Family map (in-scope only)

| | Capability (SkillPlugin) | Orchestrator |
|---|---|---|
| **Base class** | `src/plugins/skills/base.py` → `SkillPlugin` | `src/plugins/orchestrators/base.py` → `OrchestratorPlugin` |
| **Registry** | `SkillRegistry` (`skills/registry.py`) held on `AppRegistry.skill_registry` | `OrchestratorRegistry` (`orchestrators/registry.py`) held on `AppRegistry.orchestrator_registry` |
| **Config file** | `config/capabilities_plugins.yaml` (`capabilities_plugins:` block) | `config/orchestrator_plugins.json` |
| **Config load** | `_load_capabilities_block()` in `src/config.py` → per-plugin dataclasses on `AppConfig` | `load_configs()` in `orchestrators/config.py` → `ShoppingConfig` / `VacationConfig` |
| **Launch registration** | Hand-written in `PersonalAssistant.__init__` (`src/main.py` ~799–890) | Hand-written in same `__init__` (~892–936) |
| **Invocation** | Two-phase: `ActionClassifier` → tool schemas / `execute_from_query` | Active-orchestrator intercept in `_answer` + classifier `activate_orchestrator` |
| **Scheduled work** | n/a | `run_orchestrator_checkins()` on `system_event_tick` cadence |
| **Instances today** | web_search, email_ops, calendar_ops, todo_ops, road_trip_planner, flight_planner (+ AgentTools: currency, weather, …) | vacation_planner, shopping_coordinator |

There is also a **third** capability surface that is *not* a SkillPlugin:
LLM agent tools (`convert_currency`, `get_weather`, `read_file`, …) live in
a module-level literal `_TOOL_DEFS` / `_REGISTRY` in
`src/llm/agent_tools.py`. Currency/weather *look* like capabilities in
`capabilities_plugins.yaml`, but the tool the model calls is an AgentTool
with a hardcoded schema + handler. SKILL.md documents under `skills/`
merely *instruct* the model to call those tools.

### 1.2 Already soft (no design work needed here)

| Mechanism | How it works | Evidence |
|---|---|---|
| **Enable / disable** | Config `enabled: false` → instance never registered → invisible to classifier | `orchestrator_plugins.json.sample`, `capabilities_plugins.yaml`; main.py gates on `enabled` |
| **Orchestrator activation trigger** | LLM reads *name + description* from the live registry and returns `activate_orchestrator` | `ActionClassifier.classify` builds catalogue from `orchestrator_registry.list_all()`; no keyword table |
| **Skill routing catalogue** | Capabilities (name, description, side-effects) collected from `SkillRegistry.all_capabilities()` | `ActionClassifier.classify(query, capabilities)` |
| **Orchestrator handoff** | Pipeline step 0: `get_active()` + `can_handle()` then `handle_message(...)` — generic for any `OrchestratorPlugin` | `main.py:_answer` ~2509–2564 |
| **Check-ins** | Generic loop over the single active orchestrator; `check_in()` is optional on the ABC | `main.py:run_orchestrator_checkins` ~3109 |
| **Sticky plugin mode** | `SkillPlugin.WANTS_PLUGIN_MODE` + `owns_message()` — base class, not per-skill main.py hooks | `skills/base.py` |
| **SKILL.md discovery** | Folder scan of `skills/<name>/SKILL.md` (+ configurable roots); frontmatter catalog; `load_skill` progressive disclosure | `SkillLibrary.discover`; `skill_docs.roots` in app.yaml |
| **Handler wrapping** | `SkillRegistry.get_handlers()` wraps any skill’s `execute` with exception safety | `skills/registry.py` |
| **Config degradation** | Missing/malformed capability or orchestrator config falls back to defaults; never blocks boot | `_load_capabilities_block`, `load_configs` |

### 1.3 Hard-coded (the soft-coding surface)

#### A. Launch wiring — `main.py` is the only registrar

Every in-scope plugin is constructed and registered by name in one
4800-line init path. There is no type map for capabilities (unlike
ingestion’s `PluginRegistry.BUILT_IN_PLUGINS`) and no factory for
orchestrators.

| Plugin | What main.py does by hand |
|---|---|
| web_search | Builds config dict from `config.web_search.*`, constructs, `register_skill` |
| email_ops / calendar_ops / todo_ops | Constructs with store kwargs, always registers (no enable gate) |
| road_trip_planner | `if config.road_trip_planner.enabled:` import class, construct with `llm_call` + config + `calendar_store`, register |
| flight_planner | Same pattern, different deps |
| All skills (loop) | Hardcoded name list for `set_model_router` injection (~881–890) |
| vacation_planner | `if orch_configs.vacation.enabled:` construct with `TripStore`, register on orchestrator registry |
| shopping_coordinator | Same + ShoppingStore, browser flags, locale country |

Adding a new SkillPlugin or OrchestratorPlugin today requires editing
`main.py` (and usually `config.py` for AppConfig fields). Re-launch is
already required; the missing piece is that *discovery* is not automatic
even after relaunch.

#### B. Config shape — closed dataclasses, closed key sets

**Capabilities.** `_load_capabilities_block()` reads the YAML mapping, then
`AppConfig.from_file` picks **known keys only**:

```text
web_search_data = capabilities_data.get("web_search", {}) or {}
currency_data   = capabilities_data.get("currency", {}) or {}
weather_data    = capabilities_data.get("weather", {}) or {}
routing_data    = capabilities_data.get("routing", {}) or {}
geocoding_data  = capabilities_data.get("geocoding", {}) or {}
exits_data      = capabilities_data.get("exits", {}) or {}
road_trip_data  = capabilities_data.get("road_trip_planner", {}) or {}
flight_data     = capabilities_data.get("flight_planner", {}) or {}
```

Each maps to a dedicated dataclass (`WebSearchConfig`, `CurrencyConfig`, …)
assigned to a named field on `AppConfig`. An unknown
`capabilities_plugins.my_plugin:` block is silently unused. Nested keys
(e.g. road trip `meals:`) are also unpacked by hand.

**Orchestrators.** `OrchestratorConfigs` holds two fixed fields
(`shopping`, `vacation`). `is_enabled(name)` is an if/elif on those two
names; unknown names default to `True` but have no config object.
`load_configs()` only reads `shopping_coordinator` and `vacation_planner`
keys from the JSON.

**Consequence:** soft-coding registration alone is not enough — the config
layer must also accept open entries (dict of name → settings) or the new
plugin cannot be configured without editing `config.py`.

#### C. Agent tools — closed registry literal

`_TOOL_DEFS: list[AgentTool]` in `agent_tools.py` (~line 900) is a
module-level list of 22 tools. `_REGISTRY` is derived once. There is no
`register_tool()` public API (already flagged in
`notes/llm_model_refactor.md` §3.4). Currency and weather “capabilities”
are configured in YAML but their *tool* half is still a core edit.

#### D. Constructor / dependency injection is per-plugin

Skills and orchestrators take different DI:

| Plugin | Constructor deps beyond config |
|---|---|
| calendar_ops | `calendar_store` |
| todo_ops | `todo_store` |
| email_ops | chat email config |
| road_trip_planner | `llm_call`, `calendar_store`, planner config |
| flight_planner | `llm_call`, planner config |
| vacation_planner | `trip_store` (SQLite under data_root) |
| shopping_coordinator | `shopping_store`, browser/timeouts, country |

A generic loader must either (1) pass a shared **context object** (stores,
llm_call, model_router, …) and let plugins pull what they need, or (2) keep
small per-type factory functions in a central include list. There is no
standard `create(deps, config)` entry point on either ABC today.

#### E. Invocation triggers — soft for orchestrators, mixed for skills

- **Orchestrators:** soft. Catalogue is registry-driven; the LLM decides
  from description. Hallucinated names are rejected
  (`ActionClassifier` checks `orchestrator_registry.has`). Good baseline.
- **SkillPlugin routing:** soft *once registered* (capabilities list).
- **Skill enablement / presence:** hard (main.py).
- **Plugin-mode stickiness:** soft on the base class, but each skill must
  opt in (`WANTS_PLUGIN_MODE`) and optionally implement `owns_message`.
- **Clear phrases** (“never mind”, …) are a shared regex tuple on the base
  module — already common, not per-plugin main.py code.

#### F. Template / folder layout

| Surface | Folder template? | Relaunch pickup? |
|---|---|---|
| SKILL.md documents | Yes — `skills/<name>/SKILL.md` + `skill_docs.roots` | Yes (`SkillLibrary.discover` at startup) |
| Capability Python plugins | No — flat modules under `src/plugins/skills/*.py` | n/a (code import) |
| Orchestrator Python plugins | Package layout `src/plugins/orchestrators/<name>/` but only shopping + vacation exist; no discovery of further packages | n/a |
| Capability config | Single YAML with fixed keys | Relaunch to re-read |
| Orchestrator config | Single JSON with fixed keys | Relaunch to re-read |
| Agent tools | No | No |

The **only** folder-named-file pattern in the in-scope families is SKILL.md.
That is the closest existing model for “put a named file in a known folder;
relaunch to activate.”

---

## 2. Soft-coding inventory (what *could* move, by effort)

User constraints: re-launch to pick up files is fine; one central config
line (or folder listing) to include a plugin is fine; prefer enumerating
named files at launch.

### 2.1 High leverage, low risk

| Change | Softens | Notes |
|---|---|---|
| **Central include list** for capability + orchestrator plugins (one YAML/JSON list of `id → import path` or `module:Class`) | Launch wiring | main.py becomes “iterate list”; new plugin = drop file + add one line (or drop folder with manifest). Matches user allow-list for a central line. |
| **Open orchestrator config map** — `dict[str, dict]` instead of two typed dataclasses; pass raw settings into plugin ctor | Config shape | Keep Shopping/Vacation as optional typed helpers for back-compat. |
| **Open capability config map** — `capabilities_plugins.<any_name>:` → settings dict handed to factory | Config shape | Existing dataclasses can stay as constructors for built-ins. |
| **`register_tool()` on agent_tools** | Tool registry | Already planned in llm_model_refactor §3.4; plugins call it at import. |
| **Standard factory signature** on both ABCs, e.g. `create(deps: PluginDeps, config: dict) -> Self` | DI | `PluginDeps` carries model_router, llm_call, stores, registry, locale, data_root. Built-ins migrate first. |

### 2.2 Medium — folder enumeration of code plugins

Model after `SkillLibrary.discover`:

```text
plugins/                          # or src/plugins/discovered/
  capabilities/<name>/
    plugin.py                     # must expose SkillPlugin subclass
    plugin.yaml                   # optional: enabled, config overrides
  orchestrators/<name>/
    plugin.py                     # must expose OrchestratorPlugin subclass
    plugin.yaml
```

Launch sequence: for each folder, if listed in a central `include:` (or if
`plugin.yaml` exists and `enabled: true`), import, call `create(deps,
config)`, register. Re-launch required — consistent with user rules.

Risks / non-goals:
- Arbitrary import of untrusted folders is a security boundary; keep an
  explicit include list or a single user-owned root under config/.
- Orchestrators are large packages (vacation ~2300 lines + store +
  models + prompts). “Locate a template file” softens **registration**, not
  the phase machine itself — that code still ships as Python.
- Stores and SQLite schemas stay per-plugin; factories must create them
  under `data_root` consistently.

### 2.3 Hard / low value to soft-code

| Item | Why leave in code |
|---|---|
| Orchestrator phase machines, prompts, extractors | That *is* the plugin body; YAML cannot replace it |
| ActionClassifier prompt construction | Already registry-driven; only grows with more description text |
| Tool-policy cascade | Orthogonal security layer; not a discovery problem |
| Model routing profile vocabulary | Closed on purpose (config.py comment): avoids private profile names |

### 2.4 Boundary: what “plugin” means for each family

```text
                    ┌─────────────────────────────┐
                    │  Soft today / soft target   │
                    │  • enable flag              │
                    │  • name + description       │
                    │  • constructor config keys  │
                    │  • tool schema (Skill)      │
                    │  • activation via classifier│
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │  Must stay Python (body)    │
                    │  Skill.execute / get_context│
                    │  Orchestrator.handle_message│
                    │  Orchestrator.check_in      │
                    │  phase logic, stores        │
                    └─────────────────────────────┘
```

Soft-coding “invocation triggers” for orchestrators is **already done**.
The real gaps are **launch enumeration** and **open config maps**.

---

## 3. Add-a-plugin checklists (post-implementation, 2026-10-17)

### 3.1 New SkillPlugin

1. Write `src/plugins/skills/my_skill.py` implementing the ABC.
2. Write a factory in `src/plugins/builtins.py`:
   `(deps: PluginDeps, cfg: PluginConfig) -> instance | None`.
3. Append `("my_skill", create_my_skill)` to `CAPABILITY_FACTORIES`.
4. Ship `config/my_skill.yaml.sample` (`enabled: true` + private keys).
5. Tests. Re-launch. **No `main.py` edit.**

### 3.2 New OrchestratorPlugin

1. Write package `src/plugins/orchestrators/my_orch/` (models, store,
   prompts, planner class).
2. Factory in `builtins.py` → append to `ORCHESTRATOR_FACTORIES`.
3. Ship `config/my_workflow.yaml.sample`. Optional typed config via
   `from_dict` on a small dataclass (not AppConfig).
4. Description quality matters — activation is LLM-driven from description.
5. Tests. Re-launch. **No `main.py` edit.**

### 3.3 SKILL.md (unchanged)

1. Create `skills/<name>/SKILL.md` with frontmatter.
2. Optionally add root under `skill_docs.roots`.
3. Re-launch. Still no `main.py` edit; still not on the plugin host.

---

## 4. Related surfaces (adjacent, not redesigned here)

| Surface | Relation |
|---|---|
| **SKILL.md / SkillLibrary** | Soft discovery model to copy; progressive disclosure + exclude_from_routing already solved |
| **AgentTools `_REGISTRY`** | Parallel capability path; needs `register_tool()` so capability plugins can ship tools without core edits |
| **Channel adapters** | Also hardcoded in main.py (web, email, …); out of scope unless a generic DI/context is built anyway |
| **Ingestion `BUILT_IN_PLUGINS`** | Type-map pattern that capabilities lack; useful precedent for a `CAPABILITY_TYPES` / `ORCHESTRATOR_TYPES` map even without folder discovery |
| **Model routing** | Closed profile vocabulary — do not open via plugins |
| **docs/PLUGIN-GUIDE.md, ARCHITECTURE.md, README.md** | Updated 2026-10-17 for PluginHost + `config/<name>.yaml` registration |

---

## 5. Design constraints (from philosophy + user direction)

### 5.1 Locked

| Constraint | Meaning |
|---|---|
| Code-first / LLM-second | Soft path = how plugins are **found, configured, registered** — not how they decide or execute. Orchestrators keep owning the turn after activation. |
| Skill vs orchestrator roles | SkillPlugins stay LLM-invoked assistants; orchestrators stay phase machines the LLM only selects and helps fill in. |
| Extract `main.py` wiring | Adding a SkillPlugin or OrchestratorPlugin must not require editing `main.py`. |
| Per-plugin config files | `config/<plugin_name>.yaml` (or `.json`). Plugin owns the read. Common return shape always has `is_enabled`. Extended keys stay private to the plugin. No new `AppConfig` field per plugin. |
| SKILL.md path unchanged | Docs under `skills/` stay as-is; not part of self-discovery for code plugins. |
| Relaunch model | New plugins and config edits activate on restart (already true for all config). |

### 5.2 Still open for design

1. **Include model:** central `plugins.include: [...]` list vs auto-scan of
   `src/plugins/**` / a user root. A one-line include was accepted as
   sufficient if auto-scan is optional.
2. **Context object:** one `PluginDeps` bag (stores, `llm_call`,
   `model_router`, …) vs a registry of factory callables with per-plugin
   kwargs.
3. **Migration of built-ins:** move web_search / calendar / road_trip /
   vacation / shopping onto the new loader in one step, or dual-path
   until stable.
4. **AgentTools:** leave `_TOOL_DEFS` as-is for now, or add
   `register_tool()` so skill-family tools can self-register later.
5. **Security root:** only in-install `config/` + known plugin packages,
   or allow external paths later.

### 5.3 Rejected / deferred (per philosophy)

- Declarative YAML-only orchestrators (phase machine as data) — wrong
  layer; orchestrator body stays Python.
- Self-discovery for SKILL.md as a model for code plugins — SKILL.md is
  deliberately tied to base code.
- Soft-coding activation keywords — already description-driven via the
  classifier; keep that.

---

## 6. Summary judgment

| Question | Answer |
|---|---|
| How much is hard-coded? | **Launch wiring (`main.py`) and config key sets (`config.py`)** are the hard parts to extract. **Activation, enable/disable, pipeline intercept, check-ins, SKILL.md** are already soft or intentionally fixed. |
| How much *can* soft-code? | High: registration loop + per-plugin `config/<name>.yaml` read by the plugin + optional central include line. Low: orchestrator phase machines, skill `execute` bodies. |
| Relaunch model? | Yes — matches existing config and SKILL.md. |
| Who leads at runtime? | Orchestrator: **plugin directs, LLM assists after recognition**. SkillPlugin: **LLM calls the skill** (tool). |

### Recommended design next steps (when ready)

1. **`PluginConfig` common contract** — `is_enabled: bool` + free-form
   `settings` (or typed object) loaded by the plugin from
   `config/<name>.yaml|.json`.
2. **Factory + registry loop** — `PluginDeps` (or equivalent) +
   `create(deps) -> plugin` so `main.py` iterates a known list / import
   map instead of hand-wiring each instance.
3. **Central include (optional but allowed)** — one list of plugin ids /
   module paths; re-launch picks up additions.
4. **Migrate built-ins** — vacation, shopping, road_trip, flight, then
   calendar/todo/email/web_search.
5. Leave AgentTools and SKILL.md alone until (1)–(4) are stable.
