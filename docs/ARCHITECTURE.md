# CoraCortex Architecture

This document describes the system architecture, data flow, and extension
points. For plugin development, see [PLUGIN-GUIDE.md](PLUGIN-GUIDE.md).

## System Overview

CoraCortex is a **local-first personal knowledge assistant**. It ingests
documents from multiple sources, answers questions through web chat with
citations, and maintains a sourced wiki of durable conclusions.

```
┌─────────────────────────────────────────────────────────────┐
│                     CoraCortex                              │
│                                                             │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  │
│  │ Document │  │  Skill   │  │ Channel  │  │  Task    │  │
│  │ Plugins  │  │ Plugins  │  │ Adapters │  │ Store    │  │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘  │
│       │              │              │              │         │
│  ┌────▼──────────────▼──────────────▼──────────────▼────┐  │
│  │                   AppRegistry                        │  │
│  └────┬──────────────┬──────────────┬──────────────┬────┘  │
│       │              │              │              │         │
│  ┌────▼─────┐  ┌─────▼────┐  ┌─────▼────┐  ┌─────▼────┐  │
│  │ Ingestion│  │   RAG    │  │   LLM    │  │  Wiki    │  │
│  │ Pipeline │  │  Search  │  │  Router  │  │  Store   │  │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘  │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │              ConversationService                     │  │
│  │  (channels → classify → evidence → synthesize → respond) │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

## Core Data Flow

### 0. Workspace routing

The Gradio interface has three primary workspace types:

| Workspace | Conversation ID | Routing |
|-----------|-----------------|---------|
| Cora | `gradio-cora` | RAG, wiki, web, utilities, and capability plugins |
| Calendar | `gradio-calendar` | Direct calendar/todo operations |
| Expert | `gradio-expert:<orchestrator_name>` | The explicitly selected orchestrator owns the turn |

Each workspace has an independent conversation record and history. Normal Cora
chat does not activate registered orchestrators implicitly. The Experts tab
enumerates enabled `OrchestratorRegistry` entries and routes the selected Expert
before the normal `ActionClassifier`. Switching away or switching Experts does
not merge histories or workflow state.

### 1. Ingestion (offline, background)

```
DocumentPlugin.discover_documents()
    → GenericDocumentProcessor.load_document()
        → ConversionMultiplexer.convert()  (HTML→MD, PDF→MD, etc.)
        → Chunker.chunk()
        → ChromaDB (vector embeddings)
        → SQLite (metadata)
```

### 2. Chat (real-time, user-initiated)

```
User message → ChannelAdapter
    → ConversationService
        → ActionClassifier (fast model: question/action/both?)
        → Context providers (skill.get_context())
        → RAG search (ChromaDB + wiki)
        → Web search (optional)
        → ResponseGenerator
            → If skills relevant: plugin-first execution
              → Tier 1 (todo): classifier extracts params → skill.execute(**params)
              → Tier 2 (calendar): skill.execute_from_query(query) → skill extracts params
              → Results merged into evidence → generate() with evidence context
            → If pure question: generate() with evidence context
        → Citation verification
    → Response to user
```

### 3. Wiki Synthesis (on-demand or automatic)

```
ResponseGenerator.propose_wiki_write()
    → Strip "Sources:" footer from answer
    → LLM generates structured proposal with sources
    → Strip code fences, extract JSON fallback
    → Normalize source IDs (strip brackets)
    → Validate source IDs exist in evidence
    → Validate confidence score
    → WikiStore.write_page() (explicit persistence)
```

### 4. Store Change Tracking (auto-refresh)

```
Skill/Cron/Orchestrator → store.create() → _bump() → version++
                                                          ↓
gr.Timer(every=5) → checks store.version → if changed → refresh Dataframe
```

Stores inherit `ChangeTracked` mixin — thread-safe version counter bumped on
every write. Gradio polls every 5 seconds; no callback wiring needed.

### 5. Calendar & Todo Sync (local ↔ Google/Microsoft)

Every `TodoItem` / `CalendarEvent` carries a **`scope`** that decides where
it may go — the *creator* (human, plugin, or LLM) does not:

| `scope` | Meaning | Syncs | Who sees it |
|---------|---------|-------|-------------|
| `user` (default) | belongs to the person's calendar / task lists | yes — pushed to a provider | Gradio, web API, providers |
| `system` | the app's own trigger, prompt, or internal step | **never** leaves SQLite | local views until it fires |

```
creator (Gradio / web API / skill / LLM)
    → store.create(scope=…, target_list=…)
         ├─ scope=user    → list_pending_push() → PushRouter  → provider
         └─ scope=system  → SystemEventRunner (due = unfired & started)
                              → action JSON → skill/log → mark_fired → hidden
```

**Push router** — `src/scheduler/push_router.py`, every
`background_sync.push_interval_minutes` (first cycle runs at startup):

- **Todos route by list name across providers.** Providers are searched in a
  stable order, the **first** list whose name matches (case-insensitive)
  wins, and if no provider has that list it is **created on the first
  provider**. No `target_list` → the first provider's configured default.
  A row a provider already owns (`external_source`) is routed back to
  **that** provider only — never duplicated onto another.
- **Calendar events**: unowned ones go to the first calendar provider (one
  configured calendar per provider); owned ones go back to their own
  provider. Every provider still gets an empty push each cycle so its
  deletion tombstones flush.
- **Deletion**: `store.delete()` records a tombstone; the owning provider
  removes its copy on the next cycle (404/410 = already gone, anything
  else keeps the tombstone for retry).
- **Selection** is `list_pending_push()` — `scope='user'` **and** either
  not owned yet (a create) or owned but **dirty** (`updated_at` newer than
  `last_pushed_at`, i.e. a local edit that still has to be PATCHed
  upstream). System rows are structurally excluded; a successful write
  calls `mark_pushed()` so clean rows go quiet again.
- **Pulls never clobber an unpushed edit**: an incoming remote copy skips
  any row that is still dirty (`is_dirty()`), and rows written *from* the
  provider are marked clean so they are not echoed straight back.

**System events** — `src/scheduler/system_events.py`, every
`background_sync.system_event_tick_seconds`:

- **Due = `scope='system'` + unfired + started** → missed events fire after
  downtime (the startup tick *is* the catch-up run).
- **One-shot**: `mark_fired()` sets `fired_at` and the row disappears from
  range/search queries.
- Actions are JSON on the row: `{"kind":"skill","skill":…,"params":…}`
  (resolved via `AppRegistry.get_skill`) or `{"kind":"log"}`. A failure
  leaves the event unfired for the next retry; the runner backs off while
  `ResourceLock` reports the user is chatting.

Provider **pull** cadence is separate (`google_workspace.*` /
`microsoft_graph.*` `sync_interval_minutes`) and those scheduled jobs call
`pull()` only — the router owns push, so two providers never race to adopt
the same row. The Gradio **Source** column shows `system` / `internal` /
provider id for every row.

## Plugin Types

CoraCortex has four plugin families, serving different roles (see
[PLUGIN-GUIDE.md](PLUGIN-GUIDE.md) for how to add one):

| Plugin Type | Base Class | Purpose | Registry |
|-------------|-----------|---------|----------|
| **Document Plugin** | `DocumentPlugin` | Ingest sources → RAG corpus | `PluginRegistry` |
| **Skill Plugin** | `SkillPlugin` | LLM-callable actions & context | `SkillRegistry` via **PluginHost** |
| **Orchestrator Plugin** | `OrchestratorPlugin` | Multi-phase workflows (plugin directs; LLM assists) | `OrchestratorRegistry` via **PluginHost** |
| **SKILL.md docs** | *(Markdown)* | Progressive-disclosure instructions | `SkillLibrary.discover` |

Capability and orchestrator plugins are registered at launch by
`src/plugins/host.py` + `src/plugins/builtins.py` (per-plugin
`config/<name>.yaml`, with legacy multi-plugin files as fallback). Adding
a built-in factory does not require editing `main.py`.

Stores (`TodoStore`, `CalendarStore`) inherit `ChangeTracked` for automatic
change detection — the Gradio UI polls `store.version` and refreshes when
it increments.

### Document Plugins

Source connectors that discover and load documents for RAG ingestion.

```
DocumentPlugin (ABC)
├── OneNotePlugin    — OneNote markdown exports
├── EmailPlugin      — .eml files from email cache
├── MusicPlugin      — Audio files (MP3/FLAC/AAC/Ogg)
└── PhotoAlbumPlugin — Image files (EXIF + optional LLM description)
```

**Key methods:**
- `discover_documents()` → generator of `Path` objects
- `load_document(file_path)` → `PluginDocument` (standardized content + metadata)
- Carries a `PluginToolPolicy` for LLM tool/capability control

### Skill Plugins

Action-oriented extensions that the LLM can invoke during response synthesis.

```
SkillPlugin (ABC)
├── CalendarOpsSkill  — Calendar CRUD + context provider
├── TodoOpsSkill      — Todo CRUD + context provider
├── EmailOpsSkill     — Email read/send/delete/move
├── WebSearchSkill    — DuckDuckGo/Google/Bing search
└── LightSkill        — Smart home control (example)
```

**Key methods:**
- `get_tool_schema()` → `SkillSchema` (OpenAI function-calling format)
- `execute(**kwargs)` → `dict` (JSON-serializable result)
- `get_context(query)` → `list[Evidence] | None` (optional, for context providers)
- `get_capabilities()` → `SkillCapability` (optional, for action classification)

## LLM Call Hierarchy

The LLM is accessed through a layered call stack. Each layer adds
functionality:

```
ChatAgent.run()                    ← Raw OpenAI API wrapper
  ↑ used by
RoutedModel.generate()             ← Resource lock + provider routing
RoutedModel.generate_with_tools()  ← Tool-aware generation
  ↑ used by
llm_call()                         ← Model resolution + capability checks + tool filtering
                                      (plugin policy rides on the request itself)
```

### Resource Lock

A `ResourceLock` serialises access to the LLM. When a user sends a
message, `claim_user_priority()` is called and background tasks (ingestion,
image description) pause. After an idle timeout (default 120s), background
tasks resume.

**All LLM calls should go through `RoutedModel`** to automatically acquire
the lock. Direct `ChatAgent` usage bypasses the lock (the photo plugin is
the only current exception, and it manages the lock manually).

### Tool Permission Pipeline

A 6-level cascading filter controls which tools reach the LLM:

```
Level 1: Plugin code requests tools  →  ["read_file", "write_file"]
Level 2: Plugin tools.disallowed     →  removes "write_file"
Level 3: Plugin tools.enabled        →  master kill switch (false = no tools)
Level 4: Model YAML tools.disallowed →  removes more tools
Level 5: Model YAML tools.enabled    →  model kill switch
Level 6: Model capabilities.tools    →  runtime capability check
```

**For plugin developers:** Build the request with `tool_policy.to_permission_request()` and pass it to `llm_call()` — the policy's fields travel on the request, so that is where Levels 2-3 are enforced. There is no separate plugin entry point. See `docs/PLUGIN-GUIDE.md`.

## Model Routing

The system routes queries to different LLM models based on the task:

| Route | Purpose | Typical Model |
|-------|---------|---------------|
| `analysis` | Intent classification, fast queries | mistral |
| `synthesis` | Response generation with evidence | neural-chat |
| `vision` | Image description | llava, qwen-vl |
| `speech` | Audio processing | — |
| `video` | Video processing | — |

Model capabilities (vision, tools, audio, TTS) are resolved at startup
via the Ollama `/api/show` endpoint and intersected with YAML overrides
using a **disabled-wins** rule.

## Data Contracts

All subsystems communicate through stable data contracts defined in
`src/core/contracts.py`:

- `DocumentMeta` / `DocumentChunk` — ingestion output
- `Evidence` — search results fed to the LLM
- `ToolCall` / `ToolResult` — LLM tool-calling
- `SkillSchema` / `SkillCapability` — skill metadata
- `ChatMessage` — conversation history
- `WikiFact` — sourced wiki conclusions
- `TodoItem` / `CalendarEvent` — user data models (`scope`, `target_list`,
  `action`, `fired_at` see [Calendar & Todo Sync](#5-calendar--todo-sync-local--googlemicrosoft))

## Key Modules

| Module | Purpose |
|--------|---------|
| `src/core/contracts.py` | Stable data contracts for all subsystems |
| `src/core/registry.py` | Unified AppRegistry for handlers, skills, channels |
| `src/plugins/base.py` | `DocumentPlugin` ABC + `PluginDocument` |
| `src/plugins/registry.py` | `PluginRegistry` — document plugin discovery |
| `src/plugins/tool_policy.py` | `PluginToolPolicy` — per-plugin tool/capability control |
| `src/plugins/skills/base.py` | `SkillPlugin` ABC |
| `src/plugins/skills/registry.py` | `SkillRegistry` — skill discovery + handler wrapping |
| `src/llm/llm_call.py` | `llm_call()` — the single LLM entry point (model resolution, capability checks, tool filtering) |
| `src/llm/agent_tools.py` | 16 built-in agent tools with OpenAI schemas |
| `src/llm/model_router.py` | `ModelRouter` + `RoutedModel` — model selection + resource lock |
| `src/llm/capability_resolver.py` | Model capability resolution (vision, tools, audio) |
| `src/llm/resource_lock.py` | `ResourceLock` — LLM/OCR/TTS serialisation |
| `src/llm/modality.py` | `LLMPermissionRequest`, `ModelCapabilities`, `ExecutionPlan` |
| `src/query/action_classifier.py` | Two-phase intent classification |
| `src/response/generator.py` | Response synthesis with citations + tool-aware generation |
| `src/stores/calendar_store.py` | SQLite persistence for calendar events |
| `src/stores/todo_store.py` | SQLite persistence for to-do items |
| `src/clock.py` | Centralised clock (real / offset / frozen) for test reproducibility |
| `src/config.py` | `AppConfig` + all configuration dataclasses |
| `src/scheduler/push_router.py` | Routes local todos/events to providers (by task-list name) |
| `src/scheduler/system_events.py` | Runs `scope='system'` calendar events (one-shot + downtime catch-up) |
| `src/google/tasks_sync.py` / `src/microsoft/tasks_sync.py` | Provider pull/push for tasks (+ name→ID task-list resolution) |
| `src/google/calendar_sync.py` / `src/microsoft/calendar_sync.py` | Provider pull/push for calendar events (+ name→ID calendar resolution) |
