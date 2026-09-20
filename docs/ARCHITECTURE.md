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

## Plugin Types

CoraCortex has two plugin families, serving different roles:

| Plugin Type | Base Class | Purpose | Registry |
|-------------|-----------|---------|----------|
| **Document Plugin** | `DocumentPlugin` | Ingest sources → RAG corpus | `PluginRegistry` |
| **Skill Plugin** | `SkillPlugin` | LLM-callable actions & context | `SkillRegistry` |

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
  ↑ used by
plugin_llm_call()                  ← Plugin tool policy applied first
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

**For plugin developers:** Always use `plugin_llm_call()` or build an
`LLMPermissionRequest` via `PluginToolPolicy.to_permission_request()`.
This ensures Levels 2-3 are applied automatically.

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
- `TodoItem` / `CalendarEvent` — user data models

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
| `src/llm/llm_call.py` | `llm_call()` + `plugin_llm_call()` — unified LLM entry points |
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
