# CoraCortex Public MVP Roadmap

This is a living implementation plan. Update the status checkboxes and the
current position whenever the architecture or implementation changes.

## Current Position

**Status:** Phase 12 complete — plugin tool policy, agent tool registry, clock abstraction, Phase 10 release prep, Google Workspace integration, Microsoft Graph API integration.

**Completed path:**

`ingestion -> RAG evidence -> wiki separation -> cited synthesis -> durable web chat -> scheduled rescans`

`fast analysis plan -> evidence retrieval -> stronger synthesis`

`operational hardening: logging, health, auth, rate limits, retries, locking, retention`

`architecture contracts: stable data shapes, unified registry, channel adapter base`

`file-type handlers: generic HTML→MD converter, OneNote delegation, web search skill wired`

`config consolidation: runtime location, plugin/adapter configuration, binary file handling`

`email: IMAPClient IDLE + smtplib, EmailAdapter channel, EmailPlugin ingestion, MIME parsing`

`email dual-instance: DualEmailConfig, assistant_name trigger, EmailOperations (move/copy/delete/search), config consolidation`

`email integration: email_metadata.py, chunk_email_thread, EmailOpsSkill (LLM tool), 364 tests`

`provider config: LLMProviderConfig, dynamic provider registry, app.yaml providers section, 390 tests`

`music plugin: MusicPlugin, audio_tags.py (MP3/FLAC/AAC/Ogg), path metadata, mismatch detection, 456 tests`

`wiki auto-promote: WikiAutoPromoteConfig, confidence gating, page-type/tag filters, 408 tests`

`resource lock: ResourceLock (LLM/OCR/TTS serialisation), user-chat priority, idle timeout`

`photo plugin: PhotoAlbumPlugin, EXIF, path metadata, context.md, LLM descriptions, 508 tests`

`skill plugin architecture: SkillPlugin ABC, SkillRegistry, ActionClassifier, tool-aware synthesis`

`calendar & todo: CalendarOpsSkill, TodoOpsSkill, SQLite stores, context providers, 660 tests`

`plugin tool policy: PluginToolPolicy, cascading 6-level tool filter, ingestion_plugins.json tool/model_requirements`

`agent tools: 16 tools (read/write/list/exec/RAG/delete/copy/system/clipboard/screenshot/OCR)`

`clock abstraction: src.clock — frozen/offset/real time for test reproducibility`

`phase 10 prep: version banner, clean config, pyproject.toml, SECURITY.md, sample corpus, architecture docs, plugin guide`

`google workspace: OAuth2, Gmail adapter/ingestion, Calendar sync, Tasks sync, Drive ingestion, format converters`

`microsoft graph: MSAL OAuth2, Outlook Mail adapter/ingestion, Outlook Calendar sync, To-Do sync, OneDrive ingestion`

**Next phases:** Public release hardening and additional provider integrations.
The shared workflow engine now provides persistent lifecycle and step
tracking for both registered orchestrators.

**MVP target:** A local-first personal assistant that can ingest OneNote and
local files, answer through web chat with citations, maintain sourced wiki
conclusions, run scheduled rescans, manage calendar events and to-do items,
and invoke action skills from natural language — all from a clean public checkout.

**Architecture diagrams:**

- [Two-stage LLM flow](../notes/diagram-llm-two-stage.md)
- [RAG and wiki relationship](../notes/diagram-rag-wiki.md)
- [Mode-aware model selection](../notes/diagram-mode-routing.md)
- [System architecture](../notes/diagram-system-architecture.md)

## Completed Work

### Phase 6: Operational Hardening

The objective was to make the current implementation reliable and safe to run outside the development test harness.

- [x] Add structured application logging and redact credentials/provider data.
- [x] Add health/status reporting for SQLite, Chroma, task scheduler, and LLM provider configuration.
- [x] Add graceful shutdown for the HTTP server, scheduler, conversation store, and document store.
- [x] Add authorization for the web endpoint before exposing it beyond localhost.
- [x] Add request size limits, rate limits, and consistent JSON error responses.
- [x] Add task locking, duplicate-run protection, timezone configuration, and failure reporting.
- [x] Add provider timeouts, retries, and a deterministic fake provider for tests.
- [x] Add configurable data retention for conversations and operational logs.

**Exit criteria met:** The application can start, report dependency health, process one web request safely, shut down without leaked resources, and recover from a provider or scheduled-task failure without corrupting stored state.

### Phase 1: Ingestion Foundation

- [x] Add deterministic, structure-aware chunking that preserves Markdown tables.
- [x] Repair the legacy ingestion pipeline so it compiles.
- [x] Add SQLite connection cleanup and duplicate-document protection.
- [x] Wire the Chroma collection into the application document processor.
- [x] Make the plugin-aware processor the canonical ingestion path.
- [x] Add repeatable ingestion tests for new, changed, unchanged, and deleted files.
- [x] Repair same-hash documents whose vector chunks are missing after a partial ingestion failure.

### Phase 2: Retrieval and Evidence

- [x] Return stable source, document, chunk, and evidence identifiers from RAG search.
- [x] Apply scalar metadata filters to vector retrieval.
- [x] Expose wiki and RAG results as separate evidence branches.
- [x] Add tests for filtered retrieval and evidence separation.

### Phase 3: LLM and Wiki Synthesis

- [x] Add citation-aware response synthesis.
- [x] Require exact evidence markers in synthesis prompts.
- [x] Add validated, source-backed wiki proposals.
- [x] Require explicit persistence for wiki proposals.
- [x] Validate wiki source IDs and confidence values.
- [x] Add tests for citations, valid proposals, persistence, and invented-source rejection.

### Phase 4: Conversation and Web Chat

- [x] Add durable personal profiles, conversations, and ordered messages.
- [x] Add idempotent web message handling using external message IDs.
- [x] Thread bounded conversation history into response synthesis.
- [x] Add a dependency-free HTTP web chat endpoint.
- [x] Add `GET /health` and `POST /chat`.
- [x] Add HTTP integration tests.

### Phase 5: Tasks and Scheduling

- [x] Repair task and scheduler package imports.
- [x] Declare APScheduler and PyYAML dependencies.
- [x] Test task execution logging.
- [x] Test cron add, update, remove, disabled, and invalid-schedule behavior.
- [x] Fix duplicate pending APScheduler jobs during pre-start updates.
- [x] Wire assistant rescan tasks to the task store.
- [x] Add explicit scheduler start, sync, and shutdown lifecycle methods.
- [x] Allow document ingestion from Gradio worker threads and cover it with a regression test.

## Active Phase

### Phase 9: Email and Other Communication Channels

**Objective:** Add email as both a communication adapter (for interactive chat) and a datasource (for ingestion), while maintaining the established channel adapter pattern.

**Email Communication Adapter:**
- [x] Move config from /src/config to a runtime location.
- [x] Config seems haphazard and may need consolidation or restructuring.
- [x] Config should have conversion multiplexing and allow for configuration of ALL plugins and adapters. 
- [x] Plan and implement binary file data handling in the conversion multiplexer (PDF, JPG EXIF, MP3 tags → Markdown via file path/bytes/stream input).
- [x] Add email as a communication adapter after the web path is stable. IMAPClient + smtplib
- [x] Map email threads and configured sender identity to the personal conversation.
- [x] Handle reply quoting, message IDs, deduplication, retries, and loop prevention.
- [ ] Add Slack, Discord, SMS, or other adapters only after shared channel tests pass.

**Email Datasource Ingestion:**
- [x] Add IMAPClient for email datasource ingestion (deferred from Phase 8).
- [x] Design email-specific content converter (email → Markdown) with headers, body, attachments.
- [x] Implement email metadata extraction (sender, recipients, date, subject, thread ID).
- [x] Add email-specific chunking strategy for threaded conversations.
- [x] Integrate email ingestion with conversion multiplexer and generic processor.
- [x] Add email-specific tests for ingestion, conversion, and metadata extraction.
* [x] External provider sync Google Workspace. 
  * Download OAuth2 client secrets from Google Cloud Console → save as config/google_credentials.json
  * Set google_workspace.enabled: true in app.yaml and configure which services to enable
* [ ] External provider sync Todoist.
* [x] External provider sync MS Graph API.
  * Uses MSAL (Microsoft Authentication Library) for OAuth2 — works with personal Microsoft accounts
  * Register app at https://entra.microsoft.com → App registrations → "Personal Microsoft accounts only"
  * Set microsoft_graph.enabled: true and microsoft_graph.client_id in app.yaml
  * Services: Outlook Mail (channel + ingestion), Outlook Calendar (bidirectional sync), Microsoft To-Do (bidirectional sync), OneDrive (ingestion)
  * OneDrive off by default (local sync covers Windows; cross-platform API available for Mac/Linux)
* [ ] Workflow engine for multi-step planning (vacation planner, medication reminders).

**Shared Infrastructure:**
- [x] Create email utility module for common IMAP/SMTP operations.
- [x] Add email configuration schema to app.yaml.
- [x] Implement email connection pooling and error handling.
- [x] Add email-specific health checks and monitoring.
- [x] Automatic wiki promotion.
- [x] Image description and tagging on ingestion. Photo album imports should tag, other images should be tagged as appropriate or on request.

**Dual-Instance Architecture:**
- [x] Add `DualEmailConfig` dataclass with ingest + optional chat accounts.
- [x] Config consolidation: `email.account`, `email.ingest`, `email.chat` in app.yaml.
- [x] `assistant_name` configurable subject trigger for single-account mode.
- [x] Two `EmailIdleService` instances in dual-account mode.
- [x] Two `EmailAdapter` instances routed through `ConversationService`.
- [x] Backward-compatible: legacy `plugins.email:` flat format still works.
- [x] `EmailOperations` class for plugin email manipulation (move, copy, delete, search, folders).
- [x] `IMAPClientManager` extended with `move_message`, `copy_message`, `delete_message`, `get_folders`, `select_folder`.
- [x] README updated with dual-instance architecture, config format, and module table.
- [x] Expose email operations through the LLM tool/skill system.

**Exit criteria:** 
1. A conversation can move between web and email without duplicating the assistant, RAG, wiki, or task logic.
2. Email datasources can be ingested through the same pipeline as OneNote and local files.
3. Email communication maintains proper threading, deduplication, and loop prevention.

## Remaining Roadmap

### Shared Workflow Engine

- [x] Add persistent workflow lifecycle and step records.
- [x] Add pause, resume, completion, cancellation, and failure transitions.
- [x] Add tracked SkillPlugin dispatch.
- [x] Migrate the Shopping Coordinator to the shared engine.
- [x] Migrate the Vacation Planner to the shared engine.
- [ ] Add workflow-level retries and rollback policies.
- [ ] Expose workflow progress and resumable operations through the web API.

### Future Integrations

- **Todoist provider sync:** Add Todoist as an external task and calendar-related
  provider after the shared provider-sync contracts are stable.
- **MailCraft by UCS Labs:** Create a CoraCortex plugin using MailCraft's CLI
  and MCP support for email, calendar, and todo integration.

### Phase 7: Architecture Contract Cleanup

- [x] Define interaction mode, input modality, processing tier, model route, and execution plan contracts with separate analysis and synthesis routes.
- [x] Consolidate the remaining duplicate ingestion/orchestration paths.
- [x] Define stable contracts for documents, chunks, evidence, conversations, messages, tools, wiki facts, and task results.
- [x] Keep source connectors, document handlers, skills, and communication channels as distinct plugin roles.
- [x] Route all channels through one central conversation service.
- [x] Update `notes/design doc.md` with the central chat model and separate datasource/chat email roles.

**Exit criteria:** A new source, skill, or channel can be added without copying
retrieval, LLM, conversation, or wiki logic.

### Phase 8: Additional Sources and Skills

**File-type handler pattern:** Every ingestible format gets a *content
converter* (format → Markdown) and optionally a *metadata extractor*
(format-specific library → structured dict).  The generic processor calls
these uniformly; the OneNote plugin is a special case whose converter
internally delegates HTML chunks to the generic HTML converter.

- [x] Add locale-aware web search as the first external skill.
- [x] Build a generic HTML→Markdown converter that preserves headings, tables, bold, italic, and links.
- [x] Register the HTML converter as a file-type handler and wire it into the ingestion pipeline.
- [x] Refactor OneNote's `html_cleaner.py` to delegate HTML chunks to the generic converter.
- [x] Wire the web search skill into the orchestrator tool-calling path.
- [x] Build a centralized conversion multiplexer (`convert(input_type, output_type, data)`) with a registry of `(input_type, output_type, enabled)` handlers.
- [x] Widen the converter contract to accept file paths, bytes, and binary streams — not just decoded text — via `src/ingestion/binary_io.py`.
- [x] Add MP3 tag extraction → Markdown (`src/ingestion/mp3_to_md.py`, adapted from personal_notes/mp3_metadata.py).
- [x] Add JPG EXIF extraction → Markdown (`src/ingestion/exif_to_md.py`, adapted from personal_notes/jpg_metadata.py).
- [x] Route PDF extraction through the conversion multiplexer (`src/ingestion/pdf_to_md.py`), still basic PyPDF2 text only — OCR remains deferred.

**Exit criteria:** At least two source types (OneNote + standalone HTML files)
and one external skill (web search) work through the same evidence and
response contracts.

### Phase 10: Public Repository Release

- [x] Startup banner on launch, ASCII art.
- [x] Add version to startup banner
- [x] Refactor LLM provider configuration to centralize in app.yaml and ensure proper overriding of environment variables.
- [x] LLM providers should not be hard-coded. Provide base local Ollama, OpenAI, and Google configurations that can be overridden via app.yaml and environment variables. But users should be able to add new providers and configure as needed. Or remove existing ones. Example: OpenRouter, Xaiomi Mimo, etc.
- [x] Add clean setup instructions and supported Python versions.
- [x] Add example configuration with no personal paths or credentials.
- [x] Add dependency metadata and a documented test command.
- [x] Add synthetic/sample corpus for ingestion and retrieval demonstrations.
- [x] Add architecture documentation and a plugin development guide.
- [x] Add a threat model covering local data, credentials, web access, and side-effecting skills.
- [ ] Run a fresh-environment smoke test from a clean checkout.

### Phase 11: Skill Plugin Architecture & Calendar/Todo System

**Objective:** Enable action-oriented skill plugins with LLM tool-calling, and
build calendar and todo management as the first full-featured skill plugins.

**Phase A — Foundation:**
- [x] `SkillPlugin` ABC with `get_tool_schema()`, `execute()`, `get_context()`, `get_capabilities()`.
- [x] `SkillRegistry` — skill discovery, schema collection, capability queries, handler wrapping.
- [x] `SkillSchema` and `SkillCapability` contracts (OpenAI function-calling format).
- [x] `TodoItem` and `CalendarEvent` data models with priority, status, tags, external sync fields.
- [x] `TodoStore` — SQLite CRUD with filtering, search, priority sorting, overdue detection.
- [x] `CalendarStore` — SQLite CRUD with date-range queries, today/week helpers, search.
- [x] Database schema: `todos` and `calendar_events` tables with indexes.

**Phase B — Pipeline Integration:**
- [x] `ActionClassifier` — two-phase intent classification (question/action/both) using the analysis model route.
- [x] `ActionPlan` and `IntentType` contracts for classification results.
- [x] `RoutedModel.generate_with_tools()` — tool-aware generation delegating to `ChatAgent.run()`.
- [x] `ResponseGenerator.generate_with_tools()` — synthesis with evidence + skill schemas + tool-calling.
- [x] `AppRegistry.skill_registry` — structured registry alongside legacy skills dict.
- [x] Pipeline rewired: `ActionClassifier` → context providers → RAG/web → tool-aware or standard synthesis.

**Phase C — Skills:**
- [x] `CalendarOpsSkill` — list/search/create/update/delete events, context provider (7-day lookahead).
- [x] `TodoOpsSkill` — list/search/create/update/delete/complete todos, context provider (7-day lookahead).
- [x] Both skills wired into `main.py` with `TodoStore` and `CalendarStore` instances.

**Phase D — Interface:**
- [x] REST API: `GET/POST /api/todos`, `GET/POST /api/calendar`, `GET /api/dashboard`, `PUT/DELETE` by ID.
- [x] Web SPA: dark-themed tri-fold UI (Today / Calendar / Tasks) with add/complete/delete actions.
- [x] Extended `create_web_server()` with `todo_store`, `calendar_store`, `web_root` parameters.

**Exit criteria:**
1. "I have a haircut tomorrow at 2pm" → calendar event created via LLM tool call.
2. "What do I have tomorrow?" → calendar events + open todos surfaced as evidence.
3. "I need to get a haircut soon" → todo created with appropriate priority/due date.
4. REST API serves todos and calendar data for the web UI.
5. All 660 tests pass, no regressions.

**Public MVP smoke test:**

1. Configure a clean local data directory.
2. Ingest sample OneNote or Markdown data.
3. Ask a question through web chat.
4. Verify the answer contains evidence citations.
5. Create a sourced wiki proposal and persist it explicitly.
6. Run a scheduled rescan task.
7. Simulate an LLM/provider failure and verify a controlled error.
8. Confirm no private paths, credentials, or generated databases are committed.

## Architectural Decisions

- The system is personal-first: one configured user/profile owns the wiki, RAG corpus, conversations, and channel mappings.
- RAG is evidence and discovery.
- The wiki stores sourced conclusions and durable extensions; it does not replace RAG.
- Wiki writes require validated source IDs, confidence, and explicit persistence.
- OneNote and local Markdown/HTML are the initial ingestion target.
- Web chat is the first communication adapter.
- Email chat is separate from email datasource ingestion, even if both use email infrastructure.
- Channels are transport adapters around one central conversation service.
- Scheduler startup is explicit rather than automatic during module import.
- **File-type handler pattern:** Every ingestible format gets a content converter (format → Markdown) and optionally a metadata extractor (format-specific library → structured dict).  The generic processor dispatches to these by extension.  OneNote is a special case: its converter reads `.md` and delegates embedded HTML chunks to the generic HTML converter.
- **Email as dual-purpose:** Email infrastructure serves both communication (chat) and datasource (ingestion) roles, but they are separate adapters with distinct responsibilities.
- **Email threading:** Email conversations are mapped to CoraCortex conversations using Message-ID and In-Reply-To headers, with deduplication to prevent processing the same email multiple times.
- **Wiki auto-promotion:** High-confidence conclusions can be automatically promoted to the wiki via `WikiAutoPromoteConfig` (confidence threshold, page-type filter, tag filter).  The legacy `auto_wiki_write` flag is preserved for backward compatibility — when set, it promotes unconditionally without confidence gating.
- **Music plugin — path-first metadata:** The `MusicPlugin` extracts directory hierarchy (genre/artist/album) as first-class metadata alongside embedded tags.  When the folder structure contradicts the tags (e.g. an Ozzy Osbourne cover inside a "Bee Gees" folder), the Markdown output flags the mismatch so the LLM can reason about provenance correctly.  The plugin uses a generator for memory efficiency with 1000+ file collections.
- **LLM Resource Lock:** A generic `ResourceLock` serialises access to scarce single-instance resources (LLM, OCR, TTS).  When a user message arrives, `claim_user_priority()` is called and background tasks pause.  After a configurable idle timeout (default 120s), background ingestion resumes.  The lock wraps `RoutedModel.generate()` so every LLM call is automatically protected.  The same pattern can protect OCR engines, TTS, or speech recognition without LLM involvement.
- **Skill plugin architecture:** Skills implement `SkillPlugin` ABC with `get_tool_schema()` (OpenAI function format), `execute()`, optional `get_context()` (read-only evidence), and `get_capabilities()`.  The `SkillRegistry` manages discovery, schema collection, and handler wrapping with exception safety.  The `ActionClassifier` uses a lightweight LLM call to classify intent (question/action/both) and identify relevant skills before full synthesis.  Tool-aware synthesis passes skill schemas to the LLM via `RoutedModel.generate_with_tools()`, which delegates to the existing multi-iteration tool loop in `ChatAgent.run()`.
- **Context providers:** Skills that implement `get_context(query)` supply read-only evidence for question-answering.  The `ActionClassifier` identifies which context providers are relevant, and their evidence is fed into the same pipeline as RAG results.  Evidence IDs use stable, human-readable formats (e.g. `cal:2026-09-12:team_standup`) so the LLM can cite them.
- **Calendar/Todo as skills:** `CalendarOpsSkill` and `TodoOpsSkill` are both action skills (CRUD) and context providers (upcoming events/todos as evidence).  The internal SQLite store is the source of truth; external provider sync (Google, Todoist) is a future adapter pattern.
- **Two-phase action routing:** The `ActionClassifier` classifies intent with the fast analysis model, then only relevant skill schemas are passed to the synthesis model.  This avoids sending all tool schemas for simple questions while maintaining flexibility for complex multi-skill queries.

## Key Implementation Areas

- [x] `src/core/contracts.py`: stable data contracts for all subsystems.
- [x] `src/core/registry.py`: unified AppRegistry for handlers, skills, and channels.
- [x] `src/channels/base.py`: ChannelAdapter ABC for all transport adapters.
- [x] `src/ingestion/generic_processor.py`: single canonical ingestion path (removed duplicates).
- [x] `notes/design doc.md`: updated with contracts, registry, and current directory structure.
- [x] `src/ingestion/html_to_md.py`: generic HTML→Markdown converter (headings, tables, bold, italic, links, images, lists).
- [x] `src/ingestion/generic_processor.py`: registered `.html`/`.htm` file-type handling.
- [x] `src/plugins/onenote/html_cleaner.py`: refactored to delegate HTML chunks to generic converter.
- [x] `src/channels/email.py`: email communication adapter using IMAPClient + smtplib.
- [x] `src/ingestion/email_to_md.py`: email content converter (headers, body, attachments → Markdown).
- [x] `src/ingestion/email_metadata.py`: email metadata extraction (sender, recipients, date, thread ID).
- [x] `src/plugins/skills/email_ops.py`: LLM tool/skill for email read/send/delete/move operations.
- [x] `src/plugins/email/`: email plugin for datasource ingestion and configuration.
- [x] `tests/test_email_adapter.py`: email communication adapter tests.
- [x] `tests/test_email_ingestion.py`: email datasource ingestion tests (38 tests).
- [x] `tests/test_email_conversion.py`: email content conversion tests.
- [x] `src/ingestion/conversion.py`: centralized conversion multiplexer with `ContentType` enum and `ConversionRegistry`.
- [x] `src/ingestion/binary_io.py`: shared file-path/bytes/stream normalization for binary converters.
- [x] `src/ingestion/pdf_to_md.py`, `exif_to_md.py`, `mp3_to_md.py`: binary-source converters registered as PDF/IMAGE/AUDIO → MARKDOWN.
- [x] `src/ingestion/audio_tags.py`: universal audio tag extractor (MP3, FLAC, AAC/M4A, Ogg, WMA) with path metadata and mismatch detection.
- [x] `src/plugins/music/plugin.py`: `MusicPlugin(DocumentPlugin)` — music folder tree ingestion for large collections.
- [x] `src/llm/resource_lock.py`: `ResourceLock` — generic serialisation for LLM, OCR, TTS with user-chat priority and idle timeout.
- [x] `src/ingestion/photo_metadata.py`: photo EXIF + path metadata + context files + LLM description → Markdown.
- [x] `src/plugins/photos/plugin.py`: `PhotoAlbumPlugin(DocumentPlugin)` — photo album ingestion with optional LLM image descriptions.
- [x] `tests/test_music_plugin.py`: 48 tests covering tag extraction, path metadata, mismatch detection, plugin discovery, and registry integration.
- [x] `tests/test_resource_lock.py`: 15 tests covering mutual exclusion, user priority, idle timeout, guard context manager, config parsing.
- [x] `tests/test_photo_plugin.py`: 37 tests covering EXIF extraction, path metadata, context files, companion descriptions, plugin discovery.
- [x] `README.md` and `CONTRIBUTING.md`: public architecture and extension documentation.
- [x] `src/plugins/skills/base.py`: `SkillPlugin` ABC — the interface for all action/context skills.
- [x] `src/plugins/skills/registry.py`: `SkillRegistry` — skill discovery, schema collection, handler wrapping.
- [x] `src/plugins/skills/calendar_ops.py`: `CalendarOpsSkill` — calendar CRUD + context provider.
- [x] `src/plugins/skills/todo_ops.py`: `TodoOpsSkill` — todo CRUD + context provider.
- [x] `src/query/action_classifier.py`: `ActionClassifier` — two-phase intent classification (question/action/both).
- [x] `src/stores/todo_store.py`: `TodoStore` — SQLite persistence for user-facing to-do items.
- [x] `src/stores/calendar_store.py`: `CalendarStore` — SQLite persistence for calendar events.
- [x] `src/core/contracts.py`: added `SkillSchema`, `SkillCapability`, `TodoItem`, `CalendarEvent`, `ActionPlan`, `IntentType`.
- [x] `src/llm/model_router.py`: `RoutedModel.generate_with_tools()` for tool-aware generation.
- [x] `src/response/generator.py`: `ResponseGenerator.generate_with_tools()` for synthesis with skill invocation.
- [x] `src/api/web.py`: REST API endpoints for todos, calendar, and dashboard.
- [x] `web/calendar-todo.html`: dark-themed tri-fold web SPA (Today / Calendar / Tasks).
- [x] `notes/skill-plugin-architecture.md`: architecture design document.
- [x] `notes/calendar-todo-system.md`: vision document for the workflow management layer.
- [x] `docs/ARCHITECTURE.md`: system architecture, data flow, extension points, LLM call hierarchy.
- [x] `docs/PLUGIN-GUIDE.md`: plugin development guide for DocumentPlugin and SkillPlugin types.
- [x] `SECURITY.md`: threat model covering local data, credentials, LLM providers, skills, web interface.

## Verification Record

- Run `pytest tests/ -v` for the current hermetic unit test result. The suite
  changes frequently; do not rely on a historical count in this roadmap.
- Focused coverage includes HTML→Markdown conversion, OneNote HTML cleanup, binary conversion, conversion registry dispatch, ingestion synchronization, RAG provenance, wiki/RAG separation, response citations, wiki proposal validation, conversation idempotency, HTTP chat, scheduler lifecycle, skill plugin contracts, action classification, calendar/todo CRUD, and REST API endpoints.
- **Phase 9 added:** Email communication adapter tests, email datasource ingestion tests, email content conversion tests, email metadata extraction tests, and email LLM tool/skill tests.
- **Phase 10 added:** LLM provider configuration tests (26), wiki auto-promotion tests (18), music plugin tests (48), resource lock tests (15), photo plugin tests (37).
- **Phase 11 added:** Skill architecture tests (30), action classifier + pipeline integration tests (19), calendar/todo skill tests (45), REST API endpoint tests (20), store CRUD tests (38).
- Every new phase must add focused tests before its checkbox is marked complete.
