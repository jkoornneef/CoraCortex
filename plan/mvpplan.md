# CoraCortex Public MVP Roadmap

This is a living implementation plan. Update the status checkboxes and the
current position whenever the architecture or implementation changes.

## Current Position

**Status:** Phase 9 complete — email communication adapter, datasource ingestion, IMAPClient IDLE, dual-instance architecture, email metadata extraction, thread-aware chunking, LLM email tool/skill.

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

**Next phase:** Public Repository Release (Phase 10).

**MVP target:** A local-first personal assistant that can ingest OneNote and
local files, answer through web chat with citations, maintain sourced wiki
conclusions, and run scheduled rescans from a clean public checkout.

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
- [ ] Add version to startup banner
- [x] Refactor LLM provider configuration to centralize in app.yaml and ensure proper overriding of environment variables.
- [x] LLM providers should not be hard-coded. Provide base local Ollama, OpenAI, and Google configurations that can be overridden via app.yaml and environment variables. But users should be able to add new providers and configure as needed. Or remove existing ones. Example: OpenRouter, Xaiomi Mimo, etc.
- [ ] Add clean setup instructions and supported Python versions.
- [ ] Add example configuration with no personal paths or credentials.
- [ ] Add dependency metadata and a documented test command.
- [ ] Add synthetic/sample corpus for ingestion and retrieval demonstrations.
- [ ] Add architecture documentation and a plugin development guide.
- [ ] Add a threat model covering local data, credentials, web access, and side-effecting skills.
- [ ] Run a fresh-environment smoke test from a clean checkout.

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

## Verification Record

- Current test suite: `508 passed` at photo plugin + resource lock milestone.
- Focused coverage includes HTML→Markdown conversion (headings, tables, lists, inline formatting), OneNote HTML cleanup, binary conversion (PDF/EXIF/MP3 via path/bytes/stream), conversion registry dispatch, ingestion synchronization, RAG provenance, wiki/RAG separation, response citations, wiki proposal validation, conversation idempotency, HTTP chat, and scheduler lifecycle.
- **Phase 9 added:** Email communication adapter tests, email datasource ingestion tests (38 new), email content conversion tests, email metadata extraction tests, and email LLM tool/skill tests.
- **Phase 10 added:** LLM provider configuration tests (26 new): provider parsing, dynamic registry, env var overrides, custom providers.
- **Phase 10 added:** Wiki auto-promotion tests (18 new): confidence gating, page-type filters, tag filters, env overrides, legacy compat.
- **Phase 10 added:** Music plugin tests (48 new): audio tag extraction (MP3/FLAC), path metadata, mismatch detection, plugin discovery, registry integration.
- **Phase 10 added:** Resource lock tests (15 new): mutual exclusion, user priority, idle timeout, guard context manager, config parsing.
- **Phase 10 added:** Photo plugin tests (37 new): EXIF extraction, path metadata, context files, companion descriptions, plugin discovery, registry integration.
- **Phase 10 added:** Resource lock tests (15 new): mutual exclusion, user priority, idle timeout, guard context manager, config parsing.
- **Phase 10 added:** Photo plugin tests (37 new): EXIF extraction, path metadata, context files, companion descriptions, plugin discovery, registry integration.
- Every new phase must add focused tests before its checkbox is marked complete.
