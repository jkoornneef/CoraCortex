# CoraCortex Public MVP Roadmap

This is a living implementation plan. Update the status checkboxes and the
current position whenever the architecture or implementation changes.

## Current Position

**Status:** Phase 6 (Operational Hardening) complete.  All 8 hardening items
implemented and tested.

**Completed path:**

`ingestion -> RAG evidence -> wiki separation -> cited synthesis -> durable web chat -> scheduled rescans`

`fast analysis plan -> evidence retrieval -> stronger synthesis`

`operational hardening: logging, health, auth, rate limits, retries, locking, retention`

**Next phase:** Architecture contract cleanup (Phase 7).

**MVP target:** A local-first personal assistant that can ingest OneNote and
local files, answer through web chat with citations, maintain sourced wiki
conclusions, and run scheduled rescans from a clean public checkout.

**Architecture diagrams:**

- [Two-stage LLM flow](../notes/diagram-llm-two-stage.md)
- [RAG and wiki relationship](../notes/diagram-rag-wiki.md)
- [Mode-aware model selection](../notes/diagram-mode-routing.md)
- [System architecture](../notes/diagram-system-architecture.md)

## Completed Work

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

### Phase 6: Operational Hardening

The objective is to make the current implementation reliable and safe to run
outside the development test harness.

- [x] Add structured application logging and redact credentials/provider data.
- [x] Add health/status reporting for SQLite, Chroma, task scheduler, and LLM provider configuration.
- [x] Add graceful shutdown for the HTTP server, scheduler, conversation store, and document store.
- [x] Add authorization for the web endpoint before exposing it beyond localhost.
- [x] Add request size limits, rate limits, and consistent JSON error responses.
- [x] Add task locking, duplicate-run protection, timezone configuration, and failure reporting.
- [x] Add provider timeouts, retries, and a deterministic fake provider for tests.
- [x] Add configurable data retention for conversations and operational logs.

**Exit criteria:** The application can start, report dependency health, process
one web request safely, shut down without leaked resources, and recover from a
provider or scheduled-task failure without corrupting stored state.

## Remaining Roadmap

### Phase 7: Architecture Contract Cleanup

- [x] Define interaction mode, input modality, processing tier, model route, and execution plan contracts with separate analysis and synthesis routes.
- [ ] Consolidate the remaining duplicate ingestion/orchestration paths.
- [ ] Define stable contracts for documents, chunks, evidence, conversations, messages, tools, wiki facts, and task results.
- [ ] Keep source connectors, document handlers, skills, and communication channels as distinct plugin roles.
- [ ] Route all channels through one central conversation service.
- [ ] Update `notes/design doc.md` with the central chat model and separate datasource/chat email roles.

**Exit criteria:** A new source, skill, or channel can be added without copying
retrieval, LLM, conversation, or wiki logic.

### Phase 8: Additional Sources and Skills

- [ ] Add generic local HTML processing while preserving tables and headings.
- [ ] Improve OneNote hierarchy and resource provenance.
- [x] Add locale-aware web search as the first external skill.
- [ ] Add structured metadata queries for dates, locations, costs, and entities.
- [ ] Add PDF/OCR and photo metadata only after the text ingestion path is stable.
- [ ] Keep email datasource ingestion separate from email chat credentials and state.

**Exit criteria:** At least two source types and one external skill work through
the same evidence and response contracts.

### Phase 9: Email and Other Communication Channels

- [ ] Add email as a communication adapter after the web path is stable.
- [ ] Map email threads and configured sender identity to the personal conversation.
- [ ] Handle reply quoting, message IDs, deduplication, retries, and loop prevention.
- [ ] Add Slack, Discord, SMS, or other adapters only after shared channel tests pass.

**Exit criteria:** A conversation can move between web and email without
duplicating the assistant, RAG, wiki, or task logic.

### Phase 10: Public Repository Release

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
- Slack, Discord, SMS, PDF/OCR, photo understanding, IMAP ingestion, and home automation are later extensions.

## Key Implementation Areas

- [ ] `src/core/manager.py`: consolidate duplicate rescan implementations.
- [ ] `src/core/orchestrator.py`: replace the stale tool-calling stub with the active orchestration path.
- [ ] `src/plugins/base.py` and `src/plugins/registry.py`: formalize plugin contracts and registration.
- [x] `src/ingestion/`, `src/database/`, and `src/rag/`: ingestion, tracking, and evidence foundations.
- [x] `src/response/generator.py` and `src/wiki/store.py`: cited synthesis and controlled wiki persistence.
- [x] `src/conversation/`, `src/channels/`, and `src/api/`: durable conversation and web transport foundations.
- [x] `src/tasks/` and `src/scheduler/`: task execution and cron synchronization foundations.
- [ ] `README.md`, `CONTRIBUTING.md`, and `notes/design doc.md`: public architecture and extension documentation.

## Verification Record

- Current test suite: `90 passed` at the Phase 6 completion milestone.
- Focused coverage includes ingestion synchronization, RAG provenance, wiki/RAG separation, response citations, wiki proposal validation, conversation idempotency, HTTP chat, and scheduler lifecycle.
- Every new phase must add focused tests before its checkbox is marked complete.
