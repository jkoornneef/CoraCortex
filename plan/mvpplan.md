Plan: CoraCortex Public MVP Roadmap

## Implementation Status

- [x] Add deterministic, structure-aware chunking that preserves Markdown tables.
- [x] Repair the legacy ingestion pipeline so it compiles.
- [x] Add SQLite connection cleanup and duplicate-document protection.
- [x] Wire the Chroma collection into the application document processor.
- [x] Make the plugin-aware processor the canonical ingestion path.
- [x] Add repeatable ingestion tests for new, changed, unchanged, and deleted files.
- [x] Return stable source, document, chunk, and evidence identifiers from RAG search.
- [x] Apply scalar metadata filters to vector retrieval and test filtered evidence results.
- [x] Expose wiki and RAG results as separate evidence branches.
- [x] Add citation-aware LLM response synthesis.
- [x] Add validated, source-backed wiki proposals with explicit persistence.

Current implementation slice: ingestion, evidence separation, citation-aware synthesis, and controlled wiki writes are covered. The next gate is central conversation state and the first web chat adapter.

Recommended order

Architecture contract

Consolidate the duplicated ingestion/orchestration paths.
Define stable contracts for documents, chunks, evidence, conversations, messages, tools, wiki facts, and task results.
Separate:
Source connectors
Document handlers
Skills
Communication channel plugins
Treat all channels as adapters around one central conversation service.
Canonical ingestion

Stabilize OneNote ingestion first.
Add local Markdown and HTML ingestion.
Implement hash-based incremental processing, deletion detection, idempotent updates, and stale chunk removal.
Preserve OneNote hierarchy, headings, tables, and provenance.
Replace basic paragraph splitting with structure-aware chunking.
Add ingestion fixtures and tests.
Retrieval and evidence

Consolidate vector and metadata retrieval behind one service.
Add filtering by source, hierarchy, and recency.
Return evidence with source IDs, paths, metadata, and scores.
Search the wiki separately from RAG, then merge results deliberately.
Keep the principle explicit: RAG provides evidence and discovery; wiki provides conclusions and extension.
LLM and wiki synthesis

Complete model routing, provider configuration, retries, timeouts, structured output, and fake test providers.
Implement intent classification, retrieval, tool selection, bounded tool execution, and response synthesis.
Add sourced automatic wiki synthesis with confidence, source IDs, update reasons, and audit history.
Avoid silent overwriting when conclusions conflict.
Conversation core and web chat

Add a single personal profile and durable conversation/message store.
Implement the web channel first.
Route every message through the same central orchestrator.
Make inbound/outbound processing idempotent and retryable.
Test multi-turn continuity, RAG answers, wiki answers, errors, and tool responses.
Email chat

Add email as a communication adapter after web chat is stable.
Handle message IDs, threads, reply quoting, deduplication, retries, and loop prevention.
Keep email used for chat separate from any future email datasource connector.
Tasks, scheduling, and operations

Connect rescans and assistant actions to the existing task and cron scheduler.
Fix current import/runtime mismatches.
Add locking, idempotency, time zones, structured logs, health checks, authorization, rate limits, and secret redaction.
Public repository release

Add clean setup instructions, example configuration, synthetic data, dependency metadata, tests, architecture documentation, and plugin guidance.
Verify a fresh clone can ingest data, answer through web chat, cite evidence, write a wiki conclusion, run a scheduled task, and recover from provider failure.
Key files

design doc.md: update the plugin taxonomy, central chat model, email separation, and RAG/wiki boundary.
manager.py: consolidate the rescan implementation.
base.py and registry.py: establish canonical plugin contracts.
src/helper/ingestion/pipeline.py: structure-aware chunking and provenance.
schema.py: document, chunk, metadata, and provenance persistence.
search.py: unified evidence retrieval.
orchestrator.py: central query, skill, retrieval, and synthesis flow.
store.py: sourced and auditable wiki updates.
store.py and service.py: scheduled operations.
New modules under src/conversation/, src/channels/, and src/api/: conversation persistence, channel adapters, and web transport.
Decisions captured

Personal-first system with one configured user/profile.
OneNote plus local Markdown/HTML for MVP ingestion.
Web chat is the first live communication adapter.
Email chat comes next, with datasource email remaining separate.
Automatic wiki synthesis is allowed, but must be sourced, confidence-aware, versioned, and auditable.
Slack, Discord, SMS, PDF/OCR, photo understanding, IMAP ingestion, and home automation remain later extensions.