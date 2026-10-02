# Project Design Document: Personal AI Knowledge Assistant

## 1. Project Vision
A modular, local-first AI assistant capable of indexing diverse personal knowledge sources, performing complex information retrieval (RAG), and executing "Skills" (tools) to interact with the digital and physical world.

The system is designed to be **Source-Agnostic** and **Format-Aware**, meaning it doesn't care *where* data comes from, but it knows exactly *how* to read and clean it.

---

## 2. Core Architectural Decisions

### A. The "Configuration as Truth" Pattern
The system state is driven by a `ingestion_plugins.json` file. Adding, enabling, or disabling a data source or a skill is done via configuration.
* **Action:** Modify JSON -> **System State:** Automatically updates on next run or `rescan`.

### B. Odysseus Model Strategy (Multi-Tier AI)
Tasks are routed to different AI models based on complexity to balance cost, speed, and privacy:
* **Simple:** Intent detection, summarization (Local: Ollama/Mistral).
* **Standard:** Complex RAG synthesis, entity extraction (Local/Cloud).
* **Complex:** OCR, Vision-to-Text, Deep Reasoning (Cloud: GPT-4o, Google Vision).

### B1. Interaction Contracts and Two-Stage Routing
The query contract keeps four decisions separate:

| Contract | Meaning | Examples |
| :--- | :--- | :--- |
| **Interaction mode** | What the user is asking the assistant to do. | chat, process, vision, speech, video, unknown |
| **Input modality** | The form of the input that must be understood. | text, document, image, audio, video |
| **Processing tier** | The latency and reasoning budget for the operation. | fast, standard, complex |
| **Model route** | The configured provider and model selected for that operation. | `ollama/mistral-7b`, `google/vision-api` |

Normal chat follows two explicit stages. A fast analysis route produces a validated
`ExecutionPlan` containing mode, modality, tier, search choice, and keywords.
Retrieval then supplies evidence to a stronger synthesis route. The plan is
mapping-compatible for existing callers, while its enum fields and route are
validated at construction. Vision, speech, and video routes remain distinct for
media-aware operations and can be selected without constructing a provider client.

| Input/request | Mode | Modality | Initial route | Typical follow-up route |
| :--- | :--- | :--- | :--- | :--- |
| Ordinary question | chat | text | analysis | synthesis |
| Index or transform a file | process | document | analysis | synthesis |
| Photo or image question | vision | image | analysis | vision or synthesis |
| Recording/transcription | speech | audio | analysis | speech |
| Clip/footage question | video | video | analysis | video |
| Empty or unrecognized request | unknown | unknown | analysis | synthesis |

### B2. Architecture Diagrams

The architecture is also available as focused Mermaid documents:

- [Two-Stage LLM Request Flow](diagram-llm-two-stage.md)
- [RAG and Wiki Relationship](diagram-rag-wiki.md)
- [Mode-Aware Model Selection](diagram-mode-routing.md)
- [CoraCortex System Architecture](diagram-system-architecture.md)

### C. The 4-Category Plugin Model
To maintain modularity, the system separates logic into four distinct plugin types:

| Category | Name | Responsibility | Examples |
| :--- | :--- | :--- | :--- |
| **Cat 1** | **Source Connectors** | Discovery of files/data streams. |  OneNote Export, Obsidian, IMAP. |
| **Cat 2** | **Document Handlers** | Parsing, cleaning, and format onversion. | HTML Stripper, PDF OCR, XLSX Parser. |
| **Cat 3** | **Active Integrations** |  Two-way platform communication. | Google Workspace, Slack, Discord. |
| **Cat 4** | **Skills**| Functional actions (Tools). | Web Search, CLI Execution, Home Automation. |

---

## 3. Data Processing Pipeline (The "Rescan" Engine)

The system uses an incremental update logic to handle large datasets (e.g., 1,500+ OneNote pages) efficiently.

1. **Inventory:** The **Source Connector** (Cat 1) scans the path and generates a list of files.
2. **Deduplication:** A **SQLite Database** tracks file hashes. 
   * *Unchanged:* Skip.
   * *New/Modified:* Proceed to processing.
3. **Routing:** Files are handed to a **Document Handler** (Cat 2) based on extension or source-type.
   * *Example:* OneNote `.md` files are routed to a handler that strips CSS/HTML and converts `<table>` tags to Markdown.
4. **Metadata Enrichment:** Contextual data (Notebook name, Section name, Locale) is injected into the record.
5. **Vectorization:** Cleaned text is stored in **ChromaDB** for semantic search.

---

## 4. Query & Action Orchestration

When a user asks a question, the system follows a three-step process:

1. **Intent Detection:** The AI determines if the user wants information (Search) or action (Skill).
2. **Context Assembly:**
   * **RAG Search:** Retrieve personal facts from ChromaDB.
   * **Skill Execution:** If the user asks for local info (e.g., "McDonald's specials"), the **Web Search Skill** uses the `locale` config to restrict results to the user's specific region.
3. **Synthesis:** The AI combines personal context + web results + skill output into a final response.

---

## 5. Technical Stack

* **Language:** Python 3.10+
* **Vector DB:** ChromaDB (Local persistence)
* **Metadata DB:** SQLite
* **AI Interface:** Custom wrapper supporting OpenAI API and Ollama (Tool-calling enabled).
* **UI:** Gradio / CLI (Initial) -> FastAPI/React (Future).

---

## 6. Project Roadmap

### Phase 1: Foundation (Current)
- [ ] Implement `ingestion_plugins.json` and `config.json` loaders.
- [ ] Build the SQLite `FileTracker` for incremental rescans.
- [ ] Implement **OneNote Source Plugin** (Folder hierarchy parsing).
- [ ] Implement **OneNote HTML Handler** (BeautifulSoup table/style cleaning).

### Phase 2: Intelligence
- [ ] Integrate ChromaDB for vector storage.
- [ ] Connect the existing OpenAI/Ollama wrapper for RAG synthesis.
- [ ] Implement the **Web Search Skill** (Locale-aware).

### Phase 3: Advanced Formats & Skills
- [ ] Add **PDF OCR Handler** (Tesseract/Vision).
- [ ] Add **Media Metadata Handler** (Exif/ID3).
- [ ] Implement **Home Automation Skill** (CLI execution).

### Phase 4: Active Integrations
- [ ] IMAP/Email searching and filtering.
- [ ] Google Workspace plugin.

---

## 7. Directory Structure

```text
/
├── data/                  # SQLite (hashes) & ChromaDB (vectors)
├── config/
│   ├── ingestion_plugins.json       # Source/Skill definitions
│   └── app.yaml           # Locale and AI Model preferences
├── src/
│   ├── main.py            # Entry point for CLI
│   ├── core/
│   │   ├── manager.py     # Rescan Orchestrator
│   │   ├── db.py          # SQLite logic
│   │   └── rag.py         # Vector Search logic
│   ├── plugins/
│   │   ├── sources/       # Cat 1
│   │   ├── handlers/      # Cat 2
│   │   ├── integrations/  # Cat 3
│   │   └── skills/        # Cat 4
│   └── llm/               # AI Wrappers & Tool definitions
```

## 8. Specific OneNote Logic Note
OneNote exports often embed raw HTML within Markdown. The system MUST prioritize the OneNote-specific Handler to strip
```<span>``` , ```<style>``` , and layout garbage while preserving the semantic data within ```<table>``` structures. Path hierarchy (Notebook -> Section -> Page) must be treated as primary metadata.

---

## 9. Stable Contracts (Phase 7)

All cross-module data shapes are defined in `src/core/contracts.py`.  Every
module imports its data types from there rather than defining ad-hoc dicts or
private dataclasses.  This keeps the public API surface consistent and makes
refactoring safe.

### Key contracts

| Contract | Module | Purpose |
| :--- | :--- | :--- |
| `DocumentMeta` | `core.contracts` | Metadata describing a source document before chunking. |
| `DocumentChunk` | `core.contracts` | A single embeddable chunk derived from a source document. |
| `Evidence` | `core.contracts` | A single piece of evidence (RAG, wiki, web, or skill) with a stable citation id. |
| `ToolCall` / `ToolResult` | `core.contracts` | Structured request and response for skill/tool invocation. |
| `WikiFact` | `core.contracts` | A sourced conclusion stored in the wiki. |
| `TaskResult` | `core.contracts` | Outcome of a single task execution with status, timing, and error info. |
| `ChatMessage` | `core.contracts` | A single message in a conversation with role, content, and channel provenance. |
| `ChannelRequest` | `core.contracts` | Normalised inbound request from any channel adapter. |

### Unified registry

`src/core/registry.py` exposes `AppRegistry`, the single object the
application uses to look up any extension point:

```python
registry = AppRegistry()
registry.register_channel("web", web_adapter)
registry.register_skill("web_search", web_search_skill)
registry.get_handler(".pdf")  # → PDFHandler class
```

### Channel adapter contract

All channel adapters (web, email, Slack, …) inherit from
`src.channels.base.ChannelAdapter` and implement a single `handle(payload)`
method that normalises transport-specific fields into the
`ConversationService` contract.

---

## 10. Current Directory Structure

```text
/
├── data/                  # SQLite (hashes) & ChromaDB (vectors)
├── config/
│   ├── ingestion_plugins.json       # Source/Skill definitions
│   └── app.yaml           # Locale, AI models, web server, retention
├── src/
│   ├── main.py            # Entry point — PersonalAssistant class
│   ├── config.py          # AppConfig, WebSearchConfig, WebServerConfig
│   ├── core/
│   │   ├── contracts.py   # Stable data contracts for all subsystems
│   │   ├── registry.py    # AppRegistry — unified extension lookup
│   │   ├── orchestrator.py
│   │   └── manager.py     # Rescan engine
│   ├── channels/
│   │   ├── base.py        # ChannelAdapter ABC
│   │   └── web.py         # WebChatAdapter
│   ├── conversation/
│   │   ├── service.py     # ConversationService (central chat router)
│   │   └── store.py       # SQLite conversation persistence
│   ├── ingestion/
│   │   ├── generic_processor.py  # Canonical ingestion path
│   │   ├── chunking.py
│   │   └── …
│   ├── llm/
│   │   ├── modality.py    # InteractionMode, ExecutionPlan, ModelRoute
│   │   ├── model_router.py
│   │   └── llmrequest.py  # ChatAgent with retries
│   ├── plugins/
│   │   ├── base.py        # DocumentPlugin ABC
│   │   ├── registry.py    # PluginRegistry (document sources)
│   │   ├── skills/        # WebSearchSkill, HomeAutomationSkill
│   │   └── onenote/       # OneNote plugin
│   ├── rag/
│   │   └── search.py      # RAGSearch with EvidenceBundle
│   ├── response/
│   │   └── generator.py   # ResponseGenerator (cited synthesis)
│   ├── wiki/
│   │   └── store.py       # WikiStore (Markdown wiki)
│   ├── tasks/
│   │   └── store.py       # TaskStore with file locking
│   ├── scheduler/
│   │   └── service.py     # TaskScheduler (APScheduler)
│   ├── api/
│   │   └── web.py         # HTTP server with auth + rate limits
│   └── health.py          # Health/status subsystem checks
├── tests/                 # 90+ tests
└── plan/
    └── mvpplan.md         # Living implementation roadmap
```
