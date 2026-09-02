# Project Design Document: Personal AI Knowledge Assistant

## 1. Project Vision
A modular, local-first AI assistant capable of indexing diverse personal knowledge sources, performing complex information retrieval (RAG), and executing "Skills" (tools) to interact with the digital and physical world.

The system is designed to be **Source-Agnostic** and **Format-Aware**, meaning it doesn't care *where* data comes from, but it knows exactly *how* to read and clean it.

---

## 2. Core Architectural Decisions

### A. The "Configuration as Truth" Pattern
The system state is driven by a `plugins.json` file. Adding, enabling, or disabling a data source or a skill is done via configuration.
* **Action:** Modify JSON -> **System State:** Automatically updates on next run or `rescan`.

### B. Odysseus Model Strategy (Multi-Tier AI)
Tasks are routed to different AI models based on complexity to balance cost, speed, and privacy:
* **Simple:** Intent detection, summarization (Local: Ollama/Mistral).
* **Standard:** Complex RAG synthesis, entity extraction (Local/Cloud).
* **Complex:** OCR, Vision-to-Text, Deep Reasoning (Cloud: GPT-4o, Google Vision).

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
- [ ] Implement `plugins.json` and `config.json` loaders.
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
│   ├── plugins.json       # Source/Skill definitions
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
