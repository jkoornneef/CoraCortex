```text
  ___   ___   ___  ___        ___  ___   ___  ___   ___
 |     |   | |__/ |___|      |    |   | |__/   |   |___  \ /  
 |___  |___| |  \ |   |      |___ |___| |  \   |   |___  / \ 
```

# CoraCortex

CoraCortex is a modular, local-first AI framework (Cora) for personal knowledge and automation. Using a privacy-centric RAG architecture, Cora indexes sources like Obsidian|OneNote while executing skills via a 4-category plugin system. From smart document parsing to home automation, Cora transforms fragmented data into an actionable digital brain.

## What makes this framework unique

Most AI assistants are LLM-first: the model orchestrates, calls tools, and hopes it picked the right ones. This flips it. Your query hits a plugin-first architecture: LLM parses intent → plugin executes deterministically → LLM synthesizes results → plugin acts and formats response. No hallucinated function calls. No tool ambiguity. Just: understand → execute → interpret → respond. Everything runs locally. Swap your LLM backend (OpenAI, Ollama, whatever) without touching your plugin logic.

## Windows Demo Setup

Run these commands from the repository root in PowerShell or Command Prompt:

```bat
py -3.13 -m venv .venv
.venv\\Scripts\\python.exe -m pip install --upgrade pip
.venv\\Scripts\\python.exe -m pip install -r requirements.txt
```

The repository also includes `start\_venv.bat` and `end\_venv.bat` for interactive
shell use. They only activate/deactivate an existing environment; they do not
create it or install dependencies.

### Model backend

The default configuration uses Ollama for the analysis and synthesis routes.
Install Ollama separately, then install the configured models, for example:

```bat
ollama pull mistral
ollama pull neural-chat
```

* Note: Ollama fetch seems to be named `mistral` not `mistral-7b` in the current release. The configuration uses `mistral` for the analysis route and `neural-chat` for the synthesis route.



The application does not currently load a `.env` file automatically. Model
overrides can be supplied as process environment variables such as
`CORA\_MODEL\_PROVIDER`, `CORA\_MODEL`, and `OLLAMA\_MODEL`. Cloud providers require
their provider-specific credentials to be configured in the environment before
use. Keep credentials out of `app.yaml` and out of source control.

### Runtime directories

The application creates `data/`, `kb/`, and `tasks/` automatically on first
run. It also creates `wiki/` with `index.md` and `log.md` when the assistant
starts. These directories contain local databases, vector indexes, imported
knowledge-base files, task definitions, wiki pages, and logs, so they are
intentionally excluded from Git. The configuration files under `src/config/`
are the versioned project defaults.

Wiki retrieval is enabled by default. Saving the latest grounded answer through
the **Save Last Answer to Wiki** button is explicit; automatic wiki writes are
disabled by default and can be enabled with `auto\_wiki\_write: true` in
`src/config/app.yaml` or `CORA\_AUTO\_WIKI\_WRITE=true`.

### Launch

After the one-time setup, run:

```bat
run\_windows.bat
```

The launcher uses the repository's `.venv`, starts `src.main` from the project
root, and should open the Gradio interface at the local URL printed by Gradio,
normally `http://127.0.0.1:7860`.

### Demo flow

#### See

1. Start Ollama and confirm the configured models respond.
2. Run `run\_windows.bat`.
3. Open the local Gradio URL.
4. Use the **Knowledge Base** tab to process a directory containing Markdown or
text files. The configured `kb\_root` is `./kb` unless changed in
`src/config/app.yaml`.
5. Ask a question in the **Chat** tab, such as `When did we visit Aruba?`.
6. Show the terminal output for intent analysis and retrieved result counts.
7. Explain the architecture using the Mermaid documents in `notes/`:

   * `diagram-llm-two-stage.md`
   * `diagram-rag-wiki.md`
   * `diagram-mode-routing.md`
   * `diagram-system-architecture.md`
8. Add `notes/potential agentic tool call.md` to the `/kb` folder, import it into
the knowledge base, and ask the prompt shown in the test capture below. This
demonstrates automated document ingestion and querying agent-generated notes.

   *FirstTest.png: adding only `notes/potential agentic tool call.md` to `/kb`,
importing it into the knowledge base, and asking that prompt.*

![First knowledge-base test](notes/FirstTest.png)

The current demo proves ingestion, RAG retrieval, mode-aware analysis, cited
synthesis, durable conversation state, and scheduled rescan foundations. Web
search, real vision/audio/video handlers, email chat, and automatic wiki
promotion still require additional implementation.

### MVP Progress

###### See `plan/mvpplan.md` for detailed phase-wise progress and next steps.

* \[x] Ingestion of Markdown and OneNote data.
* \[x] RAG evidence retrieval with provenance.
* \[x] Wiki separation and controlled persistence.
* \[x] Cited synthesis in responses.
* \[x] Durable web chat conversation state.
* \[x] Scheduled rescans.
* \[x] Operational hardening: logging, health checks, authorization, rate limits, retries, task locking, and data retention.
* \[x] Web search integration.
* \[ ] Real vision/audio/video handlers.
* \[ ] Email chat integration.
* \[ ] Automatic wiki promotion.

