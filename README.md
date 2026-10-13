```text
  ___   ___   ___  ___        ___  ___   ___  ___   ___
 |     |   | |__/ |___|      |    |   | |__/   |   |___  \ /  
 |___  |___| |  \ |   |      |___ |___| |  \   |   |___  / \ 
```

# CoraCortex

CoraCortex is a modular, local-first AI framework (Cora) for personal knowledge and automation. Using a privacy-centric RAG architecture, Cora indexes sources like Obsidian|OneNote while executing skills via a 4-family plugin system (file converters, ingestion plugins, orchestrator plugins, capability plugins). From smart document parsing to home automation, Cora transforms fragmented data into an actionable digital brain.

## What makes this framework unique

Most AI assistants are LLM-first: the model orchestrates, calls tools, and hopes it picked the right ones. This flips it. Your query hits a plugin-first architecture: LLM parses intent → plugin executes deterministically → LLM synthesizes results → plugin acts and formats response. No hallucinated function calls. No tool ambiguity. Just: understand → execute → interpret → respond. Everything runs locally. Swap your LLM backend (OpenAI, Ollama, whatever) without touching your plugin logic.

## Documentation

- **[Architecture](docs/ARCHITECTURE.md)** — System overview, data flow, LLM call hierarchy, tool permission pipeline
- **[Web API](docs/WEB-API.md)** — JSON endpoints (`/health`, `/chat`, todos/calendar) for building your own front-end
- **[Sync & Push](docs/SYNC-PUSH.md)** — Gmail/Graph incremental sync, restart catch-up, Gmail Pub/Sub push setup
- **[Microsoft Graph Auth](docs/MICROSOFT-AUTH.md)** — Entra app registration, delegated permissions, sign-in, troubleshooting
- **[Plugin Guide](docs/PLUGIN-GUIDE.md)** — Four plugin families; Document, Skill (capability), and Orchestrator registration via the plugin host (`config/<name>.yaml`)
- **[Model Routing](docs/ROUTING.md)** — Optimize, inspect, simulate, and verify Ollama model routing plans
- **[Security](SECURITY.md)** — Threat model, credential handling, skill risks
- **[Contributing](CONTRIBUTING.md)** — Development setup, code style, PR process

## Quick Start

### Requirements

- **Python 3.11+** (3.12 or 3.12 recommended)
- **Ollama** (local LLM) or an API key for OpenAI/Google

### Windows Setup

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
cd .venv\Scripts\activate.bat
playwright install
```

### Linux / macOS Setup

```bash
python3 -3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
playwright install
```

### Run Tests

```bash
# Unit tests only (fast)
pytest tests/ -v

# Include live Ollama integration tests
pytest tests/ -m integration -v
```

### Model backend

The default configuration uses Ollama for the analysis and synthesis routes.
A generic `ResourceLock` serialises access to scarce single-instance resources (LLM, OCR, TTS).  When a user message arrives background tasks pause.  After an idle timeout, background ingestion resumes.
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

**Automatic wiki promotion** can be configured with finer control under the
`wiki.auto\_promote` section in `app.yaml`:

```yaml
wiki:
  auto_promote:
    enabled: false              # or CORA_WIKI_AUTO_PROMOTE=true
    min_confidence: 0.7         # only promote proposals with confidence >= this
    page_types: []              # empty = all types; e.g. ["travel", "reference"]
    tags: []                    # empty = all tags; e.g. ["important", "verified"]
```

When `auto\_wiki\_write: true` is set, proposals are promoted unconditionally
(legacy behavior).  When `wiki.auto\_promote.enabled: true`, the confidence
threshold, page-type filter, and tag filter all apply.

### Launch

After the one-time setup, run:

```bat
run\_windows.bat
```

The launcher uses the repository's `.venv`, starts `src.main` from the project
root, and should open the Gradio interface at the local URL printed by Gradio,
normally `http://127.0.0.1:7860`.

### Terminal CLI

With the server running, chat from the terminal — Claude/Copilot-style,
with structured questions rendered as stacked numbered buttons:

```bat
rem no arguments = interactive chat
 cora.bat
```

Slash commands: `/health`, `/todos`, `/today`, `/week`, `/new`, `/quit`.
Point it elsewhere with `CORA_API_URL` / `CORA_API_KEY` (see
[Web API](docs/WEB-API.md)). The same commands work via
`python -m src.cli chat`.

### Sample Data

The `samples/` directory contains demo files for testing ingestion and retrieval:

- `samples/welcome.md` — Project overview and quick start
- `samples/meeting-notes.md` — Sample meeting notes
- `samples/travel-aruba.md` — Travel planning document
- `samples/recipe-pasta.md` — Recipe collection
- `samples/architecture-alpha.md` — Technical architecture doc

To try ingestion, copy files to `kb/` and use the Knowledge Base tab:

```bat
copy samples\*.md kb\
```

### Demo flow

![First knowledge-base test](notes/FirstTest.png)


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

![First trip plan test](notes/TripPlanTest1.png)
![First shopping test](notes/ShoppingTest1.png)

The current demo proves ingestion, RAG retrieval, mode-aware analysis, cited
synthesis, durable conversation state, scheduled rescans, and email
communication. Web search, real vision/audio/video handlers, and automatic wiki
promotion still require additional implementation.

### Email Architecture

CoraCortex supports email as both a **communication channel** (interactive chat)
and a **datasource** (document ingestion), with shared MIME parsing utilities.

The system uses a **multi-account architecture** that supports two modes
(config flags per account, symmetric with `google_workspace:gmail` and
`microsoft_graph:mail`):

- **Single-account mode:** One IMAP connection with both
  `channel_enabled: true` and `ingestion_enabled: true` handles ingestion
  and chat. Chat messages are identified by sender whitelist + assistant
  name in the subject. Everything else is ingested into the RAG corpus.
- **Dual-account mode:** Flags split across accounts — the
  `channel_enabled` account routes whitelisted senders directly to the
  conversation (no subject trigger needed); `ingestion_enabled` accounts
  process incoming email for RAG. Any number of ingestion accounts can be
  attached (each gets its own IDLE connection and state file).

```
                        ┌──────────────────────────────────┐
                        │ app.yaml config                 │
                        │ smtp_imap.email:                │
                        │   assistant_name, whitelist     │
                        │   accounts:                     │
                        │     primary: (both flags)       │
                        │     archive: (ingestion only)   │
                        └───────────┬──────────────────────┘
                                    │
        ┌───────────────────────────┼───────────────────────────┐
        │                           │                           │
┌───────▼────────┐         ┌────────▼───────┐         ┌─────────▼──────┐
│ Primary IMAP   │         │ Extra ingest   │         │ Chat IMAP      │
│ IDLE Service   │         │ IDLE Services  │         │ IDLE Service   │
│ (combined or   │         │ (one per       │         │ (dual mode:    │
│  ingest-only)  │         │  account)      │         │  channel acct) │
└───────┬────────┘         └────────┬───────┘         └─────────┬──────┘
        │                           │                           │
        ├─► Save to cache (.eml)    ├─► Save to cache (.eml)    ├─► Whitelist check
        │                           │                           │
        └─► EmailPlugin → RAG corpus┘                           ├─► EmailAdapter → ConversationService
                                                                │     → LLM response → smtplib reply
                                                (single mode: same IMAP, subject trigger)
```

**Key modules:**

| Module | Purpose |
|--------|---------|
| `src/channels/email.py` | `EmailAdapter(ChannelAdapter)` — maps email to conversation service |
| `src/channels/email_transport.py` | `IMAPClientManager` (persistent + IDLE + move/copy/delete) + smtplib sender |
| `src/channels/email_idle.py` | `EmailIdleService` — push-based monitoring, routing, startup catch-up |
| `src/mail/operations.py` | `EmailOperations` — high-level IMAP ops: read, search, send, move, copy, delete, folders |
| `src/ingestion/email_utils.py` | Shared MIME parsing, header extraction, thread mapping |
| `src/ingestion/email_to_md.py` | Email → Markdown converter |
| `src/ingestion/email_metadata.py` | `EmailMetadata` — structured metadata extraction (sender, recipients, date, thread ID) |
| `src/ingestion/chunking.py` | `chunk_email_thread()` — thread-aware chunker preserving email boundaries |
| `src/plugins/email/plugin.py` | `EmailPlugin(DocumentPlugin)` — ingest emails as RAG documents |
| `src/plugins/skills/email_ops.py` | `EmailOpsSkill` — LLM tool for email read/send/reply/delete/move |

**Email configuration** in `config/app.yaml` (named accounts with role
flags — the same `channel_enabled` / `ingestion_enabled` shape used by
`google_workspace:gmail` and `microsoft_graph:mail`):

```yaml
smtp_imap:
  email:
    assistant_name: "Cora"          # subject trigger + mark-as-read filter
    whitelist:                      # senders allowed to chat
      - "you@example.com"

    accounts:
      primary:
        channel_enabled: true       # use as communication channel
        ingestion_enabled: true     # use as RAG ingestion source
        cache_path: "./data/email_cache"
        mailbox: "INBOX"
        imap_host: ""               # e.g. imap.gmail.com
        imap_port: 993
        imap_username: ""
        imap_password: ""           # prefer env CORA_IMAP_PASSWORD
        imap_use_ssl: true
        smtp_host: ""               # e.g. smtp.gmail.com
        smtp_port: 587
        smtp_username: ""
        smtp_password: ""           # prefer env CORA_SMTP_PASSWORD
        smtp_use_tls: true

      # archive:                    # any number of extra accounts
      #   channel_enabled: false
      #   ingestion_enabled: true
      #   imap_host: "imap.oldhost.com"
      #   imap_username: "you@oldhost.com"
```

At most one account may set `channel_enabled: true`. The legacy
`email.account/ingest/chat` format is still accepted.

**LLM Tool Calling:**
- Agentic tool calling can be enabled and disabled per model, and plugin.
- Individual tools can also be allowed or disallowed per model and plugin.
- All tools are enabled by default unless explicitly disallowed.
- A plugin must explicitly declare which tools it supports, so the system knows which tools can be invoked for that plugin.
- This protects the system from executing unauthorized or potentially harmful tools, ensuring that only explicitly allowed tools can be invoked.
- Further this allows for a clearer and leaner context for the LLM, as it only needs to consider the tools that are explicitly allowed for the current plugin and model.
- List of supported tools: 
  - ["read_file", "write_file", "read_image", "list_directory", "get_file_info", "run_command", "run_python", "query_rag", "copy_file", "delete_file", "create_directory", "delete_directory", "get_system_info", "clipboard", "screenshot", "ocr_image"]
  
**Design decisions:**
- IMAPClient IDLE mode: server pushes notifications, no polling/scheduler
- smtplib: stdlib for outbound email, no new dependency
- Shared MIME parsing between ingestion and communication paths
- Thread mapping via Message-ID / In-Reply-To / References headers
- Dual-instance: separate IMAP connections when ingest and chat differ
- Single-account: `assistant_name` in subject triggers chat routing
- Plugin email manipulation: `EmailOperations` provides read/send/move/copy/delete/search
- Email metadata extraction: `EmailMetadata` dataclass with structured fields for all headers, thread context, and body preview
- Thread-aware chunking: `chunk_email_thread()` preserves email boundaries and keeps headers attached to bodies during RAG ingestion
- LLM email tool: `EmailOpsSkill` exposes search, read, send, reply, move, copy, delete, and folder listing to the assistant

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
* \[x] Email communication adapter (IMAPClient IDLE + smtplib).
* \[x] Email datasource ingestion (MIME parsing, EmailPlugin).
* \[x] Dual-instance email architecture (separate ingest + chat accounts).
* \[x] Email operations API (move, copy, delete, search, folders).
* \[x] Email metadata extraction (`email_metadata.py`).
* \[x] Email-specific thread chunking (`chunk_email_thread`).
* \[x] Email LLM tool/skill (`EmailOpsSkill` — read/send/reply/delete/move).
* \[x] LLM provider configuration — dynamic registry in app.yaml, env var overrides, custom providers.
* \[x] Automatic wiki promotion — confidence gating, page-type/tag filters, env overrides.
* \[x] Music plugin — MP3/FLAC/AAC/Ogg ingestion with path metadata and mismatch detection.
* \[x] Photo Album plugin — image file ingestion with EXIF, path metadata, and optional LLM description.
  * Each directory can handle a ``context.md`` or ``context.txt`` file to add LLM-friendly context for that directory's contents. (i.e. "Today's photos taken at Magens Bay, St Thomas, USVI during the vacation.")
* \[x] **Skill plugin architecture** — action-oriented plugins with OpenAI-compatible tool schemas, context providers, and the `SkillPlugin` ABC.
* \[x] **Plugin host** — capability + orchestrator plugins register via `src/plugins/host.py` factories and `config/<name>.yaml` (no hand-wiring in `main.py`).
* \[x] **Action routing** — two-phase `ActionClassifier` (question/action/both) routes queries to relevant skills; tool-aware synthesis lets the LLM invoke skills during response generation.
* \[x] **Calendar & Todo system** — `CalendarOpsSkill` and `TodoOpsSkill` with full CRUD, context providers for upcoming events/todos, and SQLite persistence.
* \[x] **REST API & Web UI** — CRUD endpoints for todos and calendar (`/api/todos`, `/api/calendar`, `/api/dashboard`) plus a dark-themed tri-fold web SPA.
* \[ ] Real vision/audio/video handlers.
* \[x] External provider sync Google Workspace. 
  * Download OAuth2 client secrets from Google Cloud Console → save as config/google_credentials.json
  * Set google_workspace.enabled: true in app.yaml and configure which services to enable
* \[ ] External provider sync Todoist.
* \[x] External provider sync MS Graph API.
  * Register the app at https://entra.microsoft.com and authenticate — see [docs/MICROSOFT-AUTH.md](docs/MICROSOFT-AUTH.md)
  * Run `microsoft_oauth_authenticate.bat`, then set `microsoft_graph.enabled: true` + `client_id` in app.yaml and enable the services you want
* \[ ] Workflow engine for multi-step planning (vacation planner, medication reminders).

