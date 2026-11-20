```text
  ___   ___   ___  ___        ___  ___   ___  ___   ___
 |     |   | |__/ |___|      |    |   | |__/   |   |___  \ /  
 |___  |___| |  \ |   |      |___ |___| |  \   |   |___  / \ 
```

# CoraCortex

CoraCortex is a modular, local-first AI framework (Cora) for personal knowledge and automation. Using a privacy-centric RAG architecture, Cora indexes sources like Obsidian and OneNote while executing skills via a four-family plugin system (file converters, ingestion plugins, orchestrator plugins, capability plugins). It supports smart document parsing and personal workflows, with home automation on the roadmap.

## Cora and Experts

The Gradio interface separates normal conversation from stateful workflows:

- **Cora** is the default workspace for personal-knowledge questions, RAG and wiki
  lookup, web search, calendar/todo utilities, and code-backed capabilities.
- **Experts** is an explicit workspace for registered orchestrators. Select an
  Expert in the `Expert context` switcher; that Expert owns subsequent turns
  until you switch, complete it, or exit it.
- **Calendar** remains a direct operations workspace for calendar and todo data,
  rather than an implicit Expert workflow.

Cora, Calendar, and each Expert use separate conversation identities and history.
Normal Cora chat does not silently activate an orchestrator. Expert selection is
authoritative in the Experts tab, and an active Expert can reject a message that
is outside its domain instead of leaking state into Cora.

## What makes this framework unique

Most AI assistants are LLM-first: the model orchestrates, calls tools, and hopes it picked the right ones. This flips it. Your query hits a plugin-first architecture: LLM parses intent → plugin executes deterministically → LLM synthesizes results → plugin acts and formats response. Minimizing hallucinated function calls. No tool ambiguity. Just: understand → execute → interpret → respond. All AI processing and reasoning runs locally unless you wish to use a cloud LLM. Swap your LLM backend (OpenAI, Ollama, whatever) without touching your plugin logic.

## The Model Optimizer

CoraCortex includes a host-specific Ollama model optimizer. Rather than guessing
from model names or GPU labels, it benchmarks the models configured on your
machine, measures their speed and memory use, tests which compatible models can
stay loaded together, and writes a routing plan for that host. That measured,
verified plan is what makes this more than a model picker.

A full optimization is a live operation: it loads models and runs generations
through Ollama. Make sure Ollama is running with your configured models
available, and run it when those models are not needed for other work. CUDA is
not required. The optimizer talks to Ollama; `nvidia-smi` is only an optional
source of NVIDIA VRAM information. Macs and other non-NVIDIA systems use the
optimizer's empirical measurement path, or can provide `--vram-mb` explicitly.

**Windows:** the launcher previews the operation, asks before proceeding, then
optimizes, displays, and verifies the plan:

```bat
run_model_optimizer.bat
```

**macOS / Linux:** from the repository root, first preview, then run the full
optimization and inspect the result:

```bash
.venv/bin/python -m src.llm.model_routing optimize --dry-run
.venv/bin/python -m src.llm.model_routing optimize --yes --vram-percent 85
.venv/bin/python -m src.llm.model_routing show
.venv/bin/python -m src.llm.model_routing verify
```

See [Model Routing](docs/ROUTING.md) for options, simulation, plan details, and
hardware notes.

## Documentation

- **[Architecture](docs/ARCHITECTURE.md)** — System overview, data flow, LLM call hierarchy, tool permission pipeline
- **[Web API](docs/WEB-API.md)** — JSON endpoints (`/health`, `/chat`, todos/calendar) for building your own front-end
- **[Sync & Push](docs/SYNC-PUSH.md)** — Gmail/Graph incremental sync, restart catch-up, Gmail Pub/Sub push setup
- **[Microsoft Graph Auth](docs/MICROSOFT-AUTH.md)** — Entra app registration, delegated permissions, sign-in, troubleshooting
- **[Plugin Guide](docs/PLUGIN-GUIDE.md)** — Four plugin families; Document, Skill (capability), and Orchestrator registration via the plugin host (`config/<name>.yaml`)
- **[Model Routing](docs/ROUTING.md)** — Optimize, inspect, simulate, and verify Ollama model routing plans
- **[Email Architecture](docs/EMAIL-ARCHITECTURE.md)** — Multi-account email channel and ingestion design, configuration, and key modules
- **[Security](SECURITY.md)** — Threat model, credential handling, skill risks
- **[Contributing](CONTRIBUTING.md)** — Development setup, code style, PR process

## Quick Start

### Requirements

- **Python 3.11+** (3.12 recommended)
- **Ollama** (local LLM) or an API key for OpenAI/Google

### Windows Setup

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m playwright install
```

### Linux / macOS Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m playwright install
```

### Run Tests

```bash
# Unit tests only (fast)
pytest tests/ -v

# Opt-in integration tests; may use Ollama and network services
pytest tests/ -m integration -v
```

### Model backend

The sample configuration uses Ollama for the analysis and synthesis routes.
Install Ollama separately, then pull the models used by the sample configuration:

```bat
ollama pull mistral
ollama pull qwen3.5
```

The sample routes use `mistral` for analysis and `qwen3.5:latest` for synthesis.
Your own `config/app.yaml` may specify different models. A `ResourceLock`
serializes access to configured single-instance resources; background work
pauses while a user request is active and resumes after an idle timeout.

The application does not currently load a `.env` file automatically. Model
overrides can be supplied as process environment variables such as
`CORA_MODEL_PROVIDER`, `CORA_MODEL`, and `OLLAMA_MODEL`. Cloud providers require
their provider-specific credentials to be configured in the environment before
use. Keep credentials out of `app.yaml` and out of source control.

### Runtime directories

The application creates `data/`, `kb/`, and `tasks/` automatically on first
run. It also creates `wiki/` with `index.md` and `log.md` when the assistant
starts. These directories contain local databases, vector indexes, imported
knowledge-base files, task definitions, wiki pages, and logs, so they are
intentionally excluded from Git. Runtime configuration lives in `config/`;
the checked-in `.sample` files are examples to copy and customize.

Wiki retrieval is enabled by default. Saving the latest grounded answer through
the **Save Last Answer to Wiki** button is explicit; automatic wiki writes are
disabled by default and can be enabled with `auto_wiki_write: true` in
`config/app.yaml` or `CORA_AUTO_WIKI_WRITE=true`.

**Automatic wiki promotion** can be configured with finer control under the
`wiki.auto_promote` section in `config/app.yaml`:

```yaml
wiki:
  auto_promote:
    enabled: false              # or CORA_WIKI_AUTO_PROMOTE=true
    min_confidence: 0.7         # only promote proposals with confidence >= this
    page_types: []              # empty = all types; e.g. ["travel", "reference"]
    tags: []                    # empty = all tags; e.g. ["important", "verified"]
```

When `auto_wiki_write: true` is set, proposals are promoted unconditionally
(legacy behavior). When `wiki.auto_promote.enabled: true`, the confidence
threshold, page-type filter, and tag filter all apply.

### Launch

After the one-time setup, run:

```bat
run_windows.bat
```

The launcher uses the repository's `.venv`, starts `src.main` from the project
root, and should open the Gradio interface at the local URL printed by Gradio,
normally `http://127.0.0.1:7860`.

### Terminal CLI

With the server running, chat from the terminal — Claude/Copilot-style,
with structured questions rendered as stacked numbered buttons:

```bat
rem No arguments starts interactive chat.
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

### Interface screenshots

![Chat thinking state](notes/images/thinking.png)
![Chat reply](notes/images/finished.png)

### Email Architecture

Email works as both a communication channel and a knowledge-ingestion source.
The multi-account flow, configuration example, module map, and design decisions
are documented in [Email Architecture](docs/EMAIL-ARCHITECTURE.md).

## Project status

See the [MVP roadmap](plan/mvpplan.md) for current implementation status and
planned work. Tool permissions and plugin behavior are covered in the
[Plugin Guide](docs/PLUGIN-GUIDE.md).

