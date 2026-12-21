# Set up CoraCortex manually

Use this guide when you want to install and configure CoraCortex yourself.
Choose one setup path below, then launch the application and try the included
sample data.

## Requirements

- Python 3.11+ (3.12 recommended)
- Ollama for a local model backend, or an API key for OpenAI/Google
- Internet access for dependency and model downloads

## 1. Create a virtual environment

### Windows

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m playwright install
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m playwright install
```

## 2. Configure a model backend

Install Ollama separately if you plan to use it locally, then pull the models
used by the sample configuration:

```bat
ollama pull mistral
ollama pull qwen3.5
```

The sample routes use `mistral` for analysis and `qwen3.5:latest` for synthesis.
Your own `config/app.yaml` may specify different models.

CoraCortex does not load a `.env` file automatically. Model overrides can be
supplied as process environment variables such as `CORA_MODEL_PROVIDER`,
`CORA_MODEL`, and `OLLAMA_MODEL`. Cloud providers require their provider-specific
credentials in the environment before use. Keep credentials out of `app.yaml`
and out of source control.

## 3. Create runtime configuration

Runtime configuration lives in `config/`. The checked-in `.sample` files are
examples to copy and customize:

```bat
copy config\app.yaml.sample config\app.yaml
copy config\ingestion_plugins.json.sample config\ingestion_plugins.json
```

On Linux / macOS:

```bash
cp config/app.yaml.sample config/app.yaml
cp config/ingestion_plugins.json.sample config/ingestion_plugins.json
```

Copy only the additional plugin or integration configuration files you intend
to use. Keep credentials and secrets in environment variables or your
environment-specific configuration, not in source-controlled files.

### Optional: ThunderCraft photo search

Copy `config/thundercraft_search.yaml.sample` to
`config/thundercraft_search.yaml`, set `enabled: true`, and point `executable`
to the ThunderCraft executable:

```yaml
enabled: true
executable: "D:\\code\\ThunderCraft\\app\\target\\release\\thundercraft.exe"
db: ""
timeout_seconds: 30
default_limit: 50
max_limit: 200
```

`executable` may also be a command name found on `PATH`, such as
`thundercraft`. Use `db` only when ThunderCraft should be forced to one
specific `photo_cache.db`; otherwise leave it blank and ThunderCraft uses its
configured database or `THUNDERCRAFT_CACHE_DB`.

This capability is live and read-only. It does not ingest ThunderCraft metadata
into Cora and does not require ThunderCraft's MCP server to run.

## 4. Launch CoraCortex

### Windows

```bat
run_windows.bat
```

The launcher uses the repository's `.venv` and starts `src.main` from the
project root. Open the local URL printed by Gradio, normally
`http://127.0.0.1:7860`.

### Linux / macOS

```bash
.venv/bin/python -m src.main
```

Open the local URL printed by Gradio.

Convenience launchers are included for macOS and Linux:

```bash
./run_cora.sh
```

## 5. Try the terminal CLI

With the server running, start interactive chat:

```bat
rem Windows
cora.bat
```

```bash
./cora.sh
```

Useful slash commands include `/health`, `/todos`, `/today`, `/week`, `/new`,
and `/quit`. Point the CLI elsewhere with `CORA_API_URL` / `CORA_API_KEY`;
see the [Web API](WEB-API.md) guide.

## 6. Try sample data

The `samples/` directory contains demo files for testing ingestion and retrieval:

- `samples/welcome.md` - Project overview and quick start
- `samples/meeting-notes.md` - Sample meeting notes
- `samples/travel-aruba.md` - Travel planning document
- `samples/recipe-pasta.md` - Recipe collection
- `samples/architecture-alpha.md` - Technical architecture doc

On Windows, copy the files into the knowledge base and ingest them from the
Knowledge Base tab:

```bat
if not exist kb mkdir kb
copy samples\*.md kb\
```

On Linux / macOS:

```bash
mkdir -p kb
cp samples/*.md kb/
```

## Runtime directories

The application creates `data/`, `kb/`, `tasks/`, and `wiki/` as needed.
These directories contain local databases, vector indexes, imported knowledge,
task definitions, wiki pages, and logs, and are intentionally excluded from
Git.

Wiki retrieval is enabled by default. Saving the latest grounded answer through
**Save Last Answer to Wiki** is explicit. Automatic wiki writes require
`auto_wiki_write: true` in `config/app.yaml` or
`CORA_AUTO_WIKI_WRITE=true`.

## Test your installation

Run unit tests:

```bash
.venv/bin/python -m pytest tests/ -v
```

On Windows, use:

```bat
.venv\Scripts\python.exe -m pytest tests\ -v
```

Opt-in integration tests may use Ollama and network services:

```bash
.venv/bin/python -m pytest tests/ -m integration -v
```

On Windows:

```bat
.venv\Scripts\python.exe -m pytest tests\ -m integration -v
```

## Next steps

- [Architecture](ARCHITECTURE.md)
- [Plugin Guide](PLUGIN-GUIDE.md)
- [Model Routing](ROUTING.md)
- [Web API](WEB-API.md)
- [Contributing](../CONTRIBUTING.md)

## Optional feature setup

These guides can be followed manually or given to a coding agent:

- [Set up Google Workspace](SETUP-GOOGLE-WORKSPACE.md)
- [Set up email](SETUP-EMAIL.md)
- [Set up Microsoft Graph](SETUP-MICROSOFT.md)
- [Set up Todoist](SETUP-TODOIST.md)
- [Export and import OneNote](SETUP-ONENOTE.md)
- [Import a photo library](SETUP-PHOTO-LIBRARY.md)
- [Import a music library](SETUP-MUSIC-LIBRARY.md)
