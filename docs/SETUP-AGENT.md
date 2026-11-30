# Set up CoraCortex with an AI coding agent

Use this guide to ask a coding agent to prepare CoraCortex in an existing
workspace. Give the agent the checklist below and tell it to stop and report
any credential, platform, or dependency decision it cannot safely infer.

## Goal

Set up CoraCortex so it can launch from the repository root with a local Ollama
backend or a configured cloud provider.

## Agent checklist

1. Confirm this repository root and verify that Python 3.11+ is available.
   Prefer Python 3.12 on Windows.
2. Create `.venv`, upgrade pip, install `requirements.txt`, and install
   Playwright browsers.
3. Confirm Ollama is available if the local backend is requested.
4. Pull the sample models `mistral` and `qwen3.5`.
5. Create runtime configuration from `config/app.yaml.sample`.
   Also copy `config/ingestion_plugins.json.sample` when plugin setup is needed.
6. Stop if credentials or required cloud-provider configuration are missing;
   do not commit secrets.
7. Launch the application and verify the Gradio URL and `/health` endpoint.
8. Run the unit test suite and report any failures.
9. On Linux / macOS, offer to create convenience shell scripts analogous to
   `run_windows.bat` and `cora.bat`.

## Commands

On Windows:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m playwright install
ollama pull mistral
ollama pull qwen3.5
copy config\app.yaml.sample config\app.yaml
run_windows.bat
```

On Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m playwright install
ollama pull mistral
ollama pull qwen3.5
cp config/app.yaml.sample config/app.yaml
.venv/bin/python -m src.main
```

After setup, the agent can offer to add convenience shell scripts for macOS
and Linux, such as `run_cora.sh` for the Gradio application and `cora.sh` for
terminal chat. These scripts should activate or directly invoke `.venv` and
start the same modules used by the Windows launchers.

## Model configuration

The sample configuration uses `mistral` for analysis and `qwen3.5:latest` for
synthesis. The agent should not replace provider names or model names unless
the user asks or local Ollama models are unavailable.

CoraCortex does not load a `.env` file automatically. Model overrides can be
supplied through `CORA_MODEL_PROVIDER`, `CORA_MODEL`, and `OLLAMA_MODEL`.
Cloud-provider credentials must be supplied through the environment before
launch. Never write credentials into `config/app.yaml`.

## Launch and verification

After setup, the Windows launcher starts `src.main` and should print a Gradio
URL, normally `http://127.0.0.1:7860`. The agent should verify startup through
that URL or the application health endpoint.

Terminal chat is available with:

```bat
rem Windows
cora.bat
```

```bash
# Linux / macOS
.venv/bin/python -m src.cli chat
```

Useful slash commands include `/health`, `/todos`, `/today`, `/week`, `/new`,
and `/quit`.

## Runtime directories

The application creates `data/`, `kb/`, `tasks/`, and `wiki/` as needed.
These directories contain local databases, vector indexes, imported knowledge,
task definitions, wiki pages, and logs, and are intentionally excluded from
Git.

Do not treat runtime directories or generated logs as source files. Runtime
configuration belongs in `config/`; checked-in `.sample` files are templates,
not live credentials.

## Sample data

The `samples/` directory contains demo files for ingestion and retrieval:

- `samples/welcome.md`
- `samples/meeting-notes.md`
- `samples/travel-aruba.md`
- `samples/recipe-pasta.md`
- `samples/architecture-alpha.md`

To test ingestion, copy the Markdown samples into `kb/`, then use the
Knowledge Base tab.

On Windows:

```bat
if not exist kb mkdir kb
copy samples\*.md kb\
```

On Linux / macOS:

```bash
mkdir -p kb
cp samples/*.md kb/
```

## Tests

Run unit tests:

```bat
.venv\Scripts\python.exe -m pytest tests\ -v
```

On Linux / macOS:

```bash
.venv/bin/python -m pytest tests/ -v
```

Opt-in integration tests may use Ollama and network services:

```bat
.venv\Scripts\python.exe -m pytest tests\ -m integration -v
```

```bash
.venv/bin/python -m pytest tests/ -m integration -v
```

## Next steps

- [Architecture](ARCHITECTURE.md)
- [Plugin Guide](PLUGIN-GUIDE.md)
- [Model Routing](ROUTING.md)
- [Web API](WEB-API.md)
- [Contributing](../CONTRIBUTING.md)

## Optional feature setup

Give the agent either the relevant guide or your requested feature and a
credential-free prompt asking it to follow the guide, stop before secret or
account changes, and report exactly what you need to complete:

- [Set up Google Workspace](SETUP-GOOGLE-WORKSPACE.md)
- [Set up email](SETUP-EMAIL.md)
- [Set up Microsoft Graph](SETUP-MICROSOFT.md)
- [Export and import OneNote](SETUP-ONENOTE.md)
- [Import a photo library](SETUP-PHOTO-LIBRARY.md)
- [Import a music library](SETUP-MUSIC-LIBRARY.md)
