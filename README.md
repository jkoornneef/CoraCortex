```text
  ___   ___   ___  ___        ___  ___   ___  ___   ___
 |     |   | |__/ |___|      |    |   | |__/   |   |___  \ /  
 |___  |___| |  \ |   |      |___ |___| |  \   |   |___  / \ 
```

# CoraCortex

CoraCortex is a modular AI framework tuned for running LLMs locally through Ollama while keeping personal knowledge and automation private. Using a privacy-centric RAG architecture, Cora indexes sources like Obsidian and OneNote while executing skills through a four-family plugin system (file converters, ingestion plugins, orchestrator plugins, and capability plugins). It also supports cloud LLMs that expose an OpenAI-compatible API. Smart document parsing and personal workflows are available today, with home automation on the roadmap.

## How Cora works

Cora puts a plugin-first architecture between your question and the AI:

`your request -> intent parsing -> deterministic plugin execution -> grounded synthesis -> response`

- **Cora** handles personal-knowledge questions, RAG and wiki lookup, web search,
  calendar and todo utilities, and code-backed capabilities.
- **Experts** run explicit, stateful workflows selected in the `Expert context`
  switcher.
- **Calendar** provides direct operations for calendar and todo data.

The Gradio interface keeps separate conversation history for Cora, Calendar,
and each Expert. CoraCortex is designed primarily for local LLMs through
Ollama, but can also be configured for cloud LLM providers that support the
OpenAI API format.

## Optimized model swapping

CoraCortex profiles your configured Ollama models and hardware to build a
host-specific VRAM plan. It measures model speed, memory use, and load time,
identifies which compatible models can remain loaded together, and tunes routing to
make model swapping practical without guessing from model names or GPU labels.
The measured plan can be inspected and verified before it is used. See
[Model Routing](docs/ROUTING.md) for details.

## Quick start

**Requirements:** Python 3.11+ and Ollama, or an API key for OpenAI/Google.
Python 3.12 is recommended. CI validates Python 3.11 and 3.12 on Linux,
with Windows launchers and macOS/Linux shell launchers available.

- [Set up CoraCortex manually](docs/SETUP-HUMAN.md)
- [Set up CoraCortex with an AI coding agent](docs/SETUP-AGENT.md)

## Interface

![Chat thinking state](notes/images/thinking.png)

![Chat reply](notes/images/finished.png)

## Explore further

- **[Architecture](docs/ARCHITECTURE.md)** - System overview and data flow
- **[Plugin Guide](docs/PLUGIN-GUIDE.md)** - Four plugin families and registration
- **[Model Routing](docs/ROUTING.md)** - Ollama optimization and host-specific plans
- **[Workflow Engine](docs/WORKFLOW-ENGINE.md)** - Shared lifecycle and step coordination
- **[Web API](docs/WEB-API.md)** - JSON chat, health, todo, and calendar endpoints
- **[Email Architecture](docs/EMAIL-ARCHITECTURE.md)** - Multi-account email channel and ingestion
- **[Microsoft Graph Auth](docs/MICROSOFT-AUTH.md)** - Entra registration and sign-in
- **[Todoist Task Sync](docs/SETUP-TODOIST.md)** - Personal token setup and sync
- **[Sync & Push](docs/SYNC-PUSH.md)** - Incremental sync and Gmail Pub/Sub
- **[Security](SECURITY.md)** - Credential handling and plugin risks
- **[Contributing](CONTRIBUTING.md)** - Development workflow and pull requests
- **[Changelog](CHANGELOG.md)** - Release history
- **[Code of Conduct](CODE_OF_CONDUCT.md)** - Community standards
- **[MVP roadmap](plan/mvpplan.md)** - Current implementation status

## License

CoraCortex is licensed under the
[PolyForm Noncommercial License 1.0.0](LICENSE).


