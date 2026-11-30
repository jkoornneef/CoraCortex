# Contributing to CoraCortex

Thanks for helping build the digital brain! 🧠
CoraCortex is a plugin-first AI framework, so contributions come in several flavors: core framework improvements, new plugins, integrations, and documentation. This guide covers all of them.

We welcome contributions from the community! To contribute, please follow these guidelines:

## Reporting Issues

- Use the issue tracker to report bugs or request features.
- Provide a clear and descriptive title and detailed description.
- Include steps to reproduce the issue, if applicable.

## Submitting Pull Requests

- Fork the repository and create a new branch for your feature or bugfix.
- Ensure your code follows the existing style and conventions.
- Write tests for new features and ensure all existing tests pass.
- Submit a pull request with a clear description of your changes.

## Code of Conduct

Be respectful, inclusive, and constructive. We're building a privacy-first tool for everyone.


## Types of Contributions

### 🐛 Bug Reports
* Use the bug template
* Include: Python version, your LLM backend, reproduction steps
* Specify which plugin/category is affected (Retrieval, Execution, Formatting, Orchestration)
* Attach logs if possible

### ✨ Feature Requests
Discuss new plugins or framework features
Explain the use case (document type, automation, etc.)
Consider: Does this fit plugin-first architecture? Could it be a plugin instead of core?

### 🔌 New Plugins
This is the main contribution path! See our Plugin Development Guide.

Plugin Categories:
* Retrieval – Index/parse sources (Obsidian, OneNote, PDFs, etc.)
* Execution – Act on parsed intent (API calls, scripts, home automation)
* Formatting – Transform outputs for readability
* Orchestration – LLM backends, intent parsing, query routing

#### Before building:

* Open an issue describing your plugin
* Confirm it doesn't duplicate existing plugins
* Check what category it fits (or if it spans multiple)
* Your plugin should:
  * Inherit from the appropriate runtime base class:
    `DocumentPlugin`, `SkillPlugin`, or `OrchestratorPlugin`. See the
    [Plugin Guide](docs/PLUGIN-GUIDE.md) for registration and configuration.
  * Include docstrings (Google style)
  * Have unit tests (pytest)
  * Include a
    ``` README.md ```
    explaining config/usage
  * Be deterministic (no surprising LLM-driven behavior)
  * Work with any LLM backend


Example plugin structure:

```plaintext
plugins/my_plugin/
├── __init__.py
├── plugin.py          # Main logic
├── tests/
│   └── test_plugin.py
├── README.md
└── requirements.txt   # If needed
```

### 📚 Documentation
Typos, clarity improvements, new guides welcome
If adding a plugin, include a usage example
Docs should explain the why behind plugin-first design

### 🧪 Tests & Performance
Bug fix? Add a regression test
New feature? Add tests before the PR
Run:
```bash
pytest --cov=cora
```
to check coverage
Performance regressions in core framework need benchmarks

## Development Workflow
Branch Naming
```
feature/plugin-name      # New plugin
fix/issue-number         # Bug fix
docs/what-changed        # Documentation
refactor/what-improved   # Refactoring
```
Commits
Keep commits focused (one feature/fix per commit)
Write clear messages:
``` 
[plugin] Add Obsidian vault indexing

- Parses markdown frontmatter
- Caches vault structure
- Fixes #42
``` 

Tests: Aim for >80% coverage on new code

## Pull Request Process
Create a focused PR – One feature/plugin per PR
Link issues – Reference what you're fixing/implementing
Describe the change:
* What does it do?
* Why plugin-first? (if applicable)
* How to test it?
Self-review – Run tests, check docs, verify it works with different LLM backends
Respond to feedback – We'll iterate together

### What we're looking for:

Deterministic behavior (LLM doesn't make execution decisions)
Local-first design (no unnecessary external calls)
Privacy-respecting (data stays local by default)
Backward compatibility (doesn't break existing plugins)


# Testing
```
# Run all tests
pytest

# Run specific test file
pytest plugins/my_plugin/tests/test_plugin.py

# Coverage report
pytest --cov=cora --cov-report=html

# Integration test (with real LLM backend)
pytest -m integration
```

### Known-skipped tests

`test_microsoft_tasks_sync.py` and `test_scope_and_routing.py` are **skipped
during a broad run**. They leak module-level state into each other, so which
assertions fail depends only on collection order — the same two files give
`62 passed` in one order and `1 failed, 61 passed` in the other. A full run is
therefore `1660 passed, 62 skipped, 0 failures`.

Run them on their own (note the order — this one first):
```
pytest tests/test_microsoft_tasks_sync.py tests/test_scope_and_routing.py
```
Or force them into a full run:
```
CORA_RUN_POLLUTED=1 pytest tests          # PowerShell: $env:CORA_RUN_POLLUTED="1"
```

The real fix is a reset fixture for the shared store; it is not written yet.

> If `OLLAMA_MODEL` is set in your environment,
> `test_provider_config.py::test_builtin_provider_still_works` will fail.
> Clear it first: `Remove-Item Env:\OLLAMA_MODEL` (PowerShell) or
> `unset OLLAMA_MODEL` (bash).

##Questions?
* Plugin help? → Check Plugin Development Guide or open a Discussion
* Architecture unclear? → Read Design Doc or ask in an Issue
* Feature idea? → Start a Discussion before opening a PR
* Security issue? → Use [private vulnerability reporting](https://github.com/jkoornneef/CoraCortex/security/advisories/new) (don't open a public issue)

## Recognition
* Plugins: Add your name/GitHub to the plugin README
* Core contributions: We'll mention you in release notes
* Regular contributors: Add yourself to CONTRIBUTORS.md
* Happy building! Your plugin could power the next user's digital brain. 🚀




