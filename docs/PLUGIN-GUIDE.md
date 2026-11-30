# Plugin Development Guide

CoraCortex has **four plugin families**, each with its own base class,
registry, and config file:

| # | Family | Base class | Registry | Config |
|---|---|---|---|---|
| 1 | **File converters** — content-type → handler | *(none; callables)* | `ConversionRegistry` | *(registered in code)* |
| 2 | **Ingestion plugins** — sources → RAG | `DocumentPlugin` | `PluginRegistry` | `config/ingestion_plugins.json` |
| 3 | **Orchestrator plugins** — long-running workflows | `OrchestratorPlugin` | `OrchestratorRegistry` via **PluginHost** | `config/<name>.yaml` (legacy: `orchestrator_plugins.json`) |
| 4 | **Capability plugins** — code-backed LLM tools | `SkillPlugin` | `SkillRegistry` via **PluginHost** | `config/<name>.yaml` (legacy: `capabilities_plugins.yaml`) |

This guide covers families 2, 3, and 4 — the ones you extend by
subclassing an ABC. Family 1 registers plain callables at startup.
Family 3 phase-machine design is in
[`ORCHESTRATOR-DESIGN.md`](ORCHESTRATOR-DESIGN.md); research notes for the
generic host are in `plan/generic_plugin_interface.md`.
The shared lifecycle and SkillPlugin step ledger is documented in
[`WORKFLOW-ENGINE.md`](WORKFLOW-ENGINE.md).

> **"Skill" is overloaded here.** A `SkillPlugin` (family 4) is Python code
> with a tool schema. A **SKILL.md** document is a Markdown prompt with no
> code — user-authored, Copilot/Claude compatible, discovered via the
> `skill_docs:` block in `config/app.yaml`. They are different extension
> points and are configured in different files. SKILL.md does **not** use
> the plugin host — it stays on `SkillLibrary.discover`.

### Design philosophy (families 3 and 4)

**Code-first, LLM second.**

| Family | LLM role | Plugin role |
|---|---|---|
| **Orchestrator** | **Assist** only after the user or UI has selected the Expert (extract entities, draft within source facts) | **Direct and control** — selection, state machine, next question, side effects |
| **SkillPlugin** | **First** — the LLM decides to call the tool | **Assist / enhance** (math, time, conversion, weather) |

Soft-coding here means *how plugins are found, configured, and registered*,
not how they decide or execute.

#### Rules for any new plugin or orchestrator (agents: read this)

1. **Code owns the facts and the structure.** Routes, stops, times, prices,
   schedules, and anything else that can be computed or looked up are produced
   by code. The LLM supports (extraction, phrasing); it does not author data.
2. **If an LLM writes prose from specific facts, treat hallucination as a
   known risk.** In the road-trip plugin the LLM injected extra stops and
   non-existent attractions, and kept adding, removing, and reordering stops.
   Most of the time the model is fine, but you cannot tell from the reader's
   side. Choose one of:
   - **Render in code** (what road-trip does now: the route and reply are
     fully code-written and returned verbatim). Best when the output is mostly
     structured facts.
   - **LLM prose plus a verification round-trip** when natural wording is worth
     keeping. Make a second, separate LLM call with a minimal prompt: no tools,
     no history, no extra context, a fresh conversation. Give it only the
     source facts and the written output, and ask: *"Given this input and this
     output, is anything in the output absent from the input, misrepresented,
     or out of place?"* On a "yes", fall back to the code-rendered text or
     regenerate. Add this check when you observe hallucination; you do not
     need it on every call.
3. **Never feed a code-rendered answer back to the LLM as "evidence" to
   rephrase.** See `_VERBATIM_REPLY_SKILLS` in `src/main.py`.

History: `notes/vacation_planner_overview.md` (code-first fixes) and the
road-trip comments in the planner code.

## Quick Reference

| | Document Plugin | Skill Plugin | Orchestrator Plugin |
|---|---|---|---|
| **Base class** | `DocumentPlugin` | `SkillPlugin` | `OrchestratorPlugin` |
| **Purpose** | Ingest files → RAG corpus | LLM-invoked actions | Multi-phase workflows |
| **Registry** | `PluginRegistry` | `SkillRegistry` (via PluginHost) | `OrchestratorRegistry` (via PluginHost) |
| **Config file** | `config/ingestion_plugins.json` | `config/<name>.yaml` | `config/<name>.yaml` |
| **Launch path** | `PluginRegistry` | `src/plugins/builtins.py` factory | same |
| **Carries tool policy** | ✅ Yes | ❌ No | ❌ No |
| **Calls LLM directly** | Rarely (photo plugin only) | Rarely (composite planners) | Yes — as a tool under its own control |

### Plugin host (families 3 and 4)

Launch registration is no longer hand-wired in `main.py`:

| Piece | Module |
|---|---|
| Config contract + host | `src/plugins/host.py` — `PluginConfig` (`is_enabled` + settings), `PluginDeps`, `PluginHost` |
| Built-in factories | `src/plugins/builtins.py` — append `(name, factory)` to `CAPABILITY_FACTORIES` or `ORCHESTRATOR_FACTORIES` |
| Startup loop | `src/main.py` builds `PluginDeps` and iterates those lists |

**Config resolution order** (per plugin name):

1. `config/<name>.yaml` (or `.yml` / `.json`) — preferred, dedicated file  
2. Legacy multi-plugin file entry  
   - orchestrators → `config/orchestrator_plugins.json[name]`  
   - capabilities → `config/capabilities_plugins.yaml` → `capabilities_plugins[name]`  
3. Defaults (`enabled: true`)

Samples ship as `config/<name>.yaml.sample`. Copy to `<name>.yaml` and edit.
A missing or malformed file degrades to defaults; the app must still boot.

`enabled: false` → the plugin is **never registered** (absent from capability
tool schemas and absent from the Experts switcher for orchestrators). A
factory exception is logged and skipped.

---

## Document Plugins

Document plugins discover files from a source, parse them into a
standardised `PluginDocument` format, and feed them into the RAG
ingestion pipeline.

### Creating a Document Plugin

```python
# src/plugins/my_source/plugin.py

from pathlib import Path
from typing import Generator
from src.plugins.base import DocumentPlugin, PluginDocument
from src.plugins.tool_policy import PluginToolPolicy


class MySourcePlugin(DocumentPlugin):
    """Ingest documents from my custom source."""

    name = "my_source"
    version = "1.0.0"
    description = "Custom source ingestion"

    def __init__(self, config: dict, tool_policy: PluginToolPolicy | None = None):
        super().__init__(config, tool_policy=tool_policy)
        self.root_path = Path(config.get("root_path", "."))

    def validate_config(self) -> bool:
        return self.root_path.exists()

    def discover_documents(self) -> Generator[Path, None, None]:
        """Yield file paths to ingest."""
        for f in self.root_path.rglob("*.md"):
            yield f

    def load_document(self, file_path: Path) -> PluginDocument:
        """Parse a single file into a PluginDocument."""
        content = file_path.read_text(encoding="utf-8")
        return PluginDocument(
            file_path=file_path,
            content=content,
            source_type=self.name,
            plugin_metadata={"custom_field": "value"},
            file_name=file_path.name,
            file_size_bytes=file_path.stat().st_size,
        )
```

### Registering a Document Plugin

1. Add the class to `BUILT_IN_PLUGINS` in `src/plugins/registry.py`:

```python
from src.plugins.my_source.plugin import MySourcePlugin

BUILT_IN_PLUGINS = {
    # ... existing plugins ...
    "my_source": MySourcePlugin,
}
```

2. Add a config entry in `config/ingestion_plugins.json`:

```json
{
    "my_source": {
        "plugin_type": "my_source",
        "enabled": true,
        "config": {
            "root_path": "/path/to/documents"
        },
        "tools": {
            "enabled": true,
            "disallowed": ["write_file"]
        },
        "model_requirements": {
            "vision": false,
            "tools": false
        }
    }
}
```

### Tool Policy for Document Plugins

Document plugins that call the LLM (like the photo plugin's vision
descriptions) must respect their `PluginToolPolicy`:

```python
def _generate_description(self, file_path: Path) -> str | None:
    """Generate a description using the LLM."""
    policy = self.tool_policy

    # Check if vision is allowed
    if not policy.model_vision:
        return None

    # Build a permission request from the policy
    request = policy.to_permission_request(
        model_category="vision",
        requested_tools=["read_file"],
    )

    # The policy's disallowed / requested_tools ride ON the request, so
    # llm_call is the single point where they are enforced.
    from src.llm.llm_call import llm_call
    response, _ = llm_call(
        request,
        prompt=f"Describe this file: {file_path}",
        model_router=self._model_router,
        capability_resolver=self._resolver,
    )
    return response
```

**Never create `ChatAgent` directly** — it bypasses the resource lock
and tool policy. Always build a request from `policy.to_permission_request`
and pass it to `llm_call()` (or use `RoutedModel` directly when you
genuinely need no policy at all).

---

## Skill Plugins

Skill plugins expose OpenAI-compatible function schemas so the LLM can
invoke them during response synthesis. The orchestrator handles all LLM
calls — skills only define what they can do and execute actions when
called.

### Creating a Skill Plugin

```python
# src/plugins/skills/my_skill.py

from typing import Any
from src.plugins.skills.base import SkillPlugin
from src.core.contracts import SkillSchema, SkillCapability, Evidence


class MySkill(SkillPlugin):
    """Example skill that does something useful."""

    @property
    def name(self) -> str:
        return "my_skill"

    @property
    def description(self) -> str:
        return "Perform useful actions for the user"

    def get_tool_schema(self) -> SkillSchema:
        """Define the OpenAI function schema."""
        return SkillSchema(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "create", "search"],
                        "description": "Action to perform",
                    },
                    "query": {
                        "type": "string",
                        "description": "Search query (for search action)",
                    },
                },
                "required": ["action"],
            },
        )

    def execute(self, **kwargs: Any) -> dict[str, Any]:
        """Execute a skill action."""
        action = kwargs.get("action", "")

        if action == "list":
            return {"items": ["item1", "item2"], "count": 2}
        elif action == "search":
            query = kwargs.get("query", "")
            return {"results": [], "query": query}
        else:
            return {"error": f"Unknown action: {action}"}

    def get_context(self, query: str) -> list[Evidence] | None:
        """Optional: provide read-only evidence for questions."""
        # Return context relevant to the query
        return None

    def get_capabilities(self) -> SkillCapability:
        """Optional: metadata for the action classifier."""
        return SkillCapability(
            skill_name=self.name,
            provides_context=True,
            has_side_effects=True,
            context_description="Custom data from my source",
        )
```

### Registering a Skill Plugin

Do **not** edit `main.py`. Write a factory and add one line to the
built-in list:

```python
# src/plugins/builtins.py (or your plugin module, imported from there)

from src.plugins.host import PluginConfig, PluginDeps


def create_my_skill(deps: PluginDeps, cfg: PluginConfig) -> MySkill | None:
    # cfg.settings is the raw mapping from config/my_skill.yaml
    # (or the legacy capabilities_plugins block).  Extended keys stay
    # private to this factory / the skill object.
    if not cfg.is_enabled:  # host already gates on this; keep as belt-and-braces
        return None
    store = deps.calendar_store  # shared services from PluginDeps
    return MySkill(store=store, options=cfg.as_dict())
```

Append to `CAPABILITY_FACTORIES` in `src/plugins/builtins.py`:

```python
CAPABILITY_FACTORIES = [
    # ...
    ("my_skill", create_my_skill),
]
```

Optional enable gate / settings file — `config/my_skill.yaml.sample`:

```yaml
enabled: true
# plugin-private keys…
```

Copy to `config/my_skill.yaml`, re-launch. The host injects
`deps.model_router` into any skill that exposes `set_model_router`.

### Skill Plugin Rules

1. **Skills execute deterministically (plugin-first).** The classifier
   routes to the right skill, and the code executes it directly — the
   LLM does NOT make tool calls. For Tier 1 skills, the classifier
   extracts parameters. For Tier 2 skills, `execute_from_query()` uses
   a lightweight LLM call to extract parameters internally.

2. **`execute_from_query()` is the Tier 2 entry point.** Override it
   for custom parameter extraction (e.g., calendar needs today's date
   to resolve "tomorrow"). The base class provides a generic fallback.

3. **`execute(**kwargs)` is the core action method.** Always implement
   this — it receives structured parameters and returns a JSON-serialisable
   dict.

4. **Skills do NOT carry tool policies.** The orchestrator controls which
   skill schemas are sent to the LLM via the `ActionClassifier`.

5. **`get_context()` is optional.** If implemented, it provides read-only
   evidence that the LLM can cite. The `ActionClassifier` decides when
   to call it.

6. **Skills should be idempotent where possible.** The system may retry
   on failure.

---

## LLM Calling Rules for Plugins

### Rule 1: Always Use the Model Router

```python
# ❌ WRONG — bypasses resource lock and tool policy
from src.llm.llmrequest import ChatAgent
agent = ChatAgent(provider="ollama", model="llava")
response, _ = agent.run(prompt)

# ✅ CORRECT — goes through RoutedModel (auto lock + routing)
from src.llm.llm_call import llm_call, LLMPermissionRequest
request = LLMPermissionRequest(model_category="vision", vision=True)
response, _ = llm_call(
    request,
    prompt=prompt,
    model_router=router,
    capability_resolver=resolver,
)
```

### Rule 2: Plugins Must Build Their Request From the Policy

```python
# ❌ WRONG — invents its own request, so the plugin's tools.disallowed
#             is never consulted
from src.llm.llm_call import llm_call
llm_call(LLMPermissionRequest(model_category="analysis", ...), ...)

# ✅ CORRECT — the policy's disallowed / requested_tools are carried ON
#             the request, and llm_call is where they are enforced
from src.llm.llm_call import llm_call
request = self.tool_policy.to_permission_request(
    model_category="analysis",
    requested_tools=["read_file"],
)
llm_call(
    request,
    prompt=prompt,
    model_router=router,
    capability_resolver=resolver,
)
```

There is no separate plugin entry point: **the request is the policy.**
Previously there was a `plugin_llm_call()` wrapper that read the policy,
logged it, and then delegated without enforcing anything — so it looked
like the enforcement point while doing nothing. `llm_call()` is now the
only LLM entry point, and the policy travels on the request.

### Rule 3: Acquire the Resource Lock for Long Operations

```python
# If you must call ChatAgent directly (not recommended),
# you MUST manage the resource lock manually:

lock = self._resource_lock
if lock is not None and lock.config.enabled:
    if not lock.acquire(task_id=f"my_plugin:{item_id}", timeout=300):
        return None  # Timed out
    try:
        return self._do_llm_call(prompt)
    finally:
        lock.release(task_id=f"my_plugin:{item_id}")
else:
    return self._do_llm_call(prompt)
```

### Rule 4: Request Only the Tools You Need

```python
# ❌ WRONG — requesting tools the plugin doesn't need
request = policy.to_permission_request(
    model_category="analysis",
    requested_tools=["read_file", "write_file", "run_command", "clipboard"],
)

# ✅ CORRECT — minimal tool set
request = policy.to_permission_request(
    model_category="analysis",
    requested_tools=["read_file"],  # only what's needed
)
```

---

## Tool Permission Configuration

### ingestion_plugins.json Format

```json
{
    "my_plugin": {
        "plugin_type": "my_type",
        "enabled": true,
        "config": { ... },
        "tools": {
            "enabled": true,
            "disallowed": ["write_file", "run_command"],
            "allowed": ["read_file", "list_directory"]
        },
        "model_requirements": {
            "vision": false,
            "tools": true,
            "audio": false,
            "tts": false
        }
    }
}
```

### Field Reference

| Field | Default | Description |
|-------|---------|-------------|
| `tools.enabled` | `true` | Master kill switch. `false` = no tools at all |
| `tools.disallowed` | `[]` | Tool names to strip out |
| `tools.allowed` | `null` | Whitelist (placebo — all tools allowed by default) |
| `model_requirements.vision` | `false` | Plugin needs a vision-capable model |
| `model_requirements.tools` | `true` | Plugin needs tool-calling capability |
| `model_requirements.audio` | `false` | Plugin needs audio capability |
| `model_requirements.tts` | `false` | Plugin needs text-to-speech |

### Cascading Filter Pipeline

```
Level 1: Plugin code requests tools
Level 2: Plugin tools.disallowed          ← PluginToolPolicy.filter_tools()
Level 3: Plugin tools.enabled             ← PluginToolPolicy.filter_tools()
Level 4: Model YAML tools.disallowed      ← llm_call()
Level 5: Model YAML tools.enabled         ← llm_call()
Level 6: Model capabilities.tools         ← llm_call()
```

If any level blocks a tool, it doesn't reach the LLM. The earliest
blocking level wins — no further checks needed.

---

## Testing Plugins

### Document Plugin Tests

```python
def test_my_plugin_discover(tmp_path):
    (tmp_path / "test.md").write_text("# Hello")
    plugin = MySourcePlugin({"root_path": str(tmp_path)})
    docs = list(plugin.discover_documents())
    assert len(docs) == 1

def test_my_plugin_load(tmp_path):
    (tmp_path / "test.md").write_text("# Hello")
    plugin = MySourcePlugin({"root_path": str(tmp_path)})
    doc = plugin.load_document(tmp_path / "test.md")
    assert doc.content == "# Hello"
    assert doc.source_type == "my_source"
```

### Skill Plugin Tests

```python
def test_my_skill_execute():
    skill = MySkill()
    result = skill.execute(action="list")
    assert result["count"] == 2

def test_my_skill_schema():
    skill = MySkill()
    schema = skill.get_tool_schema()
    assert schema.name == "my_skill"
    openai = schema.to_openai_tool()
    assert openai["type"] == "function"
```

### Tool Policy Tests

```python
from src.plugins.tool_policy import PluginToolPolicy

def test_disallowed_tools():
    policy = PluginToolPolicy(tools_disallowed=["write_file"])
    result = policy.filter_tools(["read_file", "write_file"])
    assert result == ["read_file"]

def test_kill_switch():
    policy = PluginToolPolicy(tools_enabled=False)
    result = policy.filter_tools(["read_file"])
    assert result == []
```

---

## Orchestrator Plugins

Orchestrators are long-running, multi-phase workflows. When active they
**own the turn**: the LLM only recognized the domain (via description)
and assists with extraction; the plugin drives the phase machine.

See [`ORCHESTRATOR-DESIGN.md`](ORCHESTRATOR-DESIGN.md) for the state
machine and pipeline intercept. Registration follows the same host path
as SkillPlugins.

### Expert Workspace Rendering

Orchestrators may optionally expose a plugin-owned workspace in the Experts
tab by overriding `get_workspace()`, `refresh_workspace()`, and
`handle_workspace_action()` on `OrchestratorPlugin`.

- `get_workspace()` returns an `ExpertWorkspace` containing typed
  `ExpertSurface` descriptors.
- `refresh_workspace()` returns values keyed by surface ID plus any
  plugin-specific data needed by the existing host controls.
- `handle_workspace_action()` receives an action ID and payload, keeping
  plugin state changes out of `main.py`.

The host must not branch on plugin names. It discovers availability through
`get_workspace()` and routes refresh/action calls through the active
orchestrator instance.

### Registering an Orchestrator Plugin

1. Implement `OrchestratorPlugin` (`src/plugins/orchestrators/base.py`).
2. Write a factory in `src/plugins/builtins.py`:

```python
def create_my_workflow(deps: PluginDeps, cfg: PluginConfig) -> MyOrchestrator | None:
    from src.plugins.orchestrators.config import VacationConfig  # or your typed config
    typed = MyConfig.from_dict(cfg.as_dict())
    if not typed.enabled:
        return None
    store = deps.extras.get("my_store") or MyStore(Path(deps.app.data_root) / "my.db")
    return MyOrchestrator(store=store, config=typed)
```

3. Append `("my_workflow", create_my_workflow)` to `ORCHESTRATOR_FACTORIES`.
4. Ship `config/my_workflow.yaml.sample` with `enabled: true` and any keys
   the factory understands.
5. Re-launch. The orchestrator appears in the Experts switcher through
   `OrchestratorRegistry.list_all()`; no classifier or `main.py` registration
   change is needed.

`config/my_workflow.yaml`:

```yaml
enabled: true
# orchestrator-private settings…
```

Legacy fallback: the same keys under `orchestrator_plugins.json` still
work until you move to a dedicated file.

---

## Plugin Checklist

Before submitting a new plugin:

- [ ] Implements the correct ABC (`DocumentPlugin`, `SkillPlugin`, or `OrchestratorPlugin`)
- [ ] Has `name`, `description`, and (DocumentPlugin) `version` attributes
- [ ] `execute()` returns a JSON-serialisable dict (SkillPlugin)
- [ ] LLM calls go through `llm_call()` with a request built from `tool_policy.to_permission_request()` (when the plugin calls the LLM)
- [ ] Long-running LLM operations acquire the resource lock
- [ ] Ingestion only: `ingestion_plugins.json` entry has appropriate `tools` and `model_requirements`
- [ ] Skill/Orchestrator only: factory in `builtins.py` + one line in `CAPABILITY_FACTORIES` or `ORCHESTRATOR_FACTORIES`
- [ ] Skill/Orchestrator only: `config/<name>.yaml.sample` documents `enabled` and private keys
- [ ] Only requests the tools it actually needs
- [ ] Has tests for core functionality
- [ ] Does not hardcode personal paths or credentials
