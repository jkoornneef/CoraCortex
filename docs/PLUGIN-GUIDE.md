# Plugin Development Guide

CoraCortex has **four plugin families**, each with its own base class,
registry, and config file:

| # | Family | Base class | Registry | Config |
|---|---|---|---|---|
| 1 | **File converters** — content-type → handler | *(none; callables)* | `ConversionRegistry` | *(registered in code)* |
| 2 | **Ingestion plugins** — sources → RAG | `DocumentPlugin` | `PluginRegistry` | `config/ingestion_plugins.json` |
| 3 | **Orchestrator plugins** — long-running workflows | `OrchestratorPlugin` | `OrchestratorRegistry` | `config/orchestrator_plugins.json` |
| 4 | **Capability plugins** — code-backed LLM tools | `SkillPlugin` | `SkillRegistry` | `config/capabilities_plugins.yaml` |

This guide covers families 2 and 4 in depth — the two you extend by
subclassing an ABC. Family 1 registers plain callables at startup; family 3
is covered in [`ORCHESTRATOR-DESIGN.md`](ORCHESTRATOR-DESIGN.md).

> **"Skill" is overloaded here.** A `SkillPlugin` (family 4) is Python code
> with a tool schema. A **SKILL.md** document is a Markdown prompt with no
> code — user-authored, Copilot/Claude compatible, discovered via the
> `skill_docs:` block in `config/app.yaml`. They are different extension
> points and are configured in different files.

## Quick Reference

| | Document Plugin | Skill Plugin |
|---|---|---|
| **Base class** | `DocumentPlugin` | `SkillPlugin` |
| **Purpose** | Ingest files → RAG corpus | LLM-invoked actions |
| **Registry** | `PluginRegistry` | `SkillRegistry` |
| **Config file** | `config/ingestion_plugins.json` | `config/capabilities_plugins.yaml` |
| **Carries tool policy** | ✅ Yes | ❌ No |
| **Calls LLM directly** | Rarely (photo plugin only) | Never — orchestrator calls LLM |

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

Wire it into `main.py` in the `PersonalAssistant.__init__()`:

```python
from src.plugins.skills.my_skill import MySkill

# In __init__:
self.my_skill = MySkill()
self.registry.register_skill("my_skill", self.my_skill)
```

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

## Plugin Checklist

Before submitting a new plugin:

- [ ] Implements the correct ABC (`DocumentPlugin` or `SkillPlugin`)
- [ ] Has `name`, `description`, and `version` attributes
- [ ] `execute()` returns a JSON-serialisable dict
- [ ] LLM calls go through `llm_call()` with a request built from `tool_policy.to_permission_request()`
- [ ] Long-running LLM operations acquire the resource lock
- [ ] `ingestion_plugins.json` entry has appropriate `tools` and `model_requirements`
- [ ] Only requests the tools it actually needs
- [ ] Has tests for core functionality
- [ ] Does not hardcode personal paths or credentials
