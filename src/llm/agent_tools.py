"""Built-in agent tools: schema definitions, handlers, and resolution.

Design rationale
-----------------
The full toolset may eventually grow to 30-40 tools.  At call time only
1-5 tools are needed, so we keep a **registry** of *all* available tools
and a :func:`resolve_agent_tools` function that picks only the requested
subset.  This avoids cluttering the LLM context with unnecessary schemas.

Each tool is defined as an :class:`AgentTool` bundle:

1. **schema** — an OpenAI-compatible ``tools`` entry (JSON Schema params).
2. **handler** — a callable ``(args: dict) -> dict`` that executes the tool.

To add a new tool later, just append another ``AgentTool`` to the
``_REGISTRY`` list.  No other wiring is needed — ``resolve_agent_tools``
picks it up automatically when its name appears in ``requested_tools``.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# AgentTool definition
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AgentTool:
    """A single tool: OpenAI schema + handler."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    handler: Callable[[dict[str, Any]], dict[str, Any]] | None = None

    def to_openai_tool(self) -> dict[str, Any]:
        """Return the OpenAI ``tools`` entry."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# ---------------------------------------------------------------------------
# Built-in tool definitions
# ---------------------------------------------------------------------------

def _handle_read_file(args: dict[str, Any]) -> dict[str, Any]:
    """Read file contents (text, code, logs)."""
    file_path = args.get("file_path", "")
    encoding = args.get("encoding", "utf-8")

    if not file_path:
        return {"error": "file_path is required"}

    path = Path(file_path)
    if not path.exists():
        return {"error": f"File not found: {file_path}"}
    if not path.is_file():
        return {"error": f"Not a file: {file_path}"}

    try:
        content = path.read_text(encoding=encoding)
        return {"content": content}
    except UnicodeDecodeError:
        return {"error": f"Cannot read {file_path} with encoding {encoding}"}
    except Exception as exc:
        return {"error": f"Failed to read {file_path}: {exc}"}


def _handle_write_file(args: dict[str, Any]) -> dict[str, Any]:
    """Create or overwrite text files."""
    file_path = args.get("file_path", "")
    content = args.get("content", "")

    if not file_path:
        return {"error": "file_path is required"}

    path = Path(file_path)

    try:
        # Ensure parent directory exists
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return {"success": True, "bytes_written": len(content.encode("utf-8"))}
    except Exception as exc:
        return {"error": f"Failed to write {file_path}: {exc}"}


# ---------------------------------------------------------------------------
# Registry — add new tools here
# ---------------------------------------------------------------------------

_TOOL_DEFS: list[AgentTool] = [
    AgentTool(
        name="read_file",
        description="Read file contents (text, code, logs)",
        parameters={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Absolute or relative path to the file",
                },
                "encoding": {
                    "type": "string",
                    "description": "Text encoding (default: utf-8)",
                    "default": "utf-8",
                },
            },
            "required": ["file_path"],
        },
        handler=_handle_read_file,
    ),
    AgentTool(
        name="write_file",
        description="Create or overwrite text files",
        parameters={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Absolute or relative path to the file",
                },
                "content": {
                    "type": "string",
                    "description": "Text content to write",
                },
            },
            "required": ["file_path", "content"],
        },
        handler=_handle_write_file,
    ),
]

# Fast lookup: name → AgentTool
_REGISTRY: dict[str, AgentTool] = {t.name: t for t in _TOOL_DEFS}


# ---------------------------------------------------------------------------
# Generic disallowed filter (reusable across plugin → model → request)
# ---------------------------------------------------------------------------

def filter_disallowed(
    requested: list[str] | None,
    disallowed: list[str] | None,
) -> list[str]:
    """Remove disallowed tools from a requested list.

    This is a **pure, stateless** function designed to be called at
    multiple levels of a cascading filter pipeline:

    1. **Plugin level** — a plugin's config may forbid certain tools.
    2. **Model level** — ``models.analysis.tools.disallowed`` in YAML.
    3. **Request level** — caller-specific restrictions.

    Each level passes its own ``disallowed`` list.  The levels are
    chained: ``plugin_result = filter_disallowed(request, plugin_dis)`` then
    ``model_result = filter_disallowed(plugin_result, model_dis)``.

    Unknown names in ``disallowed`` are silently ignored (no error).

    Parameters
    ----------
    requested:
        Tool names the caller wants.  ``None`` → treated as ``[]``.
    disallowed:
        Tool names to strip out.  ``None`` → treated as ``[]``.

    Returns
    -------
    A new list with disallowed names removed, preserving original order.
    Duplicate removals are logged once.
    """
    if not requested:
        return []
    if not disallowed:
        return list(requested)

    disallowed_set = set(disallowed)
    allowed: list[str] = []
    removed: list[str] = []
    for name in requested:
        if name in disallowed_set:
            removed.append(name)
        else:
            allowed.append(name)

    if removed:
        logger.debug(
            "[agent_tools] Filtered disallowed tools: %s", removed
        )

    return allowed


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def resolve_agent_tools(
    requested_tools: list[str] | None,
    *,
    caps_tools: bool = True,
    caps_disallowed: tuple[str, ...] = (),
) -> tuple[list[dict[str, Any]], dict[str, Callable[[dict[str, Any]], dict[str, Any]]]]:
    """Resolve requested tool names into OpenAI schemas + handlers.

    Parameters
    ----------
    requested_tools:
        Tool names the caller wants (e.g. ``["read_file"]``).
        ``None`` or empty → no tools returned.
    caps_tools:
        Whether the model supports tool-calling at all (from capabilities).
        If ``False``, returns empty regardless of request.
    caps_disallowed:
        Tool names the model config explicitly forbids.

    Returns
    -------
    ``(schemas, handlers)`` where *schemas* is a list of OpenAI tool dicts
    and *handlers* is a ``{name: callable}`` mapping.

    Unknown tool names are logged as warnings and silently skipped so the
    call can still proceed.
    """
    if not requested_tools or not caps_tools:
        return [], {}

    # Apply model-level disallowed filter
    allowed = filter_disallowed(requested_tools, list(caps_disallowed))
    if not allowed:
        return [], {}

    schemas: list[dict[str, Any]] = []
    handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}

    for name in allowed:
        tool = _REGISTRY.get(name)
        if tool is None:
            logger.warning(
                "[agent_tools] Unknown tool %r requested — skipping", name
            )
            continue
        schemas.append(tool.to_openai_tool())
        if tool.handler is not None:
            handlers[name] = tool.handler

    return schemas, handlers


def list_available_tools() -> list[str]:
    """Return names of all registered tools (for discovery/debugging)."""
    return list(_REGISTRY.keys())
