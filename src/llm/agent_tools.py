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
import platform
import re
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
# Core File/System Tools
# ---------------------------------------------------------------------------

def _handle_read_image(args: dict[str, Any]) -> dict[str, Any]:
    """Read image file and return base64-encoded data for vision processing."""
    import base64
    import mimetypes

    file_path = args.get("file_path", "")
    if not file_path:
        return {"error": "file_path is required"}

    path = Path(file_path)
    if not path.exists():
        return {"error": f"File not found: {file_path}"}
    if not path.is_file():
        return {"error": f"Not a file: {file_path}"}

    supported = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff"}
    if path.suffix.lower() not in supported:
        return {"error": f"Unsupported image format: {path.suffix}"}

    try:
        mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
        b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
        return {
            "content": f"data:{mime};base64,{b64}",
            "mime_type": mime,
            "file_path": str(path),
            "size_bytes": path.stat().st_size,
        }
    except Exception as exc:
        return {"error": f"Failed to read image {file_path}: {exc}"}


def _handle_list_directory(args: dict[str, Any]) -> dict[str, Any]:
    """List files and folders in a directory."""
    dir_path = args.get("path", "")
    recursive = args.get("recursive", False)

    if not dir_path:
        return {"error": "path is required"}

    path = Path(dir_path)
    if not path.exists():
        return {"error": f"Directory not found: {dir_path}"}
    if not path.is_dir():
        return {"error": f"Not a directory: {dir_path}"}

    try:
        entries = []
        if recursive:
            for item in sorted(path.rglob("*")):
                rel = item.relative_to(path)
                entries.append({
                    "path": str(rel),
                    "type": "directory" if item.is_dir() else "file",
                    "size": item.stat().st_size if item.is_file() else 0,
                })
                if len(entries) >= 500:
                    entries.append({"note": "Truncated at 500 entries"})
                    break
        else:
            for item in sorted(path.iterdir()):
                entries.append({
                    "path": item.name,
                    "type": "directory" if item.is_dir() else "file",
                    "size": item.stat().st_size if item.is_file() else 0,
                })
                if len(entries) >= 200:
                    entries.append({"note": "Truncated at 200 entries"})
                    break

        return {"directory": str(path), "count": len(entries), "entries": entries}
    except Exception as exc:
        return {"error": f"Failed to list directory {dir_path}: {exc}"}


def _handle_get_file_info(args: dict[str, Any]) -> dict[str, Any]:
    """Get metadata about a file (size, modified time, type)."""
    import time

    file_path = args.get("file_path", "")
    if not file_path:
        return {"error": "file_path is required"}

    path = Path(file_path)
    if not path.exists():
        return {"error": f"File not found: {file_path}"}

    try:
        stat = path.stat()
        return {
            "file_path": str(path),
            "name": path.name,
            "extension": path.suffix,
            "is_file": path.is_file(),
            "is_directory": path.is_dir(),
            "size_bytes": stat.st_size,
            "modified_at": time.strftime(
                "%Y-%m-%dT%H:%M:%S", time.localtime(stat.st_mtime)
            ),
            "created_at": time.strftime(
                "%Y-%m-%dT%H:%M:%S", time.localtime(stat.st_ctime)
            ),
        }
    except Exception as exc:
        return {"error": f"Failed to get info for {file_path}: {exc}"}


# ---------------------------------------------------------------------------
# Execution Tools
# ---------------------------------------------------------------------------

_DEFAULT_CMD_TIMEOUT = 30  # seconds
_MAX_CMD_OUTPUT = 50_000   # characters


def _handle_run_command(args: dict[str, Any]) -> dict[str, Any]:
    """Execute a shell command and return stdout/stderr/exit_code."""
    import subprocess
    import platform

    command = args.get("command", "")
    if not command:
        return {"error": "command is required"}

    timeout = min(args.get("timeout", _DEFAULT_CMD_TIMEOUT), 120)
    cwd = args.get("cwd") or None

    # Safety: block obviously dangerous commands
    dangerous = ["format", "mkfs", "rd /s", "rm -rf /", "del /s /q"]
    cmd_lower = command.lower().strip()
    for pattern in dangerous:
        if pattern in cmd_lower:
            return {"error": f"Blocked dangerous command pattern: {pattern}"}

    logger.info("[agent_tools] Running command: %s", command[:200])

    try:
        # Cross-platform: use shell=True for pipe/redirect support
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
        )
        stdout = result.stdout[:_MAX_CMD_OUTPUT]
        stderr = result.stderr[:_MAX_CMD_OUTPUT]
        return {
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": result.returncode,
            "success": result.returncode == 0,
        }
    except subprocess.TimeoutExpired:
        return {"error": f"Command timed out after {timeout}s"}
    except Exception as exc:
        return {"error": f"Failed to run command: {exc}"}


def _handle_run_python(args: dict[str, Any]) -> dict[str, Any]:
    """Execute a validated, arithmetic-only Python snippet in a subprocess.

    The snippet is checked by :func:`src.llm.safe_eval.validate_snippet`
    before anything is executed.  Only arithmetic, approved ``math`` /
    ``statistics`` calls, and plain control flow are permitted — imports of
    anything else, attribute access outside the approved modules, file
    access, ``eval``/``exec``, classes, and lambdas are rejected.

    This gate exists because the LLM may be acting on instructions found in
    ingested content (email, web pages, PDFs), so its output is untrusted.
    It is defence in depth, not a full sandbox: the child process still runs
    with the user's permissions, so keep the timeout short.
    """
    import subprocess
    import tempfile

    from src.llm.safe_eval import ExpressionError, validate_snippet

    code = args.get("code", "")
    if not code:
        return {"error": "code is required"}

    # Validate BEFORE writing or executing anything.
    try:
        validate_snippet(code)
    except ExpressionError as exc:
        logger.warning(
            "[agent_tools] Rejected Python snippet: %s", exc
        )
        return {"error": str(exc), "rejected": True}

    timeout = min(args.get("timeout", 30), 120)

    logger.info("[agent_tools] Running validated Python snippet (%d chars)", len(code))

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as f:
            f.write(code)
            tmp_path = f.name

        result = subprocess.run(
            [os.sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            # Do not inherit the environment; a validated snippet needs none
            # of it, and an empty env shrinks the blast radius further.
            env={"PATH": os.environ.get("PATH", ""),
                 "PYTHONIOENCODING": "utf-8"},
        )
        stdout = result.stdout[:_MAX_CMD_OUTPUT]
        stderr = result.stderr[:_MAX_CMD_OUTPUT]
        return {
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": result.returncode,
            "success": result.returncode == 0,
        }
    except subprocess.TimeoutExpired:
        return {"error": f"Python execution timed out after {timeout}s"}
    except Exception as exc:
        return {"error": f"Failed to run Python: {exc}"}
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Calculation
# ---------------------------------------------------------------------------

def _handle_calculate(args: dict[str, Any]) -> dict[str, Any]:
    """Evaluate an arithmetic expression string.

    Backs the ``calculator`` skill document.  Supports normal operator
    precedence (BEDMAS), ``**`` for powers, the ``math`` functions and the
    constants ``pi``/``e``/``tau``.

    Only the ``expression`` form is accepted.  The older
    ``operation``/``left``/``right`` shape is gone: nothing produced it any
    more once the skill document was rewritten to the expression-only
    wording, so accepting it only masked a malformed call.
    """
    from src.llm.safe_eval import ExpressionError, evaluate_expression

    expression = args.get("expression")
    if not expression:
        return {"error": "expression is required"}

    try:
        result = evaluate_expression(expression)
    except ExpressionError as exc:
        return {"error": str(exc)}

    # Return an int when the value is exactly integral, so 17*6 reads as 102
    # rather than 102.0.
    if isinstance(result, float) and result.is_integer() and abs(result) < 1e15:
        result = int(result)
    return {"result": result, "expression": expression}


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------

def _handle_get_current_time(args: dict[str, Any]) -> dict[str, Any]:
    """Return the current date and time in both local and UTC.

    The model has no clock of its own: its only sense of "now" is its
    training cutoff.  This reports the **machine's** local time (the
    authoritative zone — a user-reported timezone must never shift it)
    alongside an unambiguous UTC reference, so the model never has to
    convert between zones.

    Only ``timezone`` is accepted, and only as an IANA name used for
    *display*; it does not change what the system believes the time is.
    """
    from src.clock import now

    try:
        tz_name = str(args.get("timezone") or "UTC").strip() or "UTC"
    except Exception:  # noqa: BLE001 — defensive: args is model-supplied
        tz_name = "UTC"

    from src.llm.time_awareness import _tzinfo_for

    now_utc = now()
    local = now_utc.astimezone(_tzinfo_for(tz_name))
    return {
        "local": local.isoformat(timespec="seconds"),
        "local_readable": local.strftime("%A, %B %d, %Y %H:%M:%S"),
        "timezone": tz_name,
        "utc": now_utc.isoformat(timespec="seconds"),
        "weekday": f"{local:%A}",
        "date": f"{local:%Y-%m-%d}",
        "time": f"{local:%H:%M:%S}",
    }


# ---------------------------------------------------------------------------
# Unit conversion
# ---------------------------------------------------------------------------

def _handle_convert_units(args: dict[str, Any]) -> dict[str, Any]:
    """Convert a measurement between units.

    Backs unit questions the model would otherwise answer from memory —
    oven temperatures, imperial/metric masses, distances, volumes.  Uses
    pint's full registry rather than a lookup table, so offsets (degF) and
    compound units (km/h) are correct.
    """
    from src.llm.units import ConversionError, convert

    # Accept a couple of shapes the model plausibly produces.  The
    # documented form is value/from_unit/to_unit; the single-string form
    # ("450 degF to degC") is a common model habit and costs little to
    # support, but only via an explicit regex — never a loose split.
    value = args.get("value")
    from_unit = args.get("from_unit")
    to_unit = args.get("to_unit")

    if value is None and isinstance(args.get("conversion"), str):
        parsed = _parse_conversion_phrase(args["conversion"])
        if parsed is None:
            return {
                "error": (
                    "could not read that conversion — pass value, from_unit "
                    "and to_unit, or a phrase like '450 degF to degC'"
                )
            }
        value, from_unit, to_unit = parsed

    try:
        return convert(value, from_unit, to_unit)
    except ConversionError as exc:
        return {"error": str(exc)}


_CONVERSION_PHRASE = re.compile(
    r"^\s*(-?\d+(?:\.\d+)?)\s*"
    r"([A-Za-zµ°%][A-Za-z0-9_µ%]*(?:/[A-Za-zµ°][A-Za-z0-9_µ°]*)*)"
    r"\s+(?:to|in|->|→)\s+"
    r"([A-Za-zµ°%][A-Za-z0-9_µ%]*(?:/[A-Za-zµ°][A-Za-z0-9_µ°]*)*)"
    r"\s*$"
)


def _parse_conversion_phrase(phrase: str) -> tuple[float, str, str] | None:
    """Parse '450 degF to degC' into (450, 'degF', 'degC').

    Deliberately a strict regex rather than ``str.split``: splitting on
    whitespace mangles 'km/h' and 'deg F' into the wrong number of parts.
    """
    match = _CONVERSION_PHRASE.match(phrase)
    if not match:
        return None
    magnitude, src, dst = match.groups()
    return float(magnitude), src, dst


# ---------------------------------------------------------------------------
# Currency conversion
# ---------------------------------------------------------------------------

# Same reasoning as _CONVERSION_PHRASE above: a model often collapses a
# structured currency call into one string ("250 USD to GBP"), and
# str.split would mangle "USD/GBP" style input.
_CURRENCY_PHRASE = re.compile(
    r"^\s*(-?\d+(?:\.\d+)?)\s*"
    r"([A-Za-z]{3})\s*"
    r"(?:to|in|->|→)\s*"
    r"([A-Za-z]{3})\s*$"
)


def _handle_convert_currency(args: dict[str, Any]) -> dict[str, Any]:
    """Convert an amount between currencies.

    Backs the ``currency`` skill document.  Rates come from a free provider
    and are cached for hours — they are published reference rates, not
    real-time, and the result always reports its own age so the model can be
    honest about that.
    """
    from src.llm.currency import RateError, convert_currency

    amount = args.get("amount")
    from_currency = args.get("from_currency")
    to_currency = args.get("to_currency")

    # Accept the collapsed single-string form a model habitually produces.
    if amount is None and isinstance(args.get("conversion"), str):
        parsed = _CURRENCY_PHRASE.match(args["conversion"].strip())
        if parsed:
            magnitude, src, dst = parsed.groups()
            amount, from_currency, to_currency = (
                float(magnitude), src.upper(), dst.upper()
            )

    if amount is None:
        return {"error": "amount is required"}
    if not to_currency:
        return {"error": "to_currency is required"}

    try:
        return convert_currency(
            amount, to_currency, from_currency or None
        )
    except RateError as exc:
        return {"error": str(exc)}


# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------


def _handle_get_weather(args: dict[str, Any]) -> dict[str, Any]:
    """Fetch current conditions plus forecast for a location.

    Backs the ``weather`` skill document.  A single request yields current
    conditions, the next 48 hours, and a 7-day outlook; ``scope`` trims the
    result so a "right now" question does not drag 48 hourly rows into the
    model's context.
    """
    from src.llm.weather import WeatherError, get_forecast

    location = args.get("location")
    scope = args.get("scope") or "full"

    try:
        return get_forecast(location or None, scope=scope)
    except WeatherError as exc:
        return {"error": str(exc)}


# ---------------------------------------------------------------------------
# Information Tools
# ---------------------------------------------------------------------------

# Late-bound RAG search instance (set via register_rag_search())
_RAG_SEARCH = None
_WIKI_STORE = None
# Injected SkillLibrary for load_skill (see src.skills.library).
_SKILL_LIBRARY = None
# Injected per-skill memory store (see src.skills.memory).  Optional.
_SKILL_MEMORY_STORE = None


def register_rag_search(rag_search, wiki_store=None) -> None:
    """Inject the RAG search and optional wiki store for query_rag."""
    global _RAG_SEARCH, _WIKI_STORE
    _RAG_SEARCH = rag_search
    _WIKI_STORE = wiki_store


def set_skill_library(library) -> None:
    """Inject the SkillLibrary backing the ``load_skill`` tool.

    Uses late binding (like :func:`register_rag_search`) so ``agent_tools``
    does not import :mod:`src.skills` at module load, avoiding a cycle.
    """
    global _SKILL_LIBRARY
    _SKILL_LIBRARY = library


def get_skill_library():
    """Return the injected SkillLibrary, or ``None`` if not initialised."""
    return _SKILL_LIBRARY


def set_skill_memory_store(store) -> None:
    """Inject the per-skill memory store (see :mod:`src.skills.memory`).

    Late-bound for the same reason as :func:`set_skill_library`.  Optional:
    when unset, skills simply have no memory, which is a supported state —
    a stateless deployment should not have to configure a directory.
    """
    global _SKILL_MEMORY_STORE
    _SKILL_MEMORY_STORE = store


def get_skill_memory_store():
    """Return the injected skill memory store, or ``None``."""
    return _SKILL_MEMORY_STORE


def _handle_load_skill(args: dict[str, Any]) -> dict[str, Any]:
    """Load the full instructions for a listed skill by name."""
    name = args.get("name")
    if not isinstance(name, str) or not name:
        return {"error": "name must be a non-empty string"}
    if _SKILL_LIBRARY is None:
        return {"error": "Skill library not initialised — load_skill unavailable"}
    try:
        doc = _SKILL_LIBRARY.get(name)
    except KeyError as exc:
        return {"error": str(exc)}
    return {"name": doc.name, "instructions": doc.instructions}


def _handle_query_rag(args: dict[str, Any]) -> dict[str, Any]:
    """Query the RAG knowledge base for relevant documents."""
    query = args.get("query", "")
    if not query:
        return {"error": "query is required"}

    if _RAG_SEARCH is None:
        return {"error": "RAG search not initialised — query_rag unavailable"}

    num_results = min(args.get("num_results", 5), 20)

    try:
        if _WIKI_STORE is not None:
            bundle = _RAG_SEARCH.search_with_wiki(
                query, top_k=num_results, wiki_store=_WIKI_STORE
            )
            results = bundle.rag + bundle.wiki
        else:
            results = _RAG_SEARCH.search(query, top_k=num_results)

        return {
            "query": query,
            "count": len(results),
            "results": results[:num_results],
        }
    except Exception as exc:
        return {"error": f"RAG search failed: {exc}"}


# ---------------------------------------------------------------------------
# Practical Utilities
# ---------------------------------------------------------------------------

def _handle_copy_file(args: dict[str, Any]) -> dict[str, Any]:
    """Copy a file from source to destination."""
    import shutil

    source = args.get("source", "")
    destination = args.get("destination", "")

    if not source:
        return {"error": "source is required"}
    if not destination:
        return {"error": "destination is required"}

    src = Path(source)
    if not src.exists():
        return {"error": f"Source not found: {source}"}
    if not src.is_file():
        return {"error": f"Source is not a file: {source}"}

    try:
        dst = Path(destination)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(src), str(dst))
        return {
            "success": True,
            "source": str(src),
            "destination": str(dst),
            "size_bytes": dst.stat().st_size,
        }
    except Exception as exc:
        return {"error": f"Failed to copy {source} → {destination}: {exc}"}


def _handle_delete_file(args: dict[str, Any]) -> dict[str, Any]:
    """Delete a file. Requires explicit confirmation."""
    file_path = args.get("file_path", "")
    confirm = args.get("confirm", False)

    if not file_path:
        return {"error": "file_path is required"}

    if not confirm:
        return {
            "error": "Deletion requires confirmation. "
            "Set 'confirm': true to proceed.",
            "requires_confirmation": True,
            "file_path": file_path,
        }

    path = Path(file_path)
    if not path.exists():
        return {"error": f"File not found: {file_path}"}
    if not path.is_file():
        return {"error": f"Not a file: {file_path}"}

    try:
        path.unlink()
        return {"success": True, "deleted": str(path)}
    except Exception as exc:
        return {"error": f"Failed to delete {file_path}: {exc}"}


def _handle_create_directory(args: dict[str, Any]) -> dict[str, Any]:
    """Create a directory (including parents)."""
    folder_path = args.get("folder_path", "")
    if not folder_path:
        return {"error": "folder_path is required"}

    try:
        path = Path(folder_path)
        path.mkdir(parents=True, exist_ok=True)
        return {"success": True, "created": str(path)}
    except Exception as exc:
        return {"error": f"Failed to create directory {folder_path}: {exc}"}


def _handle_delete_directory(args: dict[str, Any]) -> dict[str, Any]:
    """Delete a directory. Requires confirmation."""
    import shutil

    folder_path = args.get("folder_path", "")
    confirm = args.get("confirm", False)

    if not folder_path:
        return {"error": "folder_path is required"}

    if not confirm:
        return {
            "error": "Directory deletion requires confirmation. "
            "Set 'confirm': true to proceed.",
            "requires_confirmation": True,
            "folder_path": folder_path,
        }

    path = Path(folder_path)
    if not path.exists():
        return {"error": f"Directory not found: {folder_path}"}
    if not path.is_dir():
        return {"error": f"Not a directory: {folder_path}"}

    try:
        shutil.rmtree(str(path))
        return {"success": True, "deleted": str(path)}
    except Exception as exc:
        return {"error": f"Failed to delete directory {folder_path}: {exc}"}


def _handle_get_system_info(args: dict[str, Any]) -> dict[str, Any]:
    """Get OS, Python version, disk space, and other system info."""
    import platform
    import shutil as _shutil

    try:
        disk = _shutil.disk_usage("/")
        return {
            "os": platform.system(),
            "os_release": platform.release(),
            "os_version": platform.version(),
            "architecture": platform.machine(),
            "python_version": platform.python_version(),
            "hostname": platform.node(),
            "disk_total_gb": round(disk.total / (1024**3), 1),
            "disk_used_gb": round(disk.used / (1024**3), 1),
            "disk_free_gb": round(disk.free / (1024**3), 1),
            "current_directory": os.getcwd(),
        }
    except Exception as exc:
        return {"error": f"Failed to get system info: {exc}"}


# ---------------------------------------------------------------------------
# Phase 2: Optional Tools
# ---------------------------------------------------------------------------

def _handle_clipboard(args: dict[str, Any]) -> dict[str, Any]:
    """Read or write the system clipboard.

    Parameters
    ----------
    action:
        ``"read"`` to get clipboard contents, ``"write"`` to set them.
    text:
        Text to write (required when action is ``"write"``).
    """
    import subprocess

    action = args.get("action", "read")
    text = args.get("text", "")

    if action == "read":
        try:
            # Windows: powershell Get-Clipboard
            if platform.system() == "Windows":
                result = subprocess.run(
                    ["powershell", "-command", "Get-Clipboard"],
                    capture_output=True, text=True, timeout=5,
                )
                return {"content": result.stdout.strip()}
            # macOS: pbpaste
            elif platform.system() == "Darwin":
                result = subprocess.run(
                    ["pbpaste"], capture_output=True, text=True, timeout=5,
                )
                return {"content": result.stdout}
            # Linux: xclip
            else:
                result = subprocess.run(
                    ["xclip", "-selection", "clipboard", "-o"],
                    capture_output=True, text=True, timeout=5,
                )
                return {"content": result.stdout}
        except FileNotFoundError:
            return {"error": "Clipboard tool not available on this system"}
        except Exception as exc:
            return {"error": f"Failed to read clipboard: {exc}"}

    elif action == "write":
        if not text:
            return {"error": "text is required for write action"}
        try:
            if platform.system() == "Windows":
                subprocess.run(
                    ["powershell", "-command", f"Set-Clipboard '{text}'"],
                    timeout=5,
                )
            elif platform.system() == "Darwin":
                subprocess.run(["pbcopy"], input=text.encode(), timeout=5)
            else:
                subprocess.run(
                    ["xclip", "-selection", "clipboard"],
                    input=text.encode(), timeout=5,
                )
            return {"success": True, "length": len(text)}
        except FileNotFoundError:
            return {"error": "Clipboard tool not available on this system"}
        except Exception as exc:
            return {"error": f"Failed to write clipboard: {exc}"}
    else:
        return {"error": f"Unknown clipboard action: {action}"}


def _handle_screenshot(args: dict[str, Any]) -> dict[str, Any]:
    """Capture a screenshot and return base64-encoded PNG.

    Uses Pillow's ImageGrab on Windows/macOS, or scrot on Linux.
    """
    import base64

    try:
        from PIL import ImageGrab
        img = ImageGrab.grab()
        import io
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return {
            "content": f"data:image/png;base64,{b64}",
            "width": img.width,
            "height": img.height,
        }
    except ImportError:
        return {"error": "Pillow ImageGrab not available"}
    except Exception as exc:
        return {"error": f"Screenshot failed: {exc}"}


def _handle_ocr_image(args: dict[str, Any]) -> dict[str, Any]:
    """Extract text from an image using the vision LLM.

    Returns a prompt-ready description.  Actual OCR is delegated to
    the vision model via the photo plugin or direct LLM call.
    """
    file_path = args.get("file_path", "")
    if not file_path:
        return {"error": "file_path is required"}

    path = Path(file_path)
    if not path.exists():
        return {"error": f"File not found: {file_path}"}

    # Return metadata — actual OCR requires the vision LLM pipeline
    return {
        "file_path": str(path),
        "note": "OCR requires vision model. "
        "Use the photo plugin or a vision LLM call for text extraction.",
        "size_bytes": path.stat().st_size if path.exists() else 0,
    }


# ---------------------------------------------------------------------------
# Registry — add new tools here
# ---------------------------------------------------------------------------

_TOOL_DEFS: list[AgentTool] = [
    # ── Core File/System Tools ──────────────────────────────────────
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
    AgentTool(
        name="read_image",
        description="Read image file and return base64 data for vision processing",
        parameters={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to the image file (png, jpg, gif, webp, bmp, tiff)",
                },
            },
            "required": ["file_path"],
        },
        handler=_handle_read_image,
    ),
    AgentTool(
        name="list_directory",
        description="List files and folders in a directory",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory path to list",
                },
                "recursive": {
                    "type": "boolean",
                    "description": "Recursively list subdirectories (default: false)",
                    "default": False,
                },
            },
            "required": ["path"],
        },
        handler=_handle_list_directory,
    ),
    AgentTool(
        name="get_file_info",
        description="Get file metadata: size, type, modified time, created time",
        parameters={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to the file or directory",
                },
            },
            "required": ["file_path"],
        },
        handler=_handle_get_file_info,
    ),
    # ── Execution Tools ─────────────────────────────────────────────
    AgentTool(
        name="run_command",
        description="Execute a shell/terminal command and return output",
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to execute",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds (default: 30, max: 120)",
                    "default": 30,
                },
                "cwd": {
                    "type": "string",
                    "description": "Working directory (optional)",
                },
            },
            "required": ["command"],
        },
        handler=_handle_run_command,
    ),
    AgentTool(
        name="run_python",
        description=(
            "Execute an arithmetic-only Python snippet and return its output. "
            "Use for multi-step math that must be exact. Imports of os, sys, "
            "subprocess, socket and similar are rejected, as are file access, "
            "eval/exec, and class/lambda definitions. For a single calculation, "
            "prefer calculate."
        ),
        parameters={
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Arithmetic Python code to execute",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds (default: 30, max: 120)",
                    "default": 30,
                },
            },
            "required": ["code"],
        },
        handler=_handle_run_python,
    ),
    AgentTool(
        name="calculate",
        description=(
            "Evaluate a single arithmetic expression and return the exact "
            "result. Use whenever a calculation must be correct. Supports "
            "+ - * / // % ** with normal precedence, parentheses, math "
            "functions such as sqrt/log/exp/sin/cos, and the constants pi, e, tau. "
            "Example: expression '12 + 6 * 7' returns 54."
        ),
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": (
                        "Arithmetic expression with no variables, e.g. "
                        "'(3.14159 * 12) ** 2 * 10'"
                    ),
                },
            },
            "required": ["expression"],
        },
        handler=_handle_calculate,
    ),
    AgentTool(
        name="convert_units",
        description=(
            "Convert a measurement from one unit to another, using a full "
            "unit registry rather than guessing. Use this for ANY unit "
            "conversion: temperature (degF/degC, including offset units), "
            "weight (kg/lb/oz/g), length (cm/inch/ft/m/km/mile), volume "
            "(liter/gallon/cup/mL), speed (km/h/mph), and compound units "
            "like km/h. Never convert units from memory — call this. "
            "Example: value 450, from_unit 'degF', to_unit 'degC' returns "
            "232.22."
        ),
        parameters={
            "type": "object",
            "properties": {
                "value": {
                    "type": "number",
                    "description": "The magnitude to convert, e.g. 450",
                },
                "from_unit": {
                    "type": "string",
                    "description": (
                        "Source unit, e.g. 'degF', 'kg', 'mile', 'liter', "
                        "'km/h'. Use pint unit names."
                    ),
                },
                "to_unit": {
                    "type": "string",
                    "description": (
                        "Target unit, e.g. 'degC', 'lb', 'km', 'gallon'."
                    ),
                },
            },
            "required": ["value", "from_unit", "to_unit"],
        },
        handler=_handle_convert_units,
    ),
    AgentTool(
        name="get_current_time",
        description=(
            "Return the current date and time on this machine, in both local "
            "time and UTC. Use this for ANY question about what the date or "
            "time is now — never answer from memory, your training data is "
            "out of date. Also use it to confirm today's date before doing "
            "date arithmetic. The 'timezone' argument is an IANA name used "
            "only for display and defaults to the machine's own zone. "
            "Example: calling this with no arguments returns the current "
            "local time, its weekday, and the matching UTC timestamp."
        ),
        parameters={
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": (
                        "Optional IANA timezone name for display, e.g. "
                        "'America/Toronto'. Omit to use the machine's zone."
                    ),
                },
            },
        },
        handler=_handle_get_current_time,
    ),
    # ── Currency & Weather (reference-data lookups) ────────────────
    AgentTool(
        name="convert_currency",
        description=(
            "Convert an amount between currencies using published reference "
            "rates. Use this for ANY currency conversion — shopping on a "
            "foreign site, comparing prices, costing a trip. Never estimate "
            "a rate or convert from memory; call this. Rates are reference "
            "rates, not real-time: the exact figure a bank or card issuer "
            "applies will differ. Omit from_currency to use the user's home "
            "currency. Example: amount 250, to_currency 'GBP' returns "
            "about 188.72 when the home currency is USD."
        ),
        parameters={
            "type": "object",
            "properties": {
                "amount": {
                    "type": "number",
                    "description": "The amount to convert, e.g. 250",
                },
                "to_currency": {
                    "type": "string",
                    "description": (
                        "Target currency as an ISO 4217 code, e.g. 'GBP'."
                    ),
                },
                "from_currency": {
                    "type": "string",
                    "description": (
                        "Source currency as an ISO 4217 code, e.g. 'USD'. "
                        "Omit to use the user's home currency."
                    ),
                },
            },
            "required": ["amount", "to_currency"],
        },
        handler=_handle_convert_currency,
    ),
    AgentTool(
        name="get_weather",
        description=(
            "Get weather conditions and forecast for a location: current "
            "conditions, an hourly outlook for the next 48 hours, and a "
            "7-day outlook. Use this for ANY weather question — 'will it "
            "rain tomorrow', 'what should I pack', 'weather at my "
            "destination'. Never guess the weather; call this. Pass a "
            "location whenever the user names a place; omit it to use their "
            "home location."
        ),
        parameters={
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": (
                        "Place as 'City' or 'City, CC', e.g. 'Reykjavik, "
                        "IS'. Omit to use the user's home location."
                    ),
                },
                "scope": {
                    "type": "string",
                    "enum": ["current", "hourly", "daily", "full"],
                    "default": "full",
                    "description": (
                        "current = right now; hourly = next 48 hours; "
                        "daily = 7-day outlook; full = all of them"
                    ),
                },
            },
        },
        handler=_handle_get_weather,
    ),
    # ── Information Tools ───────────────────────────────────────────
    AgentTool(
        name="query_rag",
        description="Query the RAG knowledge base for relevant documents",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query",
                },
                "num_results": {
                    "type": "integer",
                    "description": "Number of results to return (default: 5, max: 20)",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
        handler=_handle_query_rag,
    ),
    # ── Practical Utilities ─────────────────────────────────────────
    AgentTool(
        name="copy_file",
        description="Copy a file from source to destination",
        parameters={
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "description": "Source file path",
                },
                "destination": {
                    "type": "string",
                    "description": "Destination file path",
                },
            },
            "required": ["source", "destination"],
        },
        handler=_handle_copy_file,
    ),
    AgentTool(
        name="delete_file",
        description="Delete a file (requires confirmation)",
        parameters={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to the file to delete",
                },
                "confirm": {
                    "type": "boolean",
                    "description": "Must be true to confirm deletion",
                    "default": False,
                },
            },
            "required": ["file_path"],
        },
        handler=_handle_delete_file,
    ),
    AgentTool(
        name="create_directory",
        description="Create a directory (including parent directories)",
        parameters={
            "type": "object",
            "properties": {
                "folder_path": {
                    "type": "string",
                    "description": "Directory path to create",
                },
            },
            "required": ["folder_path"],
        },
        handler=_handle_create_directory,
    ),
    AgentTool(
        name="delete_directory",
        description="Delete a directory and all its contents (requires confirmation)",
        parameters={
            "type": "object",
            "properties": {
                "folder_path": {
                    "type": "string",
                    "description": "Directory path to delete",
                },
                "confirm": {
                    "type": "boolean",
                    "description": "Must be true to confirm deletion",
                    "default": False,
                },
            },
            "required": ["folder_path"],
        },
        handler=_handle_delete_directory,
    ),
    AgentTool(
        name="get_system_info",
        description="Get OS, Python version, disk space, and system details",
        parameters={
            "type": "object",
            "properties": {},
        },
        handler=_handle_get_system_info,
    ),
    # ── Phase 2: Optional Tools ─────────────────────────────────────
    AgentTool(
        name="clipboard",
        description="Read or write the system clipboard",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["read", "write"],
                    "description": "Action: 'read' to get clipboard, 'write' to set it",
                },
                "text": {
                    "type": "string",
                    "description": "Text to write (required for 'write' action)",
                },
            },
            "required": ["action"],
        },
        handler=_handle_clipboard,
    ),
    AgentTool(
        name="screenshot",
        description="Capture a screenshot of the current screen",
        parameters={
            "type": "object",
            "properties": {},
        },
        handler=_handle_screenshot,
    ),
    AgentTool(
        name="ocr_image",
        description="Extract text from an image (delegates to vision model)",
        parameters={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to the image file",
                },
            },
            "required": ["file_path"],
        },
        handler=_handle_ocr_image,
    ),
    AgentTool(
        name="load_skill",
        description=(
            "Load the complete instructions for a listed skill by name. "
            "Call this before performing a task that matches a skill."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The skill name from the catalog",
                },
            },
            "required": ["name"],
        },
        handler=_handle_load_skill,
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
    caps_allowed: tuple[str, ...] | None = None,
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
    caps_allowed:
        Allow-list from the model config.  When not ``None``, a requested
        tool that is not in this list is dropped.  The caller is expected to
        have already narrowed this against ``caps_disallowed`` (see
        :meth:`~src.llm.modality.ModelRoute.effective_tools`); the deny-list
        is still applied here as defence in depth.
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

    # Apply model-level disallowed filter, then the allow-list.
    allowed = filter_disallowed(requested_tools, list(caps_disallowed))
    # A "*" entry means "every tool, including future ones" and collapses onto
    # the deny-only path.  ModelRoute.effective_tools() normally does this, but
    # callers may build ModelCapabilities directly, so honour it here too.
    if caps_allowed is not None and "*" in caps_allowed:
        caps_allowed = None
    if caps_allowed is not None:
        allow_set = set(caps_allowed)
        dropped = [name for name in allowed if name not in allow_set]
        if dropped:
            logger.debug(
                "[agent_tools] Dropped tools not in the model allow-list: %s",
                dropped,
            )
        allowed = [name for name in allowed if name in allow_set]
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
