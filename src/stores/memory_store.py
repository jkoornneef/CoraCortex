"""Shared two-way memory store — structured JSON + freeform Markdown.

Modeled on :class:`SyncStateStore`: every read/write goes to disk so code
(direct ``get``/``set`` of a key, e.g. for a "Logged in: {name}" banner)
and the LLM-driven periodic review (:meth:`MemoryStore.apply_llm_reply`)
never clobber each other.

``memory.json`` is a shared, code-defined store — not an LLM-owned blob.
Code may read/write any key at any time with no LLM involved. The LLM only
*merges* new/updated keys into the existing dict during conversation
review; it never replaces the whole file, so it can't silently drop a
code-owned key (e.g. ``agent_name``) by omitting it from a reply.

``memory.md`` is freeform notes entirely authored by the LLM and is
replaced wholesale on each successful review (no code-owned content there).
"""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any

from src.helper.atomic_write import atomic_write_text

logger = logging.getLogger(__name__)


def format_memory_context(structured: dict[str, Any], freeform: str) -> str:
    """Render structured + freeform memory for injection into an LLM prompt."""
    return (
        "Current structured memory (JSON):\n"
        f"{json.dumps(structured, indent=2, ensure_ascii=True)}\n\n"
        "Current freeform memory (Markdown):\n"
        f"{freeform or '(empty)'}"
    )


def split_memory_update(reply: str) -> tuple[dict[str, Any] | None, str | None]:
    """Split a `` ```json {...}``` \\n---\\n <markdown> `` LLM reply into (json, markdown)."""
    if "---" not in reply:
        logger.warning("Memory update reply had no '---' delimiter, ignoring it.")
        return None, None

    json_part, _, md_part = reply.partition("---")
    json_text = json_part.strip()
    json_text = re.sub(r"^```json\s*", "", json_text)
    json_text = re.sub(r"```\s*$", "", json_text).strip()
    md_text = md_part.strip().removesuffix("```").strip()

    try:
        structured = json.loads(json_text)
    except json.JSONDecodeError:
        logger.warning("Memory update JSON block was invalid, keeping old structured memory.")
        return None, md_text

    if not isinstance(structured, dict):
        logger.warning("Memory update JSON block was not an object, keeping old structured memory.")
        return None, md_text

    return structured, md_text


class MemoryStore:
    """File-backed, thread-safe store for shared structured + freeform memory."""

    def __init__(self, json_path: str | Path, md_path: str | Path) -> None:
        self._json_path = Path(json_path)
        self._md_path = Path(md_path)
        self._lock = threading.Lock()

    @property
    def json_path(self) -> Path:
        return self._json_path

    @property
    def md_path(self) -> Path:
        return self._md_path

    # -- structured (JSON) ---------------------------------------------------

    def _load_structured(self) -> dict[str, Any]:
        if not self._json_path.exists():
            return {}
        try:
            data = json.loads(self._json_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Memory file %s unreadable (%s); starting fresh", self._json_path, exc)
            return {}

    def _save_structured(self, data: dict[str, Any]) -> None:
        self._json_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(self._json_path, json.dumps(data, indent=2, ensure_ascii=True))

    def get(self, key: str, default: Any = None) -> Any:
        """Read a single structured key directly from disk — no LLM involved."""
        with self._lock:
            return self._load_structured().get(key, default)

    def set(self, key: str, value: Any) -> None:
        """Write a single structured key directly — safe for code to call anytime."""
        with self._lock:
            data = self._load_structured()
            data[key] = value
            self._save_structured(data)

    def snapshot(self) -> dict[str, Any]:
        """Return the full structured memory dict."""
        with self._lock:
            return self._load_structured()

    # -- freeform (Markdown) --------------------------------------------------

    def freeform(self) -> str:
        with self._lock:
            return self._load_freeform()

    def _load_freeform(self) -> str:
        if not self._md_path.exists():
            return ""
        try:
            return self._md_path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("Memory file %s unreadable (%s); starting fresh", self._md_path, exc)
            return ""

    def _save_freeform(self, text: str) -> None:
        self._md_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(self._md_path, text)

    # -- prompt context ---------------------------------------------------

    def context_block(self) -> str:
        """Render current memory for injection into an LLM prompt."""
        with self._lock:
            return format_memory_context(self._load_structured(), self._load_freeform())

    # -- LLM-driven review -------------------------------------------------

    def apply_llm_reply(self, reply: str) -> bool:
        """Merge an LLM memory-review reply into the store.

        Structured keys are merged (``dict.update``) into the existing
        dict — a reply that only mentions a subset of keys leaves the rest
        untouched. Freeform notes are replaced wholesale. Returns ``True``
        if anything was written, ``False`` if the reply was unusable.
        """
        new_structured, new_freeform = split_memory_update(reply)
        if new_structured is None and new_freeform is None:
            return False

        with self._lock:
            changed = False
            if new_structured is not None:
                data = self._load_structured()
                data.update(new_structured)
                self._save_structured(data)
                changed = True
            if new_freeform is not None:
                self._save_freeform(new_freeform)
                changed = True
            return changed
