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


def _try_json_object(text: str) -> dict[str, Any] | None:
    """Best-effort extraction of a JSON object from *text* (or ``None``)."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _parse_structured_block(json_part: str) -> dict[str, Any] | None:
    """Recover the structured object from a (possibly decorated) JSON part.

    Models sometimes answer with numbered sections and extra fences around
    the real ```json block: each fenced block is tried first, then the part
    as a whole (first ``{`` .. last ``}`` slice, so nested braces survive).
    """
    idx = 0
    while (found := json_part.find("```json", idx)) != -1:
        idx = found + len("```json")
        rest = json_part[idx:]
        close = rest.find("```")
        block = rest if close == -1 else rest[:close]
        parsed = _try_json_object(block)
        if parsed is not None:
            return parsed
    return _try_json_object(json_part)


def split_memory_update(
    reply: str, *, quiet: bool = False
) -> tuple[dict[str, Any] | None, str | None]:
    """Split a `` ```json {...}``` \\n---\\n <markdown> `` LLM reply into (json, markdown).

    Tolerant of decorated replies — numbered sections and extra fences some
    models add: the structured object is recovered from the first parseable
    ```json block or from the part itself, and the Markdown part is unwrapped
    from an explicit ```markdown fence when present. Returns ``(None, None)``
    when the reply holds nothing usable. ``quiet=True`` silences warnings
    (used for pre-flight peeks in the memory-sync task).
    """
    if "---" not in reply:
        if not quiet:
            logger.warning("Memory update reply had no '---' delimiter, ignoring it.")
        return None, None

    json_part, _, md_part = reply.partition("---")

    structured = _parse_structured_block(json_part)
    if structured is None and not quiet:
        logger.warning("Memory update JSON block was invalid, keeping old structured memory.")

    fenced_md = re.search(r"```(?:markdown|md)[ \t]*\n(.*?)\n```", md_part, re.S)
    if fenced_md:
        md_text = fenced_md.group(1).strip()
    else:
        md_text = md_part.strip().removesuffix("```").strip()

    if structured is None and not md_text:
        return None, None  # nothing usable — treat the whole reply as malformed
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
            if new_freeform:  # truthy — an empty part must never wipe notes
                self._save_freeform(new_freeform)
                changed = True
            return changed

    def apply_statement_reply(self, reply: str) -> dict[str, Any] | None:
        """Apply a statement-extraction reply (the 3-tier fact router).

        Same `` ```json … --- … `` shape as :meth:`apply_llm_reply`, plus a
        reserved ``_meta`` control key ``{category, confidence, wiki}`` that
        is popped BEFORE the structured merge so control data never lands
        in ``memory.json``.

        Returns:
            ``None`` when the reply was wholly unusable (no ``---``
            delimiter — nothing was written, caller should fall back).
            Otherwise the ``_meta`` dict for the caller's tier-3 (wiki)
            routing — ``{}`` when the reply carried no ``_meta``.

        Tier semantics: structured keys always merge (tier 1); freeform
        notes replace ``memory.md`` ONLY when non-empty (tier 2) — an empty
        extraction can never wipe existing notes.
        """
        new_structured, new_freeform = split_memory_update(reply)
        if new_structured is None and new_freeform is None:
            return None

        meta: dict[str, Any] = {}
        if new_structured is not None:
            candidate = new_structured.pop("_meta", None)
            if isinstance(candidate, dict):
                meta = candidate

        with self._lock:
            if new_structured:
                data = self._load_structured()
                data.update(new_structured)
                self._save_structured(data)
            if new_freeform:  # non-empty only — never wipe existing notes
                self._save_freeform(new_freeform)
        return meta
