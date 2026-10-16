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
from src.core.untrusted import wrap_untrusted

logger = logging.getLogger(__name__)

#: Longest freeform ``memory.md`` an LLM review may write.
#:
#: Freeform notes are model-authored (possibly derived from ingested email/
#: web content) and are re-injected near the top of nearly every synthesis
#: prompt, so an unbounded write is a durable injection amplifier.  Paired
#: with :func:`sanitize_freeform`, this is the code-level boundary — the
#: review prompt alone is not a boundary.
MAX_FREEFORM_CHARS = 8_000

#: Structured keys an LLM review is allowed to write.
#:
#: ⚠️ **This is enforced in code, not requested in a prompt.** The review
#: prompt has always said "use ONLY these structured key names" and listed
#: eight of them, but nothing checked the reply — ``data.update()`` merged
#: whatever arrived. A single Washington→Miami planning conversation wrote
#: ``user_location: {departure_city, destination_city, route, stops, hotel}``:
#: an entire itinerary, in the key the weather skill reads as *where the user
#: is*, and ``currency: "CAD"`` for a trip being planned in the United States.
#: Every later prompt in the system then carried a stale trip it had no
#: business knowing about.
#:
#: So a memory key is legitimate only if code reads it. That is the test, and
#: it is why this list is short: it holds the code-owned settings plus the
#: user-fact keys the prompt documents. Everything else is rejected, which
#: means a new memory key now requires a deliberate code change rather than
#: a model's decision.
#:
#: **Itineraries do not belong here at all.** A plan is a document with an
#: identity, revisions and a place to be looked up again; memory is a flat
#: key/value bag with no notion of a second trip. Plans live in
#: :class:`~src.llm.trip_plan.TripPlanStore`, and durable *facts* a trip
#: teaches us go to a wiki page — see :mod:`src.plugins.orchestrators.vacation`.
ALLOWED_STRUCTURED_KEYS = frozenset({
    # -- code-owned settings -------------------------------------------
    "agent_name",      # src/main.py:541, written at startup
    "timezone",        # src/llm/time_awareness.py:112
    "currency",        # default currency for conversions
    # -- durable user facts (documented in _MEMORY_REVIEW_QUESTION) -----
    "user_name",
    "user_nickname",
    "user_DOB",
    "user_pronouns",
    "user_marital_status",
    "user_significant_other",
    "user_children",
    "user_pet",
    # -- read by weather / config as a fallback -------------------------
    # ⚠️ A *place*, not a journey. "Baltimore MD" is legitimate; an object
    # with departure_city/destination_city/route/stops is an itinerary and
    # is rejected by the shape check below.
    "user_location",
})


def reject_non_memory_keys(data: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Drop keys that are not code-owned memory keys.

    Returns ``(kept, rejected)``. Rejecting rather than raising is
    deliberate: the caller is an LLM review, and a review that proposes one
    bad key should still be able to save the good ones.

    ``user_location`` additionally has to *look* like a place. A dict carrying
    ``departure_city``, ``destination_city``, ``route`` or ``stops`` is a trip
    plan written into the wrong key — the exact shape that prompted this
    guard — so it is refused even though the key itself is legitimate.
    """
    kept: dict[str, Any] = {}
    rejected: list[str] = []
    for key, value in data.items():
        if key not in ALLOWED_STRUCTURED_KEYS:
            rejected.append(key)
            continue
        if key == "user_location" and isinstance(value, dict):
            trip_keys = {"departure_city", "destination_city", "route",
                         "stops", "hotel", "itinerary", "legs"}
            if trip_keys & set(value):
                rejected.append(key)
                continue
        kept[key] = value
    return kept, rejected


def sanitize_freeform(text: str) -> str:
    """Validate LLM-authored freeform memory before it is persisted.

    Code enforcement, not a prompt request (the same lesson as
    :data:`ALLOWED_STRUCTURED_KEYS`): cap the length and neutralise the
    ``<untrusted_data>`` fence markers so notes cannot break out of the
    frame :func:`format_memory_context` wraps them in when they are
    re-injected into later prompts.
    """
    from src.core.untrusted import neutralize_untrusted

    text = neutralize_untrusted(text).strip()
    if len(text) > MAX_FREEFORM_CHARS:
        text = text[:MAX_FREEFORM_CHARS].rstrip() + "\n… (truncated)"
    return text


def format_memory_context(structured: dict[str, Any], freeform: str) -> str:
    """Render structured + freeform memory for injection into an LLM prompt.

    Both halves are untrusted relative to the system prompt: structured
    values and freeform notes are model-authored (from earlier reviews of
    possibly-injected conversations), so they are fenced as data.
    """
    return (
        "Current structured memory (JSON):\n"
        f"{json.dumps(structured, indent=2, ensure_ascii=True)}\n\n"
        "Current freeform memory (Markdown notes):\n"
        + wrap_untrusted("memory_notes", freeform or "(empty)")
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

        ⚠️ Keys outside :data:`ALLOWED_STRUCTURED_KEYS` are dropped before
        the merge. The review prompt asks for a fixed key set, but a request
        is not a boundary — and an unfiltered merge let one trip planning
        conversation write a whole itinerary into ``user_location``, where the
        weather skill would later read it as the user's home address.
        """
        new_structured, new_freeform = split_memory_update(reply)
        if new_structured is None and new_freeform is None:
            return False

        if new_structured:
            new_structured, rejected = reject_non_memory_keys(new_structured)
            if rejected:
                logger.info(
                    "Memory review proposed non-memory key(s) %s; dropped. "
                    "Plans belong in the trip store, not memory.",
                    ", ".join(sorted(rejected)),
                )

        with self._lock:
            changed = False
            if new_structured:
                data = self._load_structured()
                data.update(new_structured)
                self._save_structured(data)
                changed = True
            if new_freeform:  # truthy — an empty part must never wipe notes
                cleaned = sanitize_freeform(new_freeform)
                if cleaned:  # sanitize may empty a whitespace-only blob
                    self._save_freeform(cleaned)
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
            # Same allowlist as ``apply_llm_reply``: this path merges
            # untrusted structured output too, so it cannot be the one place
            # a trip-shaped key gets in.
            new_structured, rejected = reject_non_memory_keys(new_structured)
            if rejected:
                logger.info(
                    "Statement extraction proposed non-memory key(s) %s; dropped.",
                    ", ".join(sorted(rejected)),
                )

        with self._lock:
            if new_structured:
                data = self._load_structured()
                data.update(new_structured)
                self._save_structured(data)
            if new_freeform:  # non-empty only — never wipe existing notes
                cleaned = sanitize_freeform(new_freeform)
                if cleaned:
                    self._save_freeform(cleaned)
        return meta
