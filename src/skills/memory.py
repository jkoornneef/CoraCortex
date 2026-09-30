"""Per-skill memory for ``SKILL.md`` documents.

Why this exists
---------------
A ``SKILL.md`` is an *instruction* artifact: portable, reviewable, and in
some deployments living in a skills root shared with other agent runtimes.
An agent that discovers a skill is wrong — a tool needs unix-style paths on
Windows, a byte order is big-endian, a channel ID maps to a name — cannot
fix the skill, and should not.  Putting the correction in repo memory fails
too: the next invocation is usually in a *different repo*, where repo
memory does not exist.  A skill is global and long-lived; a repo is
neither.  So the learning belongs to the **skill's** scope.

This module is that scope.  One prose file per opted-in skill, read when
the skill loads and rewritten wholesale by a reflection pass.  Prose
rather than a structured table, matching the reference implementation
(``agent-slack``'s ``MEMORY.md``), which keeps lookup maps and
corrections in one human-editable file.

Design constraints
------------------
* **The skills root is read-only input.**  Memory is written *here*, under
  ``data/``, never beside ``SKILL.md``.  That is what makes a shared
  skills directory safe.
* **Never raises on read.**  A missing, corrupt, or unreadable memory file
  degrades to "no memory" and the skill still executes.  A memory feature
  that can break skill execution is worse than no memory feature.
* **Bounded.**  Writes that would exceed ``max_chars`` are rejected and
  reported, not silently truncated — a half-written note is worse than
  none.
"""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path

from src.helper.atomic_write import atomic_write_text

logger = logging.getLogger(__name__)

# Same conservative charset the skill library uses for names.  Re-declared
# rather than imported: library does not need memory, memory needs this
# regex, and importing would make the dependency run the wrong way.
_VALID_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

DEFAULT_MAX_CHARS = 4000


class SkillMemoryStore:
    """File-backed prose memory for opted-in skills.

    Parameters
    ----------
    root:
        Directory holding one ``<skill-name>.md`` per skill.  Created on
        first write; it is *not* created on construction, so a read-only
        or never-used deployment stays untouched on disk.
    max_chars:
        Hard cap per file.  A write exceeding it is rejected (returns
        ``False``) rather than truncated.
    """

    def __init__(self, root: Path, *, max_chars: int = DEFAULT_MAX_CHARS) -> None:
        self._root = Path(root)
        self._max_chars = int(max_chars)
        self._lock = threading.Lock()

    # -- paths -------------------------------------------------------------

    @property
    def root(self) -> Path:
        return self._root

    def path_for(self, name: str) -> Path:
        """Return the memory path for *name*, validating the name first.

        Raises ``ValueError`` for anything that is not a plain skill name.
        The validation is not decoration: the name arrives from LLM-authored
        content (a routing call picks the skill), so it must never be able
        to escape ``root``.
        """
        if not isinstance(name, str) or not _VALID_NAME.match(name):
            raise ValueError(f"Invalid skill name: {name!r}")
        return self._root / f"{name}.md"

    # -- reads -------------------------------------------------------------

    def read(self, name: str) -> str:
        """Return the stored memory, or ``""`` when there is none.

        Never raises.  A missing file, an unreadable file, or an invalid
        name all return ``""`` — the caller is mid-skill-execution and
        must not be interrupted by a memory problem.
        """
        try:
            path = self.path_for(name)
        except ValueError:
            logger.debug("[skillmemory] Rejected name on read: %r", name)
            return ""
        try:
            with self._lock:
                return path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return ""
        except (OSError, UnicodeDecodeError) as exc:
            # A corrupt or half-written file must not break skill
            # execution; it just means "no memory this time".
            logger.warning("[skillmemory] Unreadable memory for %r: %s", name, exc)
            return ""

    def exists(self, name: str) -> bool:
        """True when a memory file is present for *name*."""
        try:
            return self.path_for(name).exists()
        except ValueError:
            return False

    # -- writes ------------------------------------------------------------

    def replace(self, name: str, text: str) -> bool:
        """Overwrite the memory file for *name* with *text*.

        Returns ``True`` on success, ``False`` if the write was rejected —
        an invalid name, text over the cap, or an I/O error.  Callers log
        and carry on; a rejected memory write must never abort a task.

        This is a **wholesale replace**, matching the reflection contract
        (the model is asked to return the full file, not a diff).  An
        empty *text* clears the memory, which is how a skill's memory is
        retired.
        """
        try:
            path = self.path_for(name)
        except ValueError:
            logger.warning("[skillmemory] Rejected name on write: %r", name)
            return False

        body = (text or "").strip()
        if len(body) > self._max_chars:
            logger.warning(
                "[skillmemory] Rejected write for %r: %d chars exceeds cap %d",
                name, len(body), self._max_chars,
            )
            return False

        try:
            with self._lock:
                self._root.mkdir(parents=True, exist_ok=True)
                atomic_write_text(path, body)
            logger.info("[skillmemory] Wrote %d chars for skill %r", len(body), name)
            return True
        except OSError as exc:
            logger.warning("[skillmemory] Write failed for %r: %s", name, exc)
            return False

    def clear(self, name: str) -> bool:
        """Delete the memory file for *name*.  Missing file is not an error."""
        try:
            path = self.path_for(name)
        except ValueError:
            return False
        try:
            with self._lock:
                path.unlink(missing_ok=True)
            return True
        except OSError as exc:
            logger.warning("[skillmemory] Clear failed for %r: %s", name, exc)
            return False

    # -- staleness ---------------------------------------------------------

    def is_skill_newer(self, name: str, skill_doc_path: Path) -> bool:
        """True when ``SKILL.md`` is newer than this skill's memory file.

        A correction written against an older version of a skill may now
        contradict instructions that have since been fixed upstream — and
        that failure mode is nasty, because it looks like the skill
        regressed rather than like stale local state.

        This is **advisory only**.  The caller warns; it must not
        auto-delete, because the note may encode something the skill file
        never said (an environment quirk, a user-given alias).  Silent
        deletion is worse than a stale note.

        Returns ``False`` when either file is missing.
        """
        try:
            mem_path = self.path_for(name)
            doc_path = Path(skill_doc_path)
        except ValueError:
            return False
        try:
            return doc_path.stat().st_mtime > mem_path.stat().st_mtime
        except OSError:
            return False

    def known_names(self) -> tuple[str, ...]:
        """Names of skills that currently have a memory file."""
        try:
            return tuple(
                sorted(p.stem for p in self._root.glob("*.md") if p.is_file())
            )
        except OSError:
            return ()
