"""Bounded record of which skills actually executed.

The reflection pass (see ``src/main.py`` memory-sync task) needs to know
*which skill ran* so it can ask that skill's memory to be reviewed.  Nothing
upstream records this today: ``_answer`` does not receive a
``conversation_id``, and the skill router returns only a response string.

Design notes
------------
* **In-process, bounded, thread-safe.**  A turn records a ``(skill, when)``
  pair; the sync task drains the buffer.  Bounded so a chatty day cannot
  grow it without limit.
* **Draining loses nothing important.**  If the process restarts before the
  reflection runs, that reflection is simply skipped — a missed
  optimisation, never a correctness problem.  This is why a file-backed
  log was not worth the complexity.
* **Attribution is best-effort, deliberately.**  The sync task pairs each
  record with the stale conversation whose last message precedes it.  The
  alternative — threading ``conversation_id`` through ``chat()``,
  ``_answer``, and every channel adapter — is a much larger refactor for a
  memory heuristic, and degrades gracefully to "best effort" if two
  conversations genuinely interleave.
"""

from __future__ import annotations

import threading
from collections import deque
from datetime import datetime, timezone

# A busy day might legitimately touch a few dozen skills many times over.
# 200 is generous headroom while still bounding memory to a few KB.
DEFAULT_CAPACITY = 200


class SkillUsageRecorder:
    """Thread-safe bounded ring buffer of ``(skill_name, iso_timestamp)``."""

    def __init__(self, capacity: int = DEFAULT_CAPACITY) -> None:
        self._records: deque[tuple[str, str]] = deque(maxlen=int(capacity))
        self._lock = threading.Lock()

    def record(self, skill_name: str) -> None:
        """Note that *skill_name* just executed.  No-op for a falsy name."""
        if not skill_name:
            return
        stamp = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._records.append((skill_name, stamp))

    def drain(self) -> list[tuple[str, str]]:
        """Return and clear everything recorded so far.

        Returns ``(skill_name, iso_timestamp)`` pairs in the order they
        happened.  Empty when nothing ran — the common case, and the signal
        that the reflection pass should skip entirely.
        """
        with self._lock:
            out = list(self._records)
            self._records.clear()
        return out

    def peek(self) -> list[tuple[str, str]]:
        """Return what is buffered without clearing it (for diagnostics)."""
        with self._lock:
            return list(self._records)

    def skills_since(self) -> list[str]:
        """Distinct skill names currently buffered, in first-seen order.

        Convenience for the reflection pass, which acts per-skill rather
        than per-execution — running the same skill three times should not
        mean three identical reflection calls.
        """
        seen: list[str] = []
        for name, _stamp in self.peek():
            if name not in seen:
                seen.append(name)
        return seen

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)


# Process-wide default.  A module singleton rather than a config-wired
# object because the recorder is pure bookkeeping with no settings worth
# failing a startup over: an unwired recorder still works, it just is not
# drained by the reflection pass.
_DEFAULT = SkillUsageRecorder()


def get_usage_recorder() -> SkillUsageRecorder:
    """Return the process-wide recorder.

    Called from the skill execution path, which has no handle on the
    application wiring.  Tests that need isolation should construct their
    own :class:`SkillUsageRecorder` rather than mutating this one.
    """
    return _DEFAULT
