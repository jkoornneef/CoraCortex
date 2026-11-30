"""JSON-backed key/value store for sync state (Phase 1 catch-up tokens).

Persists the state tokens that let each provider sync pick up where it
left off across restarts — the API-level equivalent of the IMAP
``last_uid`` / ``last_date`` state in ``data/email_state.json``:

- Microsoft Graph ``@odata.deltaLink`` / in-progress ``$skiptoken`` links
- Google Calendar ``nextSyncToken``
- Google Tasks ``updatedMin`` watermarks
- Todoist incremental sync cursor
- Gmail ``historyId`` (when the Gmail plugin/watch point their state here)

Design notes
------------
- Flat ``dict[str, Any]`` JSON on disk; values are coerced to ``str`` on
  write so the file stays trivially inspectable/editable by hand.
- Reads re-load from disk every call so two components in the same
  process (e.g. the Gmail plugin and the watch service) can share one
  file without clobbering each other.
- Writes are atomic (temp file + ``os.replace``).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


class SyncStateStore:
    """Small, thread-safe, file-backed key/value sync-state store."""

    def __init__(self, path: str | Path = "data/sync_state.json") -> None:
        self._path = Path(path)
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def _load(self) -> dict[str, Any]:
        if not self._path.exists():
            return {}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Sync state file %s unreadable (%s); starting fresh", self._path, exc)
            return {}

    def _save(self, data: dict[str, Any]) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(self._path.suffix + ".tmp")
            tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, self._path)
        except OSError as exc:
            logger.error("Failed to persist sync state to %s: %s", self._path, exc)

    # -- public API ---------------------------------------------------------

    def get(self, key: str) -> Optional[str]:
        """Return the stored string value, or ``None`` if absent."""
        with self._lock:
            value = self._load().get(key)
        if value is None:
            return None
        return str(value)

    def set(self, key: str, value: Any) -> None:
        """Store ``value`` (coerced to ``str``) under ``key``."""
        with self._lock:
            data = self._load()
            data[key] = str(value)
            self._save(data)

    def delete(self, key: str) -> None:
        """Remove ``key`` if present (no-op otherwise)."""
        with self._lock:
            data = self._load()
            if key in data:
                del data[key]
                self._save(data)

    def as_dict(self) -> dict[str, Any]:
        """Snapshot of all state (for monitoring/debugging)."""
        with self._lock:
            return dict(self._load())
