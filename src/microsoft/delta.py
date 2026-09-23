"""Microsoft Graph delta-query helper (Phase 1 catch-up / cheap polling).

Implements the standard Graph delta round:

1. **Initial call** (no state yet) — full state of the collection.
2. Follow ``@odata.nextLink`` (``$skiptoken``) until the round completes,
   then persist ``@odata.deltaLink``.
3. **Subsequent rounds** start from the stored deltaLink and return only
   changes (adds/updates) plus ``@removed`` entries for deletes/moves.

State lives in a :class:`SyncStateStore` under two keys:

- ``<key>:link``     — completed-round deltaLink (start next round here)
- ``<key>:pending``  — in-progress round nextLink (resume mid-round)
- ``<key>:last_sync`` — ISO timestamp of the last successful fetch

``pending`` takes precedence over ``link`` so a long initial round can
make bounded progress across multiple sync cycles without losing data.

If the underlying client returns anything that isn't a ``dict`` (HTTP
error, mocked client, etc.) ``fetch()`` returns ``None`` and the caller
falls back to its regular full/window pull — state is left untouched.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import urlencode, urlparse

from src.stores.sync_state import SyncStateStore

logger = logging.getLogger(__name__)


@dataclass
class DeltaBatch:
    """One batch of changes from a delta round."""

    items: list[dict] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    complete: bool = False


def _to_path(url: str) -> str:
    """Convert a Graph nextLink/deltaLink to a base_url-relative path.

    Absolute URLs have their origin and API-version segment stripped
    (``/v1.0`` or ``/beta``) because :class:`MicrosoftGraphClient`
    re-prepends its own ``base_url``.  Already-relative paths pass
    through unchanged.
    """
    parsed = urlparse(url)
    if not parsed.scheme:
        return url
    path = parsed.path
    for version in ("/v1.0/", "/beta/"):
        idx = path.find(version)
        if idx >= 0:
            path = path[idx + len(version) - 1:]  # keep the leading "/"
            break
    if parsed.query:
        path += f"?{parsed.query}"
    return path


def _with_query(path: str, params: dict[str, Any] | None) -> str:
    if not params:
        return path
    sep = "&" if "?" in path else "?"
    return f"{path}{sep}{urlencode(params)}"


class GraphDeltaPuller:
    """Runs a bounded delta round against a Graph collection."""

    def __init__(
        self,
        client: Any,
        state: Optional[SyncStateStore],
        *,
        key: str,
        initial_path: str,
        initial_params: dict[str, Any] | None = None,
        page_size: int | None = None,
        max_pages: int = 5,
    ) -> None:
        self._client = client
        self._state = state
        self._key = key
        self._initial_path = initial_path
        self._initial_params = initial_params or {}
        self._page_size = page_size
        self._max_pages = max(1, max_pages)

    # -- state helpers ------------------------------------------------------

    @property
    def _link_key(self) -> str:
        return f"{self._key}:link"

    @property
    def _pending_key(self) -> str:
        return f"{self._key}:pending"

    def reset(self) -> None:
        """Drop all stored delta state (forces a fresh full round)."""
        if self._state is None:
            return
        self._state.delete(self._link_key)
        self._state.delete(self._pending_key)

    # -- fetch --------------------------------------------------------------

    def fetch(self) -> Optional[DeltaBatch]:
        """Advance the delta round by up to ``max_pages`` pages.

        Returns ``None`` when delta cannot be used (no state configured,
        or the first/continued request failed) — the caller should fall
        back to its regular pull. State is only advanced on success.
        """
        if self._state is None:
            return None

        resume = self._state.get(self._pending_key) or self._state.get(self._link_key)
        fresh_start = resume is None
        path = (
            _to_path(resume)
            if resume
            else _with_query(self._initial_path, self._initial_params)
        )

        headers: dict[str, str] | None = None
        if fresh_start and self._page_size:
            # Page-size hint must be sent on the initial call of a round.
            headers = {"Prefer": f"odata.maxpagesize={self._page_size}"}

        items: list[dict] = []
        removed: list[str] = []
        next_link: str | None = None
        fetched_any = False

        for _ in range(self._max_pages):
            if headers:
                result = self._client.get(path, headers=headers)
                headers = None
            else:
                result = self._client.get(path)

            if not isinstance(result, dict):
                # HTTP error / non-JSON / unconfigured mock → caller falls back.
                # Existing state (if any) is intentionally preserved.
                if fetched_any:
                    # Some pages landed; hand them back and keep going next cycle.
                    return self._finish(items, removed, pending=next_link, complete=False)
                return None

            fetched_any = True
            for entry in result.get("value", []) or []:
                if not isinstance(entry, dict):
                    continue
                if "@removed" in entry:
                    removed_id = entry.get("id")
                    if removed_id:
                        removed.append(str(removed_id))
                else:
                    items.append(entry)

            delta_link = result.get("@odata.deltaLink")
            if delta_link:
                self._state.set(self._link_key, delta_link)
                self._state.delete(self._pending_key)
                return self._finish(items, removed, pending=None, complete=True)

            next_link = result.get("@odata.nextLink")
            if not next_link:
                # No terminal token — treat the round as complete rather
                # than spinning forever.
                return self._finish(items, removed, pending=None, complete=True)
            path = _to_path(next_link)

        # Page budget exhausted mid-round: persist progress and continue
        # from the nextLink on the following cycle.
        return self._finish(items, removed, pending=next_link, complete=False)

    def _finish(
        self,
        items: list[dict],
        removed: list[str],
        *,
        pending: str | None,
        complete: bool,
    ) -> DeltaBatch:
        assert self._state is not None
        if pending:
            self._state.set(self._pending_key, pending)
        else:
            self._state.delete(self._pending_key)
        self._state.set(f"{self._key}:last_sync", datetime.now(timezone.utc).isoformat())
        return DeltaBatch(items=items, removed=removed, complete=complete)
