"""Push router: flush local rows to providers, routing todos by list name.

Two different routing rules live here, both driven by ``scope='user'``
(system rows never leave SQLite — :meth:`TodoStore.list_pending_push`
and :meth:`CalendarStore.list_pending_push` already filter them out):

**Todos → by list name, across providers.**
A todo that names ``target_list='Shopping'`` lands wherever a list called
"Shopping" already lives — Google, Microsoft, or Todoist — and a provider is
only used when it actually has that list. The agreed resolution rules:

1. Providers are searched in registration order (Google, Microsoft, then
   Todoist), so the same name always resolves the same way.
2. The **first** list whose name matches (case-insensitive) wins, even if
   another provider (or the same one) has a duplicate.
3. If **no** provider has a list by that name, it is created on the
   **first** provider.
4. A todo with no ``target_list`` goes to the first provider's own
   configured default list.

**Calendar → first provider.**
There is one configured calendar per provider, so every pending event goes
to the first registered calendar provider; the rest are still called each
cycle (with nothing to push) so their deletion tombstones flush.

Each provider's ``push()`` runs once per cycle even when it has no items,
which keeps tombstone (upstream deletion) flushing on the normal cadence.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Default cadence — app.yaml ``background_sync.push_interval_minutes``
# (BackgroundSyncConfig) overrides this at scheduling time; see
# main._init_local_sync.
PUSH_INTERVAL_MINUTES = 2


class PushRouter:
    """Route local ``scope='user'`` rows to the right provider."""

    def __init__(self, calendar_store: Any, todo_store: Any) -> None:
        self._calendar_store = calendar_store
        self._todo_store = todo_store
        self._task_providers: list[Any] = []
        self._calendar_providers: list[Any] = []

    # -- registration -------------------------------------------------------

    def add_task_provider(self, sync: Any) -> None:
        """Register a task provider (Google Tasks, Microsoft To-Do, or Todoist)."""
        if sync is not None and sync not in self._task_providers:
            self._task_providers.append(sync)
            logger.info(
                "Push router: task provider %s registered", type(sync).__name__
            )

    def add_calendar_provider(self, sync: Any) -> None:
        """Register a calendar provider (Google/Outlook CalendarSync)."""
        if sync is not None and sync not in self._calendar_providers:
            self._calendar_providers.append(sync)
            logger.info(
                "Push router: calendar provider %s registered",
                type(sync).__name__,
            )

    @property
    def task_providers(self) -> list[Any]:
        return list(self._task_providers)

    @property
    def calendar_providers(self) -> list[Any]:
        return list(self._calendar_providers)

    # -- entry point --------------------------------------------------------

    def push_all(self) -> dict[str, Any]:
        """Flush pending todos and calendar events.  Never raises."""
        result: dict[str, Any] = {}
        try:
            result["todos"] = self.push_todos()
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("Todo push cycle failed: %s", exc)
            result["todos"] = {"created": 0, "updated": 0, "deleted": 0, "errors": 1}
        try:
            result["calendar"] = self.push_calendar()
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("Calendar push cycle failed: %s", exc)
            result["calendar"] = {"created": 0, "updated": 0, "deleted": 0, "errors": 1}
        return result

    # -- todos ---------------------------------------------------------------

    def push_todos(self) -> dict[str, int]:
        """Push pending todos, grouped by (provider, target task list)."""
        stats = {"created": 0, "updated": 0, "deleted": 0, "errors": 0}
        if not self._task_providers:
            return stats

        pending = self._todo_store.list_pending_push()

        # One list snapshot per provider per cycle — resolution must not
        # re-query the API for every todo.
        snapshots: list[tuple[Any, list[dict]]] = []
        for provider in self._task_providers:
            try:
                lists = provider.list_task_lists() or []
            except Exception as exc:
                logger.warning(
                    "Could not list task lists on %s: %s",
                    type(provider).__name__,
                    exc,
                )
                lists = []
            snapshots.append((provider, lists))

        # group by (provider index, list id) — list id None = provider default
        groups: dict[tuple[int, str | None], list[Any]] = {}
        for item in pending:
            try:
                owner = self._owner_index(item, snapshots)
                if owner is None:
                    idx, list_id = self._resolve_target(item, snapshots)
                else:
                    # Row already lives in a provider's list: send it back
                    # there (never to another provider — that would fork it).
                    idx, list_id = owner, self._owned_list_id(owner, item, snapshots)
            except Exception as exc:
                logger.warning(
                    "No task list target for todo %s (%s): %s",
                    item.todo_id,
                    item.target_list or "<default>",
                    exc,
                )
                stats["errors"] += 1
                continue
            groups.setdefault((idx, list_id), []).append(item)

        # Every provider gets a push() call each cycle: empty groups still
        # flush that provider's deletion tombstones.
        for idx, (provider, _) in enumerate(snapshots):
            for (g_idx, list_id), items in groups.items():
                if g_idx != idx:
                    continue
                stats = _merge(stats, provider.push(items, tasklist_id=list_id))
            if not any(g_idx == idx for g_idx, _ in groups):
                stats = _merge(stats, provider.push([]))

        return stats

    def _resolve_target(
        self, item: Any, snapshots: list[tuple[Any, list[dict]]]
    ) -> tuple[int, str | None]:
        """Return ``(provider index, list id)`` for one todo.

        ``target_list`` unset → the first provider's own default list
        (``list_id=None`` lets it use its configured ``task_list_id``).
        """
        title = (item.target_list or "").strip()
        if not title:
            return 0, None

        wanted = title.casefold()
        for idx, (provider, lists) in enumerate(snapshots):
            for task_list in lists:
                name = task_list.get("title") or task_list.get("name") or ""
                if str(name).strip().casefold() == wanted and task_list.get("id"):
                    return idx, task_list["id"]

        # No provider has it → create it on the first one.
        if not snapshots:
            raise RuntimeError("no task provider registered")
        provider, _ = snapshots[0]
        return 0, provider.ensure_task_list(title)

    def _owner_index(
        self, item: Any, snapshots: list[tuple[Any, list[dict]]]
    ) -> int | None:
        """Index of the provider that owns ``item``, or ``None`` if unowned.

        Ownership comes from ``external_source`` (each sync class exposes
        ``external_source``) so a dirty row is patched by the provider that
        created it instead of being duplicated onto another provider.
        """
        source = getattr(item, "external_source", None)
        if not getattr(item, "external_id", None) or not source:
            return None
        if source == "internal":
            return None
        for idx, (provider, _) in enumerate(snapshots):
            if getattr(provider, "external_source", None) == source:
                return idx
        return None

    def _owned_list_id(
        self, idx: int, item: Any, snapshots: list[tuple[Any, list[dict]]]
    ) -> str | None:
        """Target list for a row the provider already owns.

        ``None`` lets the provider use its configured list (where the pull
        found the row in the first place); a named ``target_list`` only
        wins when that list exists on this provider.
        """
        title = (item.target_list or "").strip()
        if not title:
            return None
        _, lists = snapshots[idx]
        wanted = title.casefold()
        for task_list in lists:
            name = task_list.get("title") or task_list.get("name") or ""
            if str(name).strip().casefold() == wanted and task_list.get("id"):
                return task_list["id"]
        return None

    # -- calendar ------------------------------------------------------------

    def push_calendar(self) -> dict[str, int]:
        """Push pending events to the first calendar provider only."""
        stats = {"created": 0, "updated": 0, "deleted": 0, "errors": 0}
        if not self._calendar_providers:
            return stats

        pending = self._calendar_store.list_pending_push()

        def owned(event: Any) -> bool:
            return bool(getattr(event, "external_id", None)) and bool(
                getattr(event, "external_source", None)
            ) and event.external_source != "internal"

        for idx, provider in enumerate(self._calendar_providers):
            # Deterministic ownership: the first provider adopts every
            # unowned event, while rows another provider already owns go
            # back to that provider only (never duplicated elsewhere).
            # Every provider still gets a push() call so its tombstones flush.
            source = getattr(provider, "external_source", None)
            if idx == 0:
                events = [
                    e for e in pending if not owned(e) or e.external_source == source
                ]
            else:
                events = [
                    e for e in pending if owned(e) and e.external_source == source
                ]
            try:
                stats = _merge(stats, provider.push(events=events))
            except Exception as exc:
                logger.warning(
                    "Calendar push to %s failed: %s",
                    type(provider).__name__,
                    exc,
                )
                stats["errors"] += 1
        return stats


def _merge(total: dict[str, int], part: dict[str, int] | None) -> dict[str, int]:
    """Add another provider's stats into the running totals."""
    if not part:
        return total
    for key in ("created", "updated", "deleted", "errors"):
        total[key] = total.get(key, 0) + int(part.get(key, 0) or 0)
    return total
