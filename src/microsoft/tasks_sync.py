"""
Microsoft To-Do bidirectional sync via Microsoft Graph API.

Syncs tasks between the local :class:`TodoStore` and Microsoft To-Do
using the Graph API ``/me/todo/lists`` endpoint.

Supports:

- **Pull** (Graph → Local): Fetch tasks, upsert into local store
- **Push** (Local → Graph): Create agent-generated tasks in Microsoft To-Do,
  and delete tasks that were deleted locally (tombstones)
- **Conflict resolution**: Timestamp-based (Graph wins for human tasks,
  local wins for agent-created tasks)

Works with personal Microsoft accounts (no business/school tenant needed).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from src.core.contracts import TodoItem, TodoPriority, TodoStatus
from src.stores.todo_store import TodoStore
from src.microsoft.client import MicrosoftGraphClient

logger = logging.getLogger(__name__)

# External source identifier for Microsoft To-Do
EXTERNAL_SOURCE = "ms_todo"


def _http_status(exc: Exception) -> int | None:
    """Best-effort HTTP status extraction from an HTTP client error."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    resp = getattr(exc, "resp", None)
    status = getattr(resp, "status", None)
    try:
        return int(status)
    except (TypeError, ValueError):
        return None


def _graph_task_to_todo(task: dict) -> dict[str, Any]:
    """Convert a Graph API task to TodoStore kwargs."""
    # Parse due date — Graph sends an explicit null for "no due date"
    due = task.get("dueDateTime") or {}
    due_date = due.get("dateTime", None)

    # Map status — Graph's todoTask exposes `status` ("completed",
    # "notStarted", …).  `isCompleted` is not a valid property: it 400s on
    # $select and PATCH, and is only tolerated here for legacy data.
    if "status" in task:
        is_completed = str(task["status"]).lower() == "completed"
    else:
        is_completed = bool(task.get("isCompleted", False))
    status = TodoStatus.COMPLETED if is_completed else TodoStatus.OPEN

    completed_at = None
    if is_completed and task.get("completedDateTime"):
        completed_at = task["completedDateTime"].get("dateTime")

    return {
        "title": task.get("title") or "(No title)",
        "description": (task.get("body") or {}).get("content") or "",
        "due_date": due_date,
        "due_date_all_day": True,
        "status": status,
        "priority": TodoPriority.MEDIUM,  # Graph uses importance, map later
        "completed_at": completed_at,
    }


def _todo_item_to_graph(item: TodoItem) -> dict[str, Any]:
    """Convert a local TodoItem to a Graph API task resource."""
    body: dict[str, Any] = {
        "title": item.title,
    }
    if item.description:
        body["body"] = {"content": item.description, "contentType": "text"}
    if item.due_date:
        body["dueDateTime"] = {
            "dateTime": item.due_date,
            "timeZone": "UTC",
        }
    # Graph's todoTask takes `status` (taskStatus enum), never `isCompleted`.
    body["status"] = (
        "completed" if item.status == TodoStatus.COMPLETED else "notStarted"
    )

    return body


class OutlookTasksSync:
    """Bidirectional sync between local TodoStore and Microsoft To-Do.

    Parameters
    ----------
    client:
        Authenticated :class:`MicrosoftGraphClient`.
    store:
        Local :class:`TodoStore` for persistence.
    task_list_id:
        Microsoft To-Do list ID.  Defaults to ``"@default"``
        (the user's primary list).
    """

    external_source = EXTERNAL_SOURCE

    def __init__(
        self,
        client: MicrosoftGraphClient,
        store: TodoStore,
        task_list_id: str | None = None,
        state: Any = None,
    ) -> None:
        self._graph = client
        self._store = store
        self._task_list_id: str | None = task_list_id
        # Name → ID resolution (lazy, cached): task_list_id may be a list
        # display name as written in app.yaml, not just a list ID.
        self._resolved_list_id: str | None = None
        self._list_resolved = False
        # Optional SyncStateStore — persisted tasks deltaLink for Phase 1
        # catch-up (None = lastModified-window pull fallback, e.g. tests).
        self._state = state

    def _resolve_default_list_id(self) -> str:
        """Get the default task list ID if not configured."""
        if self._task_list_id and self._task_list_id != "@default":
            return self._task_list_id

        result = self._graph.get("/me/todo/lists")
        if result and result.get("value"):
            self._task_list_id = result["value"][0].get("id", "@default")
            return self._task_list_id

        return "@default"

    def _list_id(self) -> str:
        """Effective To-Do list ID for API calls.

        ``task_list_id`` may be a list *display name* (resolved once via
        ``/me/todo/lists`` and cached), a raw list ID, or ``"@default"``/
        empty (the default list).  A miss falls back to the configured
        value as-is — the same policy as Google's ``_list_id()``.
        """
        if self._list_resolved:
            return self._resolved_list_id or "@default"

        ref = (self._task_list_id or "@default").strip()
        if ref in ("", "@default"):
            # Configured default → the account's first list (cached).
            default_id = self._resolve_default_list_id()
            self._resolved_list_id = default_id
            self._list_resolved = True
            return default_id

        resolved: str | None = None
        try:
            wanted = ref.casefold()
            for task_list in self.list_task_lists():
                name = task_list.get("title") or task_list.get("name") or ""
                if str(name).strip().casefold() == wanted and task_list.get("id"):
                    resolved = task_list["id"]
                    break
        except Exception as exc:
            logger.warning("Could not resolve MS To-Do list %r: %s", ref, exc)

        if resolved:
            if resolved != ref:
                logger.info("MS To-Do list %r -> %s", ref, resolved)
        else:
            logger.warning(
                "No MS To-Do list named %r — using the value as a list id", ref
            )
        self._resolved_list_id = resolved
        self._list_resolved = True
        return resolved or ref

    def _list_path(self) -> str:
        """Get the Graph API path for the task list."""
        return f"/me/todo/lists/{self._list_id()}/tasks"

    # -- pull (Graph → Local) -----------------------------------------------

    def pull(self, last_modified: str | None = None) -> dict[str, int]:
        """Fetch tasks from Microsoft To-Do and upsert into local store.

        Phase 1 (catch-up / cheap polling) tiers:

        1. Stored ``tasks/delta`` link → only tasks changed since the last
           cycle, including ``@removed`` deletions.
        2. No state / delta unavailable → lastModified-window pull below.

        Parameters
        ----------
        last_modified:
            ISO datetime — only fetch tasks modified after this time.

        Returns
        -------
        Dict with counts: ``{"added": N, "updated": N, "deleted": N, "errors": N}``.
        """
        stats = {"added": 0, "updated": 0, "deleted": 0, "errors": 0}

        try:
            tasks, removed_ids = self._fetch_tasks(last_modified)

            # Apply deletions first so an item both changed and removed in
            # one round ends up removed.
            for graph_id in removed_ids:
                try:
                    existing = self._store.find_by_external_id(
                        graph_id, EXTERNAL_SOURCE
                    )
                    if existing:
                        # Upstream already knows — no tombstone needed.
                        self._store.delete(existing.todo_id, tombstone=False)
                        stats["deleted"] += 1
                except Exception as exc:
                    logger.warning(
                        "Failed to apply removal of MS To-Do task %s: %s",
                        graph_id, exc,
                    )
                    stats["errors"] += 1

            for graph_task in tasks:
                graph_id = graph_task.get("id")
                if not graph_id:
                    stats["errors"] += 1
                    continue

                try:
                    # Skip deleted tasks (they won't appear in normal listing)
                    if graph_task.get("isDeleted"):
                        existing = self._store.find_by_external_id(
                            graph_id, EXTERNAL_SOURCE
                        )
                        if existing:
                            # Upstream already knows — no tombstone needed.
                            self._store.delete(existing.todo_id, tombstone=False)
                            stats["deleted"] += 1
                        continue

                    fields = _graph_task_to_todo(graph_task)
                    existing = self._store.find_by_external_id(
                        graph_id, EXTERNAL_SOURCE
                    )

                    if existing:
                        if self._store.is_dirty(existing.todo_id):
                            # Local edit still waiting for its push — keep it.
                            # Once the push confirms, the next pull catches up.
                            continue
                        # Remove completed_at from update fields
                        update_fields = {k: v for k, v in fields.items() if k != "completed_at"}
                        saved = self._store.update(existing.todo_id, **update_fields)
                        if saved:
                            # Remote data — mark clean so it isn't echoed back.
                            self._store.mark_pushed(saved.todo_id, saved.updated_at)
                        stats["updated"] += 1
                    else:
                        # Remove completed_at from create fields
                        create_fields = {k: v for k, v in fields.items() if k != "completed_at"}
                        self._store.create(
                            external_id=graph_id,
                            external_source=EXTERNAL_SOURCE,
                            **create_fields,
                        )
                        stats["added"] += 1

                except Exception as exc:
                    logger.warning(
                        "Failed to sync MS To-Do task %s: %s", graph_id, exc
                    )
                    stats["errors"] += 1

        except Exception as exc:
            logger.error("MS To-Do pull failed: %s", exc)
            stats["errors"] += 1

        logger.info(
            "MS To-Do pull: +%d ~%d -%d !%d",
            stats["added"], stats["updated"], stats["deleted"], stats["errors"],
        )
        return stats

    def _fetch_tasks(
        self, last_modified: str | None = None
    ) -> tuple[list[dict], list[str]]:
        """Tier 1: Graph tasks delta.  Tier 2: lastModified-window pull."""
        # Deliberately NO $select: Graph's To-Do backend rejects
        # `$select=title` with 400 invalidRequest (RequestBroker--ParseUri) —
        # deterministic on both /tasks and /tasks/delta — and a task without
        # its title is useless anyway, so pull the full (small) task objects.
        if self._state is not None:
            from src.microsoft.delta import GraphDeltaPuller

            # A deltaLink is bound to the list it was fetched from, so scope
            # the state key per list.  Reusing a link saved for a different
            # task_list_id returns *that* list's state (often empty) and the
            # configured list is never queried — a silent "+0 ~0 -0" sync.
            list_id = self._list_id()
            batch = GraphDeltaPuller(
                self._graph,
                self._state,
                key=f"ms_tasks:{list_id}",
                initial_path=f"{self._list_path()}/delta",
                page_size=100,
                max_pages=5,
            ).fetch()
            if batch is not None:
                return batch.items, batch.removed

        params: dict = {"$top": 100}
        if last_modified:
            params["$filter"] = f"lastModifiedDateTime ge {last_modified}"

        tasks = self._graph.get_all_pages(self._list_path(), params=params)
        return tasks, []

    # -- push (Local → Graph) -----------------------------------------------

    def push(
        self,
        items: list[TodoItem] | None = None,
        *,
        tasklist_id: str | None = None,
    ) -> dict[str, int]:
        """Push local tasks to Microsoft To-Do.

        Parameters
        ----------
        items:
            Specific items to push.  If ``None``, pushes every local
            user-scoped todo not yet owned by a provider
            (:meth:`TodoStore.list_pending_push` — system items excluded).
        tasklist_id:
            To-Do list to push into.  Set by the push router when a todo
            names a target list (``target_list='Shopping'``); falls back
            to the configured ``task_list_id``.

        Notes
        -----
        Pending local deletions (tombstones recorded by
        :meth:`TodoStore.delete`) are always flushed first, so tasks
        deleted in the UI/skills are deleted in Microsoft To-Do too.

        Returns
        -------
        Dict with counts: ``{"created": N, "updated": N, "deleted": N, "errors": N}``.
        """
        stats = {"created": 0, "updated": 0, "deleted": 0, "errors": 0}

        self._push_deletions(stats)

        if items is None:
            items = self._store.list_pending_push()

        base = (
            f"/me/todo/lists/{tasklist_id}/tasks"
            if tasklist_id
            else self._list_path()
        )

        for item in items:
            try:
                body = _todo_item_to_graph(item)

                if item.external_id:
                    # Capture before the call: an edit made while the PATCH
                    # is in flight must keep the row dirty for next cycle.
                    pushed_at = item.updated_at
                    self._graph.patch(
                        f"{base}/{item.external_id}",
                        json=body,
                    )
                    self._store.mark_pushed(item.todo_id, pushed_at)
                    stats["updated"] += 1
                else:
                    result = self._graph.post(base, json=body)
                    if result and "id" in result:
                        saved = self._store.update(
                            item.todo_id,
                            external_id=result["id"],
                            external_source=EXTERNAL_SOURCE,
                        )
                        if saved:
                            self._store.mark_pushed(saved.todo_id, saved.updated_at)
                        stats["created"] += 1
                    else:
                        stats["errors"] += 1

            except Exception as exc:
                logger.warning(
                    "Failed to push todo %s to MS To-Do: %s",
                    item.todo_id, exc,
                )
                stats["errors"] += 1

        logger.info(
            "MS To-Do push: +%d ^%d -%d !%d",
            stats["created"], stats["updated"], stats["deleted"], stats["errors"],
        )
        return stats

    def _push_deletions(self, stats: dict[str, int]) -> None:
        """Delete locally-deleted tasks in Microsoft To-Do (tombstone flush).

        Failures keep the tombstone so the next sync cycle retries;
        a 404/410 means the task is already gone upstream.
        """
        for tomb in self._store.list_tombstones(EXTERNAL_SOURCE):
            # A task that reappeared locally (edited upstream after it was
            # deleted here) must not survive its own deletion.
            resurrected = self._store.find_by_external_id(
                tomb["external_id"], EXTERNAL_SOURCE
            )
            if resurrected:
                self._store.delete(resurrected.todo_id, tombstone=False)

            try:
                self._graph.delete(
                    f"{self._list_path()}/{tomb['external_id']}",
                    strict=True,
                )
            except Exception as exc:
                if _http_status(exc) not in (404, 410):
                    logger.warning(
                        "Failed to delete todo %s from MS To-Do: %s",
                        tomb["todo_id"],
                        exc,
                    )
                    stats["errors"] += 1
                    continue  # keep the tombstone, retry next cycle
            self._store.drop_tombstone(tomb["todo_id"])
            stats["deleted"] += 1

    # -- bidirectional sync -------------------------------------------------

    def sync(self, last_modified: str | None = None) -> dict[str, Any]:
        """Run a full bidirectional sync."""
        pull_stats = self.pull(last_modified=last_modified)
        push_stats = self.push()

        return {
            "pull": pull_stats,
            "push": push_stats,
            "total_added": pull_stats.get("added", 0) + push_stats.get("created", 0),
            "total_updated": pull_stats.get("updated", 0) + push_stats.get("updated", 0),
            "total_deleted": pull_stats.get("deleted", 0) + push_stats.get("deleted", 0),
            "total_errors": pull_stats.get("errors", 0) + push_stats.get("errors", 0),
        }

    # -- utilities ----------------------------------------------------------

    def ensure_task_list(self, title: str) -> str:
        """Return the ID of the To-Do list with this display name, creating it.

        The first list whose name matches (case-insensitive) wins, so a
        name present on several lists resolves deterministically; if no
        list has the name it is created here.
        """
        wanted = str(title).strip().casefold()
        for task_list in self.list_task_lists():
            name = task_list.get("title") or task_list.get("name") or ""
            if str(name).strip().casefold() == wanted:
                return task_list["id"]

        created = self._graph.post(
            "/me/todo/lists", json={"displayName": title}, strict=True
        )
        list_id = created.get("id") if isinstance(created, dict) else None
        if not list_id:
            raise RuntimeError(f"MS To-Do could not create list {title!r}")
        logger.info("Created MS To-Do list %r -> %s", title, list_id)
        return list_id

    def list_task_lists(self) -> list[dict[str, str]]:
        """List available Microsoft To-Do lists."""
        result = self._graph.get("/me/todo/lists")
        if result is None:
            return []
        return [
            {"id": tl.get("id", ""), "name": tl.get("displayName", "")}
            for tl in result.get("value", [])
        ]

    def get_sync_state(self) -> dict[str, Any]:
        """Return current sync state for monitoring."""
        return {
            "task_list_id": self._task_list_id,
            "local_todos": self._store.count(),
            "ms_source_todos": len(
                self._store.list_by_external_source(EXTERNAL_SOURCE)
            ),
        }
