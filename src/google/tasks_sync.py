"""
Google Tasks bidirectional sync service.

Syncs tasks between the local :class:`TodoStore` and Google Tasks
using the Tasks API v1.  Supports:

- **Pull** (Google → Local): Fetch tasks, upsert into local store
- **Push** (Local → Google): Create agent-generated tasks in Google,
  and delete tasks that were deleted locally (tombstones)
- **Conflict resolution**: Timestamp-based (Google wins for human tasks,
  local wins for agent-created tasks)
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from googleapiclient.discovery import Resource

from src.core.contracts import TodoItem, TodoPriority, TodoStatus
from src.core.shutdown import is_shutdown_requested
from src.stores.todo_store import TodoStore

logger = logging.getLogger(__name__)

# External source identifier for Google Tasks
EXTERNAL_SOURCE = "google_tasks"

# Map Google Tasks priority to TodoPriority
_PRIORITY_MAP = {
    "1": TodoPriority.HIGH,
    "2": TodoPriority.MEDIUM,
    "3": TodoPriority.LOW,
    "4": TodoPriority.LOW,
}


def _http_status(exc: Exception) -> int | None:
    """Best-effort HTTP status extraction from a googleapiclient HttpError."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    resp = getattr(exc, "resp", None)
    status = getattr(resp, "status", None)
    try:
        return int(status)
    except (TypeError, ValueError):
        return None


def _google_to_todo_item(google_task: dict) -> dict[str, Any]:
    """Convert a Google Tasks resource to TodoStore kwargs."""
    # Parse due date — Google sends an explicit null when there is none
    due_str = google_task.get("due") or ""
    due_date = None
    if due_str:
        # Google Tasks due is always RFC 3339 date (YYYY-MM-DDTHH:MM:SS.sssZ)
        try:
            dt = datetime.fromisoformat(due_str.replace("Z", "+00:00"))
            due_date = dt.isoformat()
        except (ValueError, TypeError):
            due_date = due_str

    # Map status
    status_map = {
        "needsAction": TodoStatus.OPEN,
        "completed": TodoStatus.COMPLETED,
    }
    status = status_map.get(google_task.get("status", ""), TodoStatus.OPEN)

    # Parse priority
    raw_priority = google_task.get("notes", "")
    priority = TodoPriority.MEDIUM
    # Google Tasks doesn't have a native priority field; it's sometimes
    # in the notes or a custom field.  Default to MEDIUM.

    completed_at = None
    if status == TodoStatus.COMPLETED and google_task.get("completed"):
        completed_at = google_task["completed"]

    return {
        "title": google_task.get("title") or "(No title)",
        "description": google_task.get("notes") or "",
        "due_date": due_date,
        "due_date_all_day": True,
        "status": status,
        "priority": priority,
        "completed_at": completed_at,
    }


def _todo_item_to_google(item: TodoItem) -> dict[str, Any]:
    """Convert a local TodoItem to a Google Tasks resource."""
    body: dict[str, Any] = {
        "title": item.title,
    }
    if item.description:
        body["notes"] = item.description
    if item.due_date:
        # Google Tasks expects RFC 3339 date
        try:
            dt = datetime.fromisoformat(item.due_date)
            body["due"] = dt.strftime("%Y-%m-%dT00:00:00.000Z")
        except (ValueError, TypeError):
            body["due"] = item.due_date

    # Map status
    if item.status == TodoStatus.COMPLETED:
        body["status"] = "completed"
    else:
        body["status"] = "needsAction"

    return body


class GoogleTasksSync:
    """Bidirectional sync between local TodoStore and Google Tasks.

    Parameters
    ----------
    service:
        Authenticated Google Tasks API ``Resource``.
    store:
        Local :class:`TodoStore` for persistence.
    task_list_id:
        Google Tasks list ID *or display name* to sync with.
        Defaults to ``"@default"``.
    """

    external_source = EXTERNAL_SOURCE

    def __init__(
        self,
        service: Resource,
        store: TodoStore,
        task_list_id: str = "@default",
        state: Any = None,
    ) -> None:
        self._gtasks = service
        self._store = store
        self.task_list_id = task_list_id
        # Name → ID resolution (lazy, cached): task_list_id may be a list
        # display name as written in app.yaml, not just an opaque ID.
        self._resolved_list_id: str | None = None
        self._list_resolved = False
        # Optional SyncStateStore — persists the updatedMin watermark so
        # restarts only fetch tasks changed since the last clean pull.
        self._state = state

    def _list_id(self) -> str:
        """Effective Google Tasks list ID for API calls.

        ``task_list_id`` may be a list *display name* (e.g. ``Home
        Tasks``) or a raw list ID — app.yaml configs almost always use
        names, while the API needs IDs.  Names are looked up once via
        ``tasklists().list()`` and cached; ``"@default"`` is passed
        straight through.  A miss falls back to using the configured
        value as-is, so raw IDs keep working (same policy as the Drive
        ``folder_ids`` resolver).
        """
        ref = (self.task_list_id or "@default").strip()
        if ref == "@default":
            return ref
        if self._list_resolved:
            return self._resolved_list_id or ref

        resolved: str | None = None
        try:
            page_token: str | None = None
            for _ in range(5):  # page cap — covers 500 lists
                kwargs: dict[str, Any] = {"maxResults": 100}
                if page_token:
                    kwargs["pageToken"] = page_token
                result = self._gtasks.tasklists().list(**kwargs).execute()
                for task_list in result.get("items", []) or []:
                    title = str(task_list.get("title", "")).strip().casefold()
                    if task_list.get("id") and title == ref.casefold():
                        resolved = task_list["id"]
                        break
                token = result.get("nextPageToken")
                # isinstance guard: never follow a non-string page token
                if resolved or not isinstance(token, str) or not token:
                    break
                page_token = token
        except Exception as exc:
            logger.warning("Could not resolve Google Tasks list %r: %s", ref, exc)

        if resolved:
            if resolved != ref:
                logger.info("Google Tasks list %r -> %s", ref, resolved)
        else:
            logger.warning(
                "No Google Tasks list named %r — using the value as a list ID",
                ref,
            )
        self._resolved_list_id = resolved
        self._list_resolved = True
        return resolved or ref

    # -- pull (Google → Local) ---------------------------------------------

    def pull(self, updated_min: str | None = None) -> dict[str, int]:
        """Fetch tasks from Google Tasks and upsert into local store.

        Parameters
        ----------
        updated_min:
            ISO datetime — only fetch tasks updated after this time.
            If ``None``, fetches all tasks.

        Returns
        -------
        Dict with counts: ``{"added": N, "updated": N, "deleted": N, "errors": N}``.
        """
        stats = {"added": 0, "updated": 0, "deleted": 0, "errors": 0}
        page_token = None

        # Phase 1 watermark: resume after the last clean pull so restarts
        # only fetch what changed.  Captured BEFORE the pull so updates
        # landing while we fetch are picked up next cycle.
        if updated_min is None and self._state is not None:
            updated_min = self._state.get("google_tasks:updated_min")
        watermark = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        try:
            while True:
                if is_shutdown_requested():
                    # Return from inside `try` so the `else` clause (which
                    # advances the updatedMin watermark) never runs — an
                    # interrupted pull must be retried in full next cycle.
                    logger.info("Google Tasks pull stopped — shutdown requested")
                    return stats
                kwargs: dict[str, Any] = {
                    "tasklist": self._list_id(),
                    "maxResults": 100,
                    "showCompleted": True,
                    "showHidden": True,
                    "showDeleted": True,  # surface deletions for local cleanup
                }
                if page_token:
                    kwargs["pageToken"] = page_token
                if updated_min:
                    kwargs["updatedMin"] = updated_min

                result = self._gtasks.tasks().list(**kwargs).execute()

                for google_task in result.get("items", []):
                    google_id = google_task.get("id")
                    if not google_id:
                        stats["errors"] += 1
                        continue

                    try:
                        # Handle deleted tasks
                        if google_task.get("deleted"):
                            existing = self._store.find_by_external_id(
                                google_id, EXTERNAL_SOURCE
                            )
                            if existing:
                                # Upstream already knows — no tombstone needed.
                                self._store.delete(existing.todo_id, tombstone=False)
                                stats["deleted"] += 1
                            continue

                        fields = _google_to_todo_item(google_task)
                        existing = self._store.find_by_external_id(
                            google_id, EXTERNAL_SOURCE
                        )

                        if existing:
                            if self._store.is_dirty(existing.todo_id):
                                # Local edit still waiting for its push — keep
                                # it; the next pull catches up afterwards.
                                continue
                            # Conflict resolution: Google wins for all tasks
                            # Remove completed_at from fields since TodoStore.create() doesn't accept it
                            update_fields = {k: v for k, v in fields.items() if k != "completed_at"}
                            saved = self._store.update(existing.todo_id, **update_fields)
                            if saved:
                                # Remote data — don't echo it straight back.
                                self._store.mark_pushed(saved.todo_id, saved.updated_at)
                            stats["updated"] += 1
                        else:
                            # Remove completed_at from fields since TodoStore.create() doesn't accept it
                            create_fields = {k: v for k, v in fields.items() if k != "completed_at"}
                            self._store.create(
                                external_id=google_id,
                                external_source=EXTERNAL_SOURCE,
                                **create_fields,
                            )
                            stats["added"] += 1

                    except Exception as exc:
                        logger.warning(
                            "Failed to sync Google task %s: %s", google_id, exc
                        )
                        stats["errors"] += 1

                page_token = result.get("nextPageToken")
                if not page_token:
                    break

        except Exception as exc:
            logger.error("Google Tasks pull failed: %s", exc)
            stats["errors"] += 1
        else:
            # Only advance the watermark after a clean pull — a failed
            # cycle is retried in full next time.
            if self._state is not None:
                self._state.set("google_tasks:updated_min", watermark)

        logger.info(
            "Google Tasks pull: +%d ~%d -%d !%d",
            stats["added"], stats["updated"], stats["deleted"], stats["errors"],
        )
        return stats

    # -- push (Local → Google) ---------------------------------------------

    def push(
        self,
        items: list[TodoItem] | None = None,
        *,
        tasklist_id: str | None = None,
    ) -> dict[str, int]:
        """Push local tasks to Google Tasks.

        Parameters
        ----------
        items:
            Specific items to push.  If ``None``, pushes every local
            user-scoped todo not yet owned by a provider
            (:meth:`TodoStore.list_pending_push` — system items excluded).
        tasklist_id:
            Google Tasks list to push into.  Set by the push router when a
            todo names a target list (``target_list='Shopping'``); falls
            back to the configured ``task_list_id``.

        Notes
        -----
        Pending local deletions (tombstones recorded by
        :meth:`TodoStore.delete`) are always flushed first, so tasks
        deleted in the UI/skills are deleted in Google Tasks as well.

        Returns
        -------
        Dict with counts: ``{"created": N, "updated": N, "deleted": N, "errors": N}``.
        """
        stats = {"created": 0, "updated": 0, "deleted": 0, "errors": 0}

        self._push_deletions(stats)

        if items is None:
            items = self._store.list_pending_push()

        target_list = tasklist_id or self._list_id()

        for item in items:
            try:
                body = _todo_item_to_google(item)

                if item.external_id:
                    # Capture before the call: an edit made while the PATCH
                    # is in flight must keep the row dirty for next cycle.
                    pushed_at = item.updated_at
                    self._gtasks.tasks().patch(
                        tasklist=target_list,
                        task=item.external_id,
                        body=body,
                    ).execute()
                    self._store.mark_pushed(item.todo_id, pushed_at)
                    stats["updated"] += 1
                else:
                    result = (
                        self._gtasks.tasks()
                        .insert(tasklist=target_list, body=body)
                        .execute()
                    )
                    saved = self._store.update(
                        item.todo_id,
                        external_id=result.get("id"),
                        external_source=EXTERNAL_SOURCE,
                    )
                    if saved:
                        self._store.mark_pushed(saved.todo_id, saved.updated_at)
                    stats["created"] += 1

            except Exception as exc:
                logger.warning(
                    "Failed to push todo %s to Google Tasks: %s",
                    item.todo_id, exc,
                )
                stats["errors"] += 1

        logger.info(
            "Google Tasks push: +%d ^%d -%d !%d",
            stats["created"], stats["updated"], stats["deleted"], stats["errors"],
        )
        return stats

    def _push_deletions(self, stats: dict[str, int]) -> None:
        """Delete locally-deleted tasks in Google Tasks (tombstone flush).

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
                self._gtasks.tasks().delete(
                    tasklist=self._list_id(),
                    task=tomb["external_id"],
                ).execute()
            except Exception as exc:
                if _http_status(exc) not in (404, 410):
                    logger.warning(
                        "Failed to delete todo %s from Google Tasks: %s",
                        tomb["todo_id"],
                        exc,
                    )
                    stats["errors"] += 1
                    continue  # keep the tombstone, retry next cycle
            self._store.drop_tombstone(tomb["todo_id"])
            stats["deleted"] += 1

    # -- bidirectional sync -------------------------------------------------

    def sync(self, updated_min: str | None = None) -> dict[str, Any]:
        """Run a full bidirectional sync.

        1. Pull changes from Google → local
        2. Push new local tasks → Google

        Returns combined stats from both operations.
        """
        pull_stats = self.pull(updated_min=updated_min)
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
        """Return the ID of the task list with this display name, creating it.

        The first list whose title matches (case-insensitive) wins, so a
        name present on several lists resolves deterministically; if no
        list has the name it is created here.
        """
        wanted = str(title).strip().casefold()
        for task_list in self.list_task_lists():
            if str(task_list.get("title", "")).strip().casefold() == wanted:
                return task_list["id"]

        created = self._gtasks.tasklists().insert(body={"title": title}).execute()
        list_id = created.get("id") if isinstance(created, dict) else None
        if not list_id:
            raise RuntimeError(f"Google Tasks could not create list {title!r}")
        logger.info("Created Google Tasks list %r -> %s", title, list_id)
        return list_id

    def list_task_lists(self) -> list[dict[str, str]]:
        """List available Google Tasks lists."""
        try:
            result = self._gtasks.tasklists().list().execute()
            return [
                {"id": tl.get("id", ""), "title": tl.get("title", "")}
                for tl in result.get("items", [])
            ]
        except Exception as exc:
            logger.error("Failed to list Google task lists: %s", exc)
            return []

    def get_sync_state(self) -> dict[str, Any]:
        """Return current sync state for monitoring."""
        return {
            "task_list_id": self.task_list_id,
            "local_todos": self._store.count(),
            "google_source_todos": len(
                self._store.list_by_external_source(EXTERNAL_SOURCE)
            ),
        }
