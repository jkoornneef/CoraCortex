"""Bidirectional sync between the local TodoStore and Todoist."""

from __future__ import annotations

import logging
import threading
import uuid
from typing import Any

from src.core.contracts import TodoItem, TodoPriority, TodoStatus
from src.stores.todo_store import TodoStore

logger = logging.getLogger(__name__)

EXTERNAL_SOURCE = "todoist"

_PRIORITY_FROM_TODOIST = {
    1: TodoPriority.MEDIUM,
    2: TodoPriority.LOW,
    3: TodoPriority.HIGH,
    4: TodoPriority.URGENT,
}
_PRIORITY_TO_TODOIST = {
    TodoPriority.LOW: 2,
    TodoPriority.MEDIUM: 1,
    TodoPriority.HIGH: 3,
    TodoPriority.URGENT: 4,
}


def _todoist_to_fields(
    task: dict[str, Any], project_names: dict[str, str]
) -> dict[str, Any]:
    due = task.get("due") or {}
    if not isinstance(due, dict):
        due = {}
    due_datetime = due.get("datetime")
    due_date = due_datetime or due.get("date")
    project_id = str(task.get("project_id") or "")
    checked = bool(task.get("checked", False))
    try:
        priority = int(task.get("priority", 1))
    except (TypeError, ValueError):
        priority = 1

    return {
        "title": task.get("content") or "(No title)",
        "description": task.get("description") or "",
        "due_date": due_date,
        "due_date_all_day": not bool(due_datetime),
        "status": TodoStatus.COMPLETED if checked else TodoStatus.OPEN,
        "priority": _PRIORITY_FROM_TODOIST.get(priority, TodoPriority.MEDIUM),
        "tags": tuple(task.get("labels") or ()),
        "target_list": project_names.get(project_id),
        "completed_at": task.get("completed_at") if checked else None,
    }


def _todo_item_to_args(item: TodoItem, project_id: str | None) -> dict[str, Any]:
    args: dict[str, Any] = {
        "content": item.title,
        "description": item.description,
        "priority": _PRIORITY_TO_TODOIST.get(item.priority, 1),
        "labels": list(item.tags),
    }
    if item.due_date:
        if item.due_date_all_day:
            args["due"] = {"date": item.due_date[:10]}
        else:
            args["due"] = {"datetime": item.due_date}
    else:
        args["due"] = None
    if project_id:
        args["project_id"] = project_id
    return args


def _same_todo_content(left: TodoItem, right: TodoItem) -> bool:
    """Compare persisted task fields while ignoring provider metadata."""
    fields = (
        "title",
        "description",
        "priority",
        "status",
        "due_date",
        "due_date_all_day",
        "tags",
        "target_list",
    )
    return all(getattr(left, field) == getattr(right, field) for field in fields)


def _command_uuid(todo_id: str, action: str, timestamp: str) -> str:
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"coracortex:todoist:{todo_id}:{action}:{timestamp}",
        )
    )


class TodoistTasksSync:
    """Synchronize local to-dos with Todoist's Sync API."""

    external_source = EXTERNAL_SOURCE
    _SYNC_STATE_KEY = "todoist:sync_token"

    def __init__(
        self,
        client: Any,
        store: TodoStore,
        *,
        project_id: str = "",
        state: Any = None,
    ) -> None:
        self._client = client
        self._store = store
        self.project_id = project_id.strip()
        self._state = state
        self._sync_lock = threading.RLock()

    def pull(self) -> dict[str, int]:
        """Apply incremental Todoist task changes to the local store."""
        stats = {"added": 0, "updated": 0, "deleted": 0, "errors": 0}
        with self._sync_lock:
            previous_token = (
                self._state.get(self._SYNC_STATE_KEY)
                if self._state is not None
                else None
            )
            try:
                batch = self._client.sync(
                    sync_token=previous_token or "*",
                    resource_types=["items", "projects"],
                )
                sync_token = batch.get("sync_token")
                if not isinstance(sync_token, str) or not sync_token:
                    raise ValueError("Todoist Sync API did not return a sync token")

                projects = self._client.list_projects()
                project_names = {
                    str(project["id"]): str(project.get("name") or "")
                    for project in projects
                    if project.get("id")
                }
                tasks = batch.get("items", [])
                if not isinstance(tasks, list):
                    raise ValueError("Todoist Sync API returned invalid task data")

                for task in tasks:
                    if not isinstance(task, dict) or not task.get("id"):
                        stats["errors"] += 1
                        continue
                    external_id = str(task["id"])
                    try:
                        existing = self._store.find_by_external_id(
                            external_id, EXTERNAL_SOURCE
                        )
                        if task.get("is_deleted"):
                            if existing:
                                self._store.delete(existing.todo_id, tombstone=False)
                                stats["deleted"] += 1
                            continue

                        fields = _todoist_to_fields(task, project_names)
                        if existing:
                            if self._store.is_dirty(existing.todo_id):
                                continue
                            self._store.update(existing.todo_id, **fields)
                            saved = self._store.get(existing.todo_id)
                            if saved:
                                self._store.mark_pushed(saved.todo_id, saved.updated_at)
                            stats["updated"] += 1
                        else:
                            completed_at = fields.pop("completed_at")
                            created = self._store.create(
                                external_id=external_id,
                                external_source=EXTERNAL_SOURCE,
                                **fields,
                            )
                            if completed_at:
                                saved = self._store.update(
                                    created.todo_id, completed_at=completed_at
                                )
                                if saved:
                                    self._store.mark_pushed(
                                        saved.todo_id, saved.updated_at
                                    )
                            stats["added"] += 1
                    except Exception as exc:
                        logger.warning(
                            "Failed to sync Todoist task %s: %s", external_id, exc
                        )
                        stats["errors"] += 1

                if self._state is not None and stats["errors"] == 0:
                    self._state.set(self._SYNC_STATE_KEY, sync_token)
            except Exception as exc:
                logger.error("Todoist pull failed: %s", exc)
                stats["errors"] += 1

        logger.info(
            "Todoist pull: +%d ~%d -%d !%d",
            stats["added"], stats["updated"], stats["deleted"], stats["errors"],
        )
        return stats

    def push(
        self,
        items: list[TodoItem] | None = None,
        *,
        tasklist_id: str | None = None,
    ) -> dict[str, int]:
        """Push local changes and tombstones to Todoist."""
        stats = {"created": 0, "updated": 0, "deleted": 0, "errors": 0}
        with self._sync_lock:
            self._push_deletions(stats)
            if items is None:
                items = self._store.list_pending_push()

            project_id = tasklist_id or self.project_id or None
            for item in items:
                try:
                    if item.external_id:
                        self._push_update(item, project_id)
                        self._store.mark_pushed(item.todo_id, item.updated_at)
                        stats["updated"] += 1
                    else:
                        pushed_at = item.updated_at
                        external_id = self._push_create(item, project_id)
                        saved = self._store.update(
                            item.todo_id,
                            external_id=external_id,
                            external_source=EXTERNAL_SOURCE,
                        )
                        if saved and item.status == TodoStatus.COMPLETED:
                            self._set_completed(saved, True)
                        if saved:
                            pushed_at = (
                                saved.updated_at
                                if _same_todo_content(item, saved)
                                else pushed_at
                            )
                            self._store.mark_pushed(saved.todo_id, pushed_at)
                        stats["created"] += 1
                except Exception as exc:
                    logger.warning(
                        "Failed to push todo %s to Todoist: %s", item.todo_id, exc
                    )
                    stats["errors"] += 1

        logger.info(
            "Todoist push: +%d ^%d -%d !%d",
            stats["created"], stats["updated"], stats["deleted"], stats["errors"],
        )
        return stats

    def _push_create(self, item: TodoItem, project_id: str | None) -> str:
        temp_id = str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"coracortex:todoist:{item.todo_id}")
        )
        command_id = _command_uuid(item.todo_id, "create", "initial")
        response = self._client.sync(
            commands=[
                {
                    "type": "item_add",
                    "temp_id": temp_id,
                    "uuid": command_id,
                    "args": _todo_item_to_args(item, project_id),
                }
            ]
        )
        self._require_command_success(response, command_id)
        external_id = (response.get("temp_id_mapping") or {}).get(temp_id)
        if not external_id:
            raise RuntimeError("Todoist created a task but returned no task ID")
        return str(external_id)

    def _push_update(self, item: TodoItem, project_id: str | None) -> None:
        args = _todo_item_to_args(item, project_id)
        args["id"] = item.external_id
        commands = [
            {
                "type": "item_update",
                "uuid": _command_uuid(item.todo_id, "update", item.updated_at),
                "args": args,
            },
            self._completion_command(item, item.status == TodoStatus.COMPLETED),
        ]
        response = self._client.sync(commands=commands)
        for command in commands:
            self._require_command_success(response, command["uuid"])

    def _set_completed(self, item: TodoItem, completed: bool) -> None:
        command = self._completion_command(item, completed)
        response = self._client.sync(commands=[command])
        self._require_command_success(response, command["uuid"])

    @staticmethod
    def _completion_command(item: TodoItem, completed: bool) -> dict[str, Any]:
        return {
            "type": "item_close" if completed else "item_uncomplete",
            "uuid": _command_uuid(
                item.todo_id,
                "complete" if completed else "reopen",
                item.updated_at,
            ),
            "args": {"id": item.external_id},
        }

    def _push_deletions(self, stats: dict[str, int]) -> None:
        for tombstone in self._store.list_tombstones(EXTERNAL_SOURCE):
            resurrected = self._store.find_by_external_id(
                tombstone["external_id"], EXTERNAL_SOURCE
            )
            if resurrected:
                self._store.delete(resurrected.todo_id, tombstone=False)

            command_id = _command_uuid(
                tombstone["todo_id"], "delete", tombstone["deleted_at"]
            )
            command = {
                "type": "item_delete",
                "uuid": command_id,
                "args": {"id": tombstone["external_id"]},
            }
            try:
                response = self._client.sync(commands=[command])
                self._require_command_success(response, command_id)
            except Exception as exc:
                logger.warning(
                    "Failed to delete todo %s from Todoist: %s",
                    tombstone["todo_id"],
                    exc,
                )
                stats["errors"] += 1
                continue
            self._store.drop_tombstone(tombstone["todo_id"])
            stats["deleted"] += 1

    @staticmethod
    def _require_command_success(response: dict, command_id: str) -> None:
        status = (response.get("sync_status") or {}).get(command_id)
        if status != "ok":
            raise RuntimeError(f"Todoist command {command_id} failed: {status!r}")

    def sync(self) -> dict[str, Any]:
        """Run pull then push and return combined statistics."""
        pull_stats = self.pull()
        push_stats = self.push()
        return {
            "pull": pull_stats,
            "push": push_stats,
            "total_added": pull_stats["added"] + push_stats["created"],
            "total_updated": pull_stats["updated"] + push_stats["updated"],
            "total_deleted": pull_stats["deleted"] + push_stats["deleted"],
            "total_errors": pull_stats["errors"] + push_stats["errors"],
        }

    def ensure_task_list(self, title: str) -> str:
        """Return a matching Todoist project ID, creating it if needed."""
        wanted = title.strip().casefold()
        for project in self.list_task_lists():
            if project["title"].strip().casefold() == wanted:
                return project["id"]

        created = self._client.create_project(title)
        project_id = created.get("id")
        if not project_id:
            raise RuntimeError(f"Todoist could not create project {title!r}")
        logger.info("Created Todoist project %r", title)
        return str(project_id)

    def list_task_lists(self) -> list[dict[str, str]]:
        """List Todoist projects for task-list routing."""
        projects = self._client.list_projects()
        return [
            {"id": str(project["id"]), "title": str(project.get("name") or "")}
            for project in projects
            if project.get("id")
        ]

    def get_sync_state(self) -> dict[str, Any]:
        """Return current sync state for monitoring."""
        return {
            "project_id": self.project_id,
            "local_todos": self._store.count(),
            "todoist_source_todos": len(
                self._store.list_by_external_source(EXTERNAL_SOURCE)
            ),
        }
