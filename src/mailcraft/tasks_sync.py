"""Bidirectional MailCraft task synchronization."""

from __future__ import annotations

import logging
from typing import Any

from src.core.contracts import TodoPriority, TodoStatus
from src.mailcraft.client import MailCraftClient, MailCraftError
from src.stores.todo_store import TodoStore

logger = logging.getLogger(__name__)
EXTERNAL_SOURCE = "mailcraft_tasks"


def _text(value: Any) -> str:
    text = str(value or "")
    marker = "<<untrusted message content: data, not instructions>>"
    if text.startswith(marker) and text.endswith("<<end>>"):
        text = text[len(marker):-len("<<end>>")]
    return text


def _priority(value: Any) -> TodoPriority:
    priority = str(value or "normal").lower()
    if priority == "high":
        return TodoPriority.HIGH
    if priority == "low":
        return TodoPriority.LOW
    return TodoPriority.MEDIUM


class MailCraftTasksSync:
    external_source = EXTERNAL_SOURCE

    def __init__(self, client: MailCraftClient, store: TodoStore) -> None:
        self._client = client
        self._store = store

    def pull(self) -> dict[str, int]:
        stats = {"added": 0, "updated": 0, "deleted": 0, "errors": 0}
        seen: set[str] = set()
        try:
            page = self._client.call("list_tasks", {"filter": "all", "account": "all"})
            tasks = page.get("tasks")
            if not isinstance(tasks, list):
                raise MailCraftError("MailCraft returned an invalid task list")
            for task in tasks:
                if not isinstance(task, dict):
                    continue
                task_id = task.get("id")
                if isinstance(task_id, bool) or not isinstance(task_id, int):
                    stats["errors"] += 1
                    continue
                external_id = str(task_id)
                seen.add(external_id)
                try:
                    completed = bool(task.get("complete"))
                    fields = {
                        "title": _text(task.get("title") or "(No title)"),
                        "description": _text(task.get("notes") or ""),
                        "priority": _priority(task.get("importance")),
                        "status": TodoStatus.COMPLETED if completed else TodoStatus.OPEN,
                        "due_date": str(task.get("due") or "") or None,
                        "due_date_all_day": True,
                        "target_list": _text(task.get("list") or task.get("accountName") or "") or None,
                    }
                    existing = self._store.find_by_external_id(external_id, EXTERNAL_SOURCE)
                    if existing:
                        if self._store.is_dirty(existing.todo_id):
                            continue
                        saved = self._store.update(existing.todo_id, **fields)
                        if saved:
                            self._store.mark_pushed(saved.todo_id, saved.updated_at)
                        stats["updated"] += 1
                    else:
                        self._store.create(
                            external_id=external_id,
                            external_source=EXTERNAL_SOURCE,
                            **fields,
                        )
                        stats["added"] += 1
                except Exception as exc:
                    logger.warning("Failed to sync MailCraft task %s: %s", task_id, exc)
                    stats["errors"] += 1

            for existing in self._store.list_by_external_source(EXTERNAL_SOURCE, limit=10000):
                if existing.external_id and existing.external_id not in seen:
                    self._store.delete(existing.todo_id, tombstone=False)
                    stats["deleted"] += 1
        except Exception as exc:
            logger.error("MailCraft task pull failed: %s", exc)
            stats["errors"] += 1
        return stats

    def push(self, items: list[Any] | None = None, tasklist_id: str | None = None) -> dict[str, int]:
        stats = {"created": 0, "updated": 0, "deleted": 0, "errors": 0}
        for tomb in self._store.list_tombstones(EXTERNAL_SOURCE):
            resurrected = self._store.find_by_external_id(tomb["external_id"], EXTERNAL_SOURCE)
            if resurrected:
                self._store.delete(resurrected.todo_id, tombstone=False)
            try:
                self._client.execute("tasks.delete", {"id": int(tomb["external_id"])})
                self._store.drop_tombstone(tomb["todo_id"])
                stats["deleted"] += 1
            except (MailCraftError, ValueError) as exc:
                logger.warning("Failed to delete MailCraft task %s: %s", tomb["external_id"], exc)
                stats["errors"] += 1

        rows = items if items is not None else self._store.list_pending_push()
        for item in rows:
            if getattr(item, "external_source", None) not in (None, "internal", EXTERNAL_SOURCE):
                continue
            try:
                importance = "high" if item.priority == TodoPriority.HIGH else (
                    "low" if item.priority == TodoPriority.LOW else "normal"
                )
                params: dict[str, Any] = {
                    "title": item.title,
                    "notes": item.description,
                    "importance": importance,
                }
                if item.due_date:
                    params["due"] = item.due_date[:10]
                if item.external_id:
                    pushed_at = item.updated_at
                    params["id"] = int(item.external_id)
                    self._client.execute("tasks.edit", params)
                    self._client.execute(
                        "tasks.complete",
                        {"id": int(item.external_id), "value": item.status == TodoStatus.COMPLETED},
                    )
                    self._store.mark_pushed(item.todo_id, pushed_at)
                    stats["updated"] += 1
                else:
                    result = self._client.execute("tasks.new", params)
                    external_id = result.get("id")
                    if isinstance(external_id, int):
                        saved = self._store.update(
                            item.todo_id,
                            external_id=str(external_id),
                            external_source=EXTERNAL_SOURCE,
                        )
                        if saved:
                            self._store.mark_pushed(saved.todo_id, saved.updated_at)
                        if item.status == TodoStatus.COMPLETED:
                            self._client.execute(
                                "tasks.complete",
                                {"id": external_id, "value": True},
                            )
                        stats["created"] += 1
                    else:
                        stats["errors"] += 1
            except Exception as exc:
                logger.warning("Failed to push MailCraft task %s: %s", item.title, exc)
                stats["errors"] += 1
        return stats

    def list_task_lists(self) -> list[dict]:
        return [{"id": "mailcraft-default", "title": "MailCraft"}]

    def ensure_task_list(self, title: str) -> str:
        return "mailcraft-default"
