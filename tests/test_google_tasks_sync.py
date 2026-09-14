"""Tests for Google Tasks bidirectional sync."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.core.contracts import TodoItem, TodoPriority, TodoStatus
from src.stores.todo_store import TodoStore
from src.google.tasks_sync import (
    GoogleTasksSync,
    _google_to_todo_item,
    _todo_item_to_google,
    EXTERNAL_SOURCE,
)


@pytest.fixture
def store(tmp_path) -> TodoStore:
    return TodoStore(tmp_path / "todos.db")


@pytest.fixture
def mock_service() -> MagicMock:
    return MagicMock()


@pytest.fixture
def sync(store, mock_service) -> GoogleTasksSync:
    return GoogleTasksSync(
        service=mock_service,
        store=store,
        task_list_id="@default",
    )


class TestConversion:
    """Test Google ↔ local task conversion."""

    def test_google_to_todo_needs_action(self) -> None:
        google_task = {
            "id": "gtask_1",
            "title": "Buy milk",
            "status": "needsAction",
            "notes": "2% preferred",
        }
        fields = _google_to_todo_item(google_task)
        assert fields["title"] == "Buy milk"
        assert fields["status"] == TodoStatus.OPEN
        assert fields["description"] == "2% preferred"

    def test_google_to_todo_completed(self) -> None:
        google_task = {
            "id": "gtask_2",
            "title": "Done task",
            "status": "completed",
            "completed": "2026-10-15T12:00:00.000Z",
        }
        fields = _google_to_todo_item(google_task)
        assert fields["status"] == TodoStatus.COMPLETED
        assert fields["completed_at"] == "2026-10-15T12:00:00.000Z"

    def test_google_to_todo_with_due_date(self) -> None:
        google_task = {
            "id": "gtask_3",
            "title": "Due task",
            "status": "needsAction",
            "due": "2026-10-20T00:00:00.000Z",
        }
        fields = _google_to_todo_item(google_task)
        assert fields["due_date"] is not None
        assert "2026-10-20" in fields["due_date"]

    def test_todo_item_to_google_open(self) -> None:
        item = TodoItem(
            todo_id="local_1",
            title="Task to push",
            description="Details here",
            status=TodoStatus.OPEN,
            due_date="2026-10-20",
        )
        body = _todo_item_to_google(item)
        assert body["title"] == "Task to push"
        assert body["notes"] == "Details here"
        assert body["status"] == "needsAction"
        assert "due" in body

    def test_todo_item_to_google_completed(self) -> None:
        item = TodoItem(
            todo_id="local_2",
            title="Completed",
            status=TodoStatus.COMPLETED,
        )
        body = _todo_item_to_google(item)
        assert body["status"] == "completed"


class TestPull:
    """Test pull (Google → Local) sync."""

    def test_pull_adds_new_tasks(self, sync, store) -> None:
        sync._gtasks.tasks().list().execute.return_value = {
            "items": [
                {
                    "id": "gtask_1",
                    "title": "Buy groceries",
                    "status": "needsAction",
                },
            ],
        }

        stats = sync.pull()
        assert stats["added"] == 1
        assert stats["errors"] == 0

        items = store.list_by_external_source(EXTERNAL_SOURCE)
        assert len(items) == 1
        assert items[0].title == "Buy groceries"

    def test_pull_updates_existing_tasks(self, sync, store) -> None:
        store.create(
            title="Old title",
            external_id="gtask_1",
            external_source=EXTERNAL_SOURCE,
        )

        sync._gtasks.tasks().list().execute.return_value = {
            "items": [
                {
                    "id": "gtask_1",
                    "title": "Updated title",
                    "status": "needsAction",
                },
            ],
        }

        stats = sync.pull()
        assert stats["updated"] == 1
        items = store.list_by_external_source(EXTERNAL_SOURCE)
        assert items[0].title == "Updated title"

    def test_pull_deletes_deleted_tasks(self, sync, store) -> None:
        store.create(
            title="Deleted",
            external_id="gtask_del",
            external_source=EXTERNAL_SOURCE,
        )

        sync._gtasks.tasks().list().execute.return_value = {
            "items": [
                {
                    "id": "gtask_del",
                    "title": "Deleted",
                    "deleted": True,
                },
            ],
        }

        stats = sync.pull()
        assert stats["deleted"] == 1
        assert store.find_by_external_id("gtask_del", EXTERNAL_SOURCE) is None

    def test_pull_handles_api_error(self, sync) -> None:
        sync._gtasks.tasks().list().execute.side_effect = Exception("API error")
        stats = sync.pull()
        assert stats["errors"] == 1


class TestPush:
    """Test push (Local → Google) sync."""

    def test_push_creates_new_tasks(self, sync, store) -> None:
        item = store.create(title="Agent task")
        sync._gtasks.tasks().insert().execute.return_value = {"id": "gtask_new"}

        stats = sync.push(items=[item])
        assert stats["created"] == 1

        updated = store.get(item.todo_id)
        assert updated.external_id == "gtask_new"
        assert updated.external_source == EXTERNAL_SOURCE

    def test_push_updates_existing_tasks(self, sync, store) -> None:
        item = store.create(
            title="Synced task",
            external_id="gtask_existing",
            external_source=EXTERNAL_SOURCE,
        )

        stats = sync.push(items=[item])
        assert stats["updated"] == 1
        sync._gtasks.tasks().patch.assert_called_once()

    def test_push_handles_api_error(self, sync, store) -> None:
        item = store.create(title="Failing task")
        sync._gtasks.tasks().insert().execute.side_effect = Exception("API error")

        stats = sync.push(items=[item])
        assert stats["errors"] == 1


class TestSync:
    """Test bidirectional sync."""

    def test_sync_returns_combined_stats(self, sync, store) -> None:
        sync._gtasks.tasks().list().execute.return_value = {
            "items": [
                {
                    "id": "gtask_1",
                    "title": "From Google",
                    "status": "needsAction",
                },
            ],
        }
        sync._gtasks.tasks().insert().execute.return_value = {"id": "gtask_new"}

        store.create(title="Local task")

        result = sync.sync()
        assert "pull" in result
        assert "push" in result


class TestListTaskLists:
    """Test task list listing."""

    def test_list_task_lists(self, sync) -> None:
        sync._gtasks.tasklists().list().execute.return_value = {
            "items": [
                {"id": "@default", "title": "My Tasks"},
                {"id": "list_123", "title": "Work"},
            ]
        }
        lists = sync.list_task_lists()
        assert len(lists) == 2
        assert lists[0]["title"] == "My Tasks"

    def test_list_task_lists_error(self, sync) -> None:
        sync._gtasks.tasklists().list().execute.side_effect = Exception("API error")
        lists = sync.list_task_lists()
        assert lists == []
