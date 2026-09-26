"""Tests for Google Tasks bidirectional sync."""

from __future__ import annotations

from types import SimpleNamespace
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


class _FakeHttpError(Exception):
    """Duck-typed googleapiclient HttpError (resp.status)."""

    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status
        self.resp = SimpleNamespace(status=status)


class TestPushDeletions:
    """Tasks deleted locally must be deleted in Google Tasks too."""

    @staticmethod
    def _delete_locally(store: TodoStore) -> str:
        item = store.create(
            "Delete me remotely",
            external_id="gtask_del",
            external_source=EXTERNAL_SOURCE,
        )
        store.delete(item.todo_id)  # records a tombstone
        return item.todo_id

    def test_push_deletes_upstream_and_drops_tombstone(
        self, sync, store
    ) -> None:
        todo_id = self._delete_locally(store)

        stats = sync.push()

        assert stats["deleted"] == 1 and stats["errors"] == 0
        sync._gtasks.tasks().delete.assert_called_once_with(
            tasklist="@default", task="gtask_del"
        )
        assert store.list_tombstones() == []
        assert store.get(todo_id) is None

    def test_upstream_already_gone_is_not_an_error(self, sync, store) -> None:
        self._delete_locally(store)
        sync._gtasks.tasks().delete().execute.side_effect = _FakeHttpError(404)

        stats = sync.push()

        assert stats["deleted"] == 1 and stats["errors"] == 0
        assert store.list_tombstones() == []

    def test_transient_failure_keeps_tombstone_for_retry(self, sync, store) -> None:
        self._delete_locally(store)
        sync._gtasks.tasks().delete().execute.side_effect = _FakeHttpError(500)

        stats = sync.push()

        assert stats["errors"] == 1 and stats["deleted"] == 0
        assert len(store.list_tombstones()) == 1  # retried next cycle

    def test_remote_delete_does_not_create_tombstone(self, sync, store) -> None:
        store.create(
            "Gone upstream",
            external_id="gtask_gone",
            external_source=EXTERNAL_SOURCE,
        )
        sync._gtasks.tasks().list().execute.return_value = {
            "items": [{"id": "gtask_gone", "title": "Gone", "deleted": True}]
        }

        stats = sync.pull()

        assert stats["deleted"] == 1
        assert store.list_tombstones() == []

    def test_local_only_delete_records_nothing(self, sync, store) -> None:
        item = store.create("Never pushed")
        store.delete(item.todo_id)

        stats = sync.push()

        assert stats == {"created": 0, "updated": 0, "deleted": 0, "errors": 0}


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


class TestTaskListNameResolution:
    """task_list_id may be a display name, not just an opaque list ID."""

    @staticmethod
    def _lists(sync, items, next_page: str | None = None) -> None:
        payload: dict = {"items": items}
        if next_page:
            payload["nextPageToken"] = next_page
        sync._gtasks.tasklists().list.return_value.execute.return_value = payload

    def test_display_name_resolves_to_list_id(self, sync) -> None:
        sync.task_list_id = "Home Tasks"
        self._lists(sync, [{"id": "list_123", "title": "Home Tasks"}])

        assert sync._list_id() == "list_123"
        # Cached — the lookup runs once per process
        assert sync._list_id() == "list_123"
        assert sync._gtasks.tasklists.return_value.list.call_count == 1

    def test_match_is_trimmed_and_case_insensitive(self, sync) -> None:
        sync.task_list_id = "  home tasks "
        self._lists(sync, [{"id": "list_1", "title": "Home Tasks"}])

        assert sync._list_id() == "list_1"

    def test_unknown_name_falls_back_to_raw_value(self, sync) -> None:
        sync.task_list_id = "not-a-list"
        self._lists(sync, [{"id": "list_1", "title": "Other"}])

        assert sync._list_id() == "not-a-list"

    def test_default_skips_lookup_entirely(self, sync) -> None:
        assert sync._list_id() == "@default"
        sync._gtasks.tasklists.return_value.list.assert_not_called()

    def test_lookup_failure_falls_back_to_raw_value(self, sync) -> None:
        sync.task_list_id = "Home Tasks"
        sync._gtasks.tasklists().list.return_value.execute.side_effect = Exception(
            "API error"
        )

        assert sync._list_id() == "Home Tasks"

    def test_searches_beyond_first_page(self, sync) -> None:
        sync.task_list_id = "Second"
        sync._gtasks.tasklists().list.return_value.execute.side_effect = [
            {"items": [{"id": "list_1", "title": "First"}], "nextPageToken": "p2"},
            {"items": [{"id": "list_2", "title": "Second"}]},
        ]

        assert sync._list_id() == "list_2"

    def test_push_uses_resolved_list_id(self, sync, store) -> None:
        sync.task_list_id = "Home Tasks"
        self._lists(sync, [{"id": "list_123", "title": "Home Tasks"}])
        item = store.create(title="Agent task")
        sync._gtasks.tasks().insert.return_value.execute.return_value = {
            "id": "gtask_new"
        }

        stats = sync.push(items=[item])

        assert stats["created"] == 1
        assert (
            sync._gtasks.tasks().insert.call_args.kwargs["tasklist"] == "list_123"
        )

    def test_pull_uses_resolved_list_id(self, sync, store) -> None:
        sync.task_list_id = "Home Tasks"
        self._lists(sync, [{"id": "list_123", "title": "Home Tasks"}])
        sync._gtasks.tasks().list.return_value.execute.return_value = {"items": []}

        sync.pull()

        assert sync._gtasks.tasks().list.call_args.kwargs["tasklist"] == "list_123"
