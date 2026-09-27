"""Tests for Microsoft To-Do bidirectional sync."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.core.contracts import TodoItem, TodoPriority, TodoStatus
from src.stores.todo_store import TodoStore
from src.microsoft.tasks_sync import (
    OutlookTasksSync,
    _graph_task_to_todo,
    _todo_item_to_graph,
    EXTERNAL_SOURCE,
)


@pytest.fixture
def store(tmp_path) -> TodoStore:
    return TodoStore(tmp_path / "todos.db")


@pytest.fixture
def mock_client() -> MagicMock:
    return MagicMock()


@pytest.fixture
def sync(store, mock_client) -> OutlookTasksSync:
    return OutlookTasksSync(
        client=mock_client,
        store=store,
        task_list_id="list-123",
    )


class TestTaskListNameResolution:
    """task_list_id may be a display name — same policy as Google."""

    @staticmethod
    def _lists(sync, items) -> None:
        sync._graph.get.return_value = {"value": items}

    def test_display_name_resolves_to_list_id(self, sync) -> None:
        sync._task_list_id = "Shopping"
        self._lists(sync, [{"id": "list_1", "displayName": "Shopping"}])

        assert sync._list_id() == "list_1"
        assert sync._list_id() == "list_1"  # cached — one lookup per process
        assert sync._graph.get.call_count == 1
        assert sync._list_path() == "/me/todo/lists/list_1/tasks"

    def test_match_is_trimmed_and_case_insensitive(self, sync) -> None:
        sync._task_list_id = "  shopping "
        self._lists(sync, [{"id": "list_1", "displayName": "Shopping"}])

        assert sync._list_id() == "list_1"

    def test_unknown_name_falls_back_to_raw_id(self, sync) -> None:
        sync._task_list_id = "list-123"
        self._lists(sync, [{"id": "list_1", "displayName": "Shopping"}])

        assert sync._list_id() == "list-123"

    def test_default_config_resolves_to_first_list(self, sync) -> None:
        sync._task_list_id = ""
        self._lists(sync, [{"id": "first_list"}])

        assert sync._list_id() == "first_list"

    def test_lookup_failure_falls_back_to_raw_id(self, sync) -> None:
        sync._task_list_id = "Shopping"
        sync._graph.get.side_effect = RuntimeError("boom")

        assert sync._list_id() == "Shopping"


class TestConversion:
    """Test Graph ↔ local task conversion."""

    def test_graph_task_to_todo_open(self) -> None:
        graph_task = {
            "id": "ms_task_1",
            "title": "Buy groceries",
            "status": "notStarted",
            "body": {"content": "Milk, eggs", "contentType": "text"},
        }
        fields = _graph_task_to_todo(graph_task)
        assert fields["title"] == "Buy groceries"
        assert fields["status"] == TodoStatus.OPEN
        assert fields["description"] == "Milk, eggs"

    def test_graph_task_to_todo_completed(self) -> None:
        graph_task = {
            "id": "ms_task_2",
            "title": "Done task",
            "status": "completed",
            "completedDateTime": {"dateTime": "2026-10-15T12:00:00Z"},
        }
        fields = _graph_task_to_todo(graph_task)
        assert fields["status"] == TodoStatus.COMPLETED
        assert fields["completed_at"] == "2026-10-15T12:00:00Z"

    def test_graph_task_to_todo_with_due_date(self) -> None:
        graph_task = {
            "id": "ms_task_3",
            "title": "Due task",
            "status": "notStarted",
            "dueDateTime": {"dateTime": "2026-10-20T04:00:00.000Z", "timeZone": "UTC"},
        }
        fields = _graph_task_to_todo(graph_task)
        assert fields["due_date"] is not None
        assert "2026-10-20" in fields["due_date"]

    def test_todo_item_to_graph_open(self) -> None:
        item = TodoItem(
            todo_id="local_1",
            title="Task to push",
            description="Details",
            status=TodoStatus.OPEN,
            due_date="2026-10-20",
        )
        body = _todo_item_to_graph(item)
        assert body["title"] == "Task to push"
        assert body["status"] == "notStarted"
        assert body["dueDateTime"]["dateTime"] == "2026-10-20"

    def test_todo_item_to_graph_completed(self) -> None:
        item = TodoItem(
            todo_id="local_2",
            title="Done",
            status=TodoStatus.COMPLETED,
        )
        body = _todo_item_to_graph(item)
        assert body["status"] == "completed"


class TestPull:
    """Test pull (Graph → Local) sync."""

    def test_pull_adds_new_tasks(self, sync, store) -> None:
        sync._graph.get_all_pages.return_value = [
            {
                "id": "ms_task_1",
                "title": "Buy groceries",
                "status": "notStarted",
            },
        ]
        stats = sync.pull()
        assert stats["added"] == 1
        items = store.list_by_external_source(EXTERNAL_SOURCE)
        assert len(items) == 1
        assert items[0].title == "Buy groceries"

    def test_pull_updates_existing_tasks(self, sync, store) -> None:
        store.create(
            title="Old",
            external_id="ms_task_1",
            external_source=EXTERNAL_SOURCE,
        )
        sync._graph.get_all_pages.return_value = [
            {
                "id": "ms_task_1",
                "title": "Updated",
                "status": "notStarted",
            },
        ]
        stats = sync.pull()
        assert stats["updated"] == 1
        items = store.list_by_external_source(EXTERNAL_SOURCE)
        assert items[0].title == "Updated"

    def test_pull_handles_api_error(self, sync) -> None:
        sync._graph.get_all_pages.return_value = []
        sync._graph.get.side_effect = Exception("API error")
        stats = sync.pull()
        assert "errors" in stats

    def test_pull_does_not_clobber_an_unpushed_local_edit(
        self, sync, store
    ) -> None:
        """A local edit outranks the copy still upstream until its push
        confirms — otherwise a completion is reverted before it syncs."""
        item = store.create(
            title="Local edit",
            external_id="ms_task_1",
            external_source=EXTERNAL_SOURCE,
        )
        store.update(item.todo_id, status=TodoStatus.COMPLETED)  # dirty
        sync._graph.get_all_pages.return_value = [
            {"id": "ms_task_1", "title": "Upstream", "status": "notStarted"},
        ]

        stats = sync.pull()

        kept = store.get(item.todo_id)
        assert stats["updated"] == 0
        assert kept.status == TodoStatus.COMPLETED
        # still queued for push
        assert [t.todo_id for t in store.list_pending_push()] == [item.todo_id]


class TestPush:
    """Test push (Local → Graph) sync."""

    def test_push_creates_new_tasks(self, sync, store) -> None:
        item = store.create(title="Agent task")
        sync._graph.post.return_value = {"id": "ms_task_new"}

        stats = sync.push(items=[item])
        assert stats["created"] == 1
        updated = store.get(item.todo_id)
        assert updated.external_id == "ms_task_new"

    def test_push_updates_existing_tasks(self, sync, store) -> None:
        item = store.create(
            title="Synced",
            external_id="ms_task_existing",
            external_source=EXTERNAL_SOURCE,
        )
        stats = sync.push(items=[item])
        assert stats["updated"] == 1

    def test_push_patches_local_edits_and_marks_them_clean(
        self, sync, store
    ) -> None:
        """Edits to a provider-owned task must leave SQLite (the 2026-09-27
        gap: list_pending_push() used to exclude owned rows, so completions
        never reached Microsoft To-Do)."""
        item = store.create(
            title="From Graph",
            external_id="ms_task_owned",
            external_source=EXTERNAL_SOURCE,
        )
        store.update(item.todo_id, status=TodoStatus.COMPLETED)  # local edit
        assert [t.todo_id for t in store.list_pending_push()] == [item.todo_id]

        fresh = store.get(item.todo_id)
        stats = sync.push(items=[fresh])

        assert stats["updated"] == 1
        assert store.list_pending_push() == []  # confirmed upstream → quiet

    def test_push_handles_api_error(self, sync, store) -> None:
        item = store.create(title="Failing")
        sync._graph.post.return_value = None
        stats = sync.push(items=[item])
        assert stats["errors"] == 1


class TestSync:
    """Test bidirectional sync."""

    def test_sync_returns_combined_stats(self, sync, store) -> None:
        sync._graph.get_all_pages.return_value = [
            {"id": "ms_task_1", "title": "From Graph", "status": "notStarted"},
        ]
        sync._graph.post.return_value = {"id": "ms_task_new"}
        store.create(title="Local task")

        result = sync.sync()
        assert "pull" in result
        assert "push" in result


class TestListTaskLists:
    """Test task list listing."""

    def test_list_task_lists(self, sync) -> None:
        sync._graph.get.return_value = {
            "value": [
                {"id": "list_1", "displayName": "Personal"},
                {"id": "list_2", "displayName": "Work"},
            ]
        }
        lists = sync.list_task_lists()
        assert len(lists) == 2
        assert lists[0]["name"] == "Personal"

    def test_list_task_lists_error(self, sync) -> None:
        sync._graph.get.return_value = None
        lists = sync.list_task_lists()
        assert lists == []
