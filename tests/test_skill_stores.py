"""Tests for TodoStore and CalendarStore SQLite persistence."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from src.core.contracts import (
    CalendarEvent,
    CalendarEventStatus,
    TodoItem,
    TodoPriority,
    TodoStatus,
)
from src.stores.todo_store import TodoStore
from src.stores.calendar_store import CalendarStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def todo_db(tmp_path: Path) -> TodoStore:
    """Yield a fresh TodoStore backed by a temp file."""
    store = TodoStore(tmp_path / "todos.db")
    yield store
    store.close()


@pytest.fixture
def cal_db(tmp_path: Path) -> CalendarStore:
    """Yield a fresh CalendarStore backed by a temp file."""
    store = CalendarStore(tmp_path / "calendar.db")
    yield store
    store.close()


# ===========================================================================
# TodoStore tests
# ===========================================================================

class TestTodoStoreCRUD:
    def test_create(self, todo_db: TodoStore):
        item = todo_db.create("Buy milk")
        assert item.title == "Buy milk"
        assert item.todo_id.startswith("todo_")
        assert item.status == TodoStatus.OPEN
        assert item.priority == TodoPriority.MEDIUM
        assert item.created_at

    def test_create_with_options(self, todo_db: TodoStore):
        item = todo_db.create(
            "Renew passport",
            description="Check expiry date first",
            priority=TodoPriority.HIGH,
            due_date="2026-12-01",
            tags=("travel", "documents"),
        )
        assert item.priority == TodoPriority.HIGH
        assert item.due_date == "2026-12-01"
        assert "travel" in item.tags

    def test_get(self, todo_db: TodoStore):
        item = todo_db.create("Task A")
        fetched = todo_db.get(item.todo_id)
        assert fetched is not None
        assert fetched.title == "Task A"

    def test_get_missing(self, todo_db: TodoStore):
        assert todo_db.get("nonexistent") is None

    def test_update(self, todo_db: TodoStore):
        item = todo_db.create("Original")
        updated = todo_db.update(item.todo_id, title="Updated")
        assert updated is not None
        assert updated.title == "Updated"

    def test_update_tags(self, todo_db: TodoStore):
        item = todo_db.create("Tagged")
        updated = todo_db.update(item.todo_id, tags=("new_tag",))
        assert updated is not None
        assert "new_tag" in updated.tags

    def test_delete(self, todo_db: TodoStore):
        item = todo_db.create("Delete me")
        assert todo_db.delete(item.todo_id) is True
        assert todo_db.get(item.todo_id) is None

    def test_delete_missing(self, todo_db: TodoStore):
        assert todo_db.delete("nonexistent") is False

    def test_delete_records_tombstone_for_synced_todo(self, todo_db: TodoStore):
        item = todo_db.create(
            "Synced",
            external_id="gtask_1",
            external_source="google_tasks",
        )
        assert todo_db.delete(item.todo_id) is True

        tombs = todo_db.list_tombstones("google_tasks")
        assert len(tombs) == 1
        assert tombs[0]["todo_id"] == item.todo_id
        assert tombs[0]["external_id"] == "gtask_1"

        todo_db.drop_tombstone(item.todo_id)
        assert todo_db.list_tombstones() == []

    def test_delete_local_only_todo_records_no_tombstone(self, todo_db: TodoStore):
        item = todo_db.create("Never pushed")
        todo_db.delete(item.todo_id)
        assert todo_db.list_tombstones() == []

    def test_delete_from_upstream_skips_tombstone(self, todo_db: TodoStore):
        item = todo_db.create(
            "Remote",
            external_id="gtask_2",
            external_source="google_tasks",
        )
        todo_db.delete(item.todo_id, tombstone=False)
        assert todo_db.list_tombstones() == []

    def test_complete(self, todo_db: TodoStore):
        item = todo_db.create("Finish report")
        completed = todo_db.complete(item.todo_id)
        assert completed is not None
        assert completed.status == TodoStatus.COMPLETED
        assert completed.completed_at is not None

    def test_count(self, todo_db: TodoStore):
        assert todo_db.count() == 0
        todo_db.create("A")
        todo_db.create("B")
        assert todo_db.count() == 2


class TestTodoStoreQueries:
    def _populate(self, store: TodoStore) -> list[TodoItem]:
        items = [
            store.create("Urgent task", priority=TodoPriority.URGENT, due_date="2026-09-15"),
            store.create("High task", priority=TodoPriority.HIGH, due_date="2026-09-20"),
            store.create("Medium task", priority=TodoPriority.MEDIUM, due_date="2026-10-01"),
            store.create("Low task", priority=TodoPriority.LOW, due_date="2026-10-15"),
            store.create("No date task", priority=TodoPriority.MEDIUM),
        ]
        # Complete one
        store.complete(items[2].todo_id)
        return items

    def test_list_all(self, todo_db: TodoStore):
        self._populate(todo_db)
        # list() excludes completed by default
        active = todo_db.list()
        assert len(active) == 4
        # Include completed to see all
        all_items = todo_db.list(include_completed=True)
        assert len(all_items) == 5

    def test_list_by_status(self, todo_db: TodoStore):
        self._populate(todo_db)
        open_items = todo_db.list(status=TodoStatus.OPEN)
        assert len(open_items) == 4
        completed = todo_db.list(status=TodoStatus.COMPLETED)
        assert len(completed) == 1

    def test_list_by_priority(self, todo_db: TodoStore):
        self._populate(todo_db)
        urgent = todo_db.list(priority=TodoPriority.URGENT)
        assert len(urgent) == 1
        assert urgent[0].title == "Urgent task"

    def test_list_by_due_date(self, todo_db: TodoStore):
        self._populate(todo_db)
        due_soon = todo_db.list(due_before="2026-09-25")
        assert len(due_soon) == 2  # Urgent (Sep 15) + High (Sep 20)

    def test_list_due_after(self, todo_db: TodoStore):
        self._populate(todo_db)
        due_later = todo_db.list(due_after="2026-09-25")
        assert len(due_later) == 1  # Low (Oct 15) — Medium is completed

    def test_open_todos(self, todo_db: TodoStore):
        self._populate(todo_db)
        open_items = todo_db.open_todos()
        assert len(open_items) == 4

    def test_search(self, todo_db: TodoStore):
        self._populate(todo_db)
        results = todo_db.search("Urgent")
        assert len(results) == 1
        assert results[0].title == "Urgent task"

    def test_search_no_match(self, todo_db: TodoStore):
        self._populate(todo_db)
        results = todo_db.search("nonexistent")
        assert len(results) == 0

    def test_priority_sorting(self, todo_db: TodoStore):
        self._populate(todo_db)
        items = todo_db.list()
        priorities = [i.priority for i in items if i.status == TodoStatus.OPEN]
        # Should be sorted: urgent, high, medium, low
        priority_order = {TodoPriority.URGENT: 0, TodoPriority.HIGH: 1, TodoPriority.MEDIUM: 2, TodoPriority.LOW: 3}
        values = [priority_order[p] for p in priorities]
        assert values == sorted(values)

    def test_count_by_status(self, todo_db: TodoStore):
        self._populate(todo_db)
        counts = todo_db.count_by_status()
        assert counts["open"] == 4
        assert counts["completed"] == 1


# ===========================================================================
# CalendarStore tests
# ===========================================================================

class TestCalendarStoreCRUD:
    def test_create(self, cal_db: CalendarStore):
        evt = cal_db.create(
            summary="Team standup",
            start_time="2026-09-12T10:00:00",
            end_time="2026-09-12T10:30:00",
        )
        assert evt.summary == "Team standup"
        assert evt.event_id.startswith("evt_")
        assert evt.status == CalendarEventStatus.CONFIRMED

    def test_create_with_options(self, cal_db: CalendarStore):
        evt = cal_db.create(
            summary="Aruba trip",
            start_time="2026-10-15",
            end_time="2026-10-29",
            all_day=True,
            location="Aruba",
            tags=("vacation", "travel"),
        )
        assert evt.all_day is True
        assert evt.location == "Aruba"
        assert "vacation" in evt.tags

    def test_get(self, cal_db: CalendarStore):
        evt = cal_db.create(
            summary="Meeting",
            start_time="2026-09-12T14:00:00",
            end_time="2026-09-12T15:00:00",
        )
        fetched = cal_db.get(evt.event_id)
        assert fetched is not None
        assert fetched.summary == "Meeting"

    def test_get_missing(self, cal_db: CalendarStore):
        assert cal_db.get("nonexistent") is None

    def test_update(self, cal_db: CalendarStore):
        evt = cal_db.create(
            summary="Old title",
            start_time="2026-09-12T14:00:00",
            end_time="2026-09-12T15:00:00",
        )
        updated = cal_db.update(evt.event_id, summary="New title")
        assert updated is not None
        assert updated.summary == "New title"

    def test_update_status(self, cal_db: CalendarStore):
        evt = cal_db.create(
            summary="Tentative",
            start_time="2026-09-12T14:00:00",
            end_time="2026-09-12T15:00:00",
            status=CalendarEventStatus.TENTATIVE,
        )
        updated = cal_db.update(evt.event_id, status=CalendarEventStatus.CONFIRMED)
        assert updated is not None
        assert updated.status == CalendarEventStatus.CONFIRMED

    def test_delete(self, cal_db: CalendarStore):
        evt = cal_db.create(
            summary="Delete me",
            start_time="2026-09-12T14:00:00",
            end_time="2026-09-12T15:00:00",
        )
        assert cal_db.delete(evt.event_id) is True
        assert cal_db.get(evt.event_id) is None

    def test_delete_missing(self, cal_db: CalendarStore):
        assert cal_db.delete("nonexistent") is False

    def test_delete_records_tombstone_for_synced_event(self, cal_db: CalendarStore):
        evt = cal_db.create(
            summary="Synced",
            start_time="2026-09-12T14:00:00",
            end_time="2026-09-12T15:00:00",
            external_id="gcal_1",
            external_source="google",
        )
        assert cal_db.delete(evt.event_id) is True

        tombs = cal_db.list_tombstones("google")
        assert len(tombs) == 1
        assert tombs[0]["event_id"] == evt.event_id
        assert tombs[0]["external_id"] == "gcal_1"

        cal_db.drop_tombstone(evt.event_id)
        assert cal_db.list_tombstones() == []

    def test_delete_local_only_event_records_no_tombstone(self, cal_db: CalendarStore):
        evt = cal_db.create(
            summary="Never pushed",
            start_time="2026-09-12T14:00:00",
            end_time="2026-09-12T15:00:00",
        )
        cal_db.delete(evt.event_id)
        assert cal_db.list_tombstones() == []

    def test_delete_from_upstream_skips_tombstone(self, cal_db: CalendarStore):
        evt = cal_db.create(
            summary="Remote",
            start_time="2026-09-12T14:00:00",
            end_time="2026-09-12T15:00:00",
            external_id="gcal_2",
            external_source="google",
        )
        cal_db.delete(evt.event_id, tombstone=False)
        assert cal_db.list_tombstones() == []

    def test_count(self, cal_db: CalendarStore):
        assert cal_db.count() == 0
        cal_db.create(
            summary="A",
            start_time="2026-09-12T10:00:00",
            end_time="2026-09-12T11:00:00",
        )
        cal_db.create(
            summary="B",
            start_time="2026-09-13T10:00:00",
            end_time="2026-09-13T11:00:00",
        )
        assert cal_db.count() == 2


class TestCalendarStoreQueries:
    def _populate(self, store: CalendarStore) -> list[CalendarEvent]:
        events = [
            store.create(
                summary="Standup",
                start_time="2026-09-12T10:00:00",
                end_time="2026-09-12T10:30:00",
            ),
            store.create(
                summary="Dentist",
                start_time="2026-09-13T14:00:00",
                end_time="2026-09-13T15:00:00",
            ),
            store.create(
                summary="Aruba Trip",
                start_time="2026-10-15",
                end_time="2026-10-29",
                all_day=True,
                location="Aruba",
            ),
            store.create(
                summary="Team lunch",
                start_time="2026-09-12T12:00:00",
                end_time="2026-09-12T13:00:00",
                calendar_id="work",
            ),
        ]
        return events

    def test_list_range(self, cal_db: CalendarStore):
        self._populate(cal_db)
        sept = cal_db.list_range("2026-09-01T00:00:00", "2026-09-30T23:59:59")
        assert len(sept) == 3  # Standup, Dentist, Team lunch

    def test_list_range_by_calendar(self, cal_db: CalendarStore):
        self._populate(cal_db)
        work = cal_db.list_range(
            "2026-09-01T00:00:00",
            "2026-09-30T23:59:59",
            calendar_id="work",
        )
        assert len(work) == 1
        assert work[0].summary == "Team lunch"

    def test_today(self, cal_db: CalendarStore):
        self._populate(cal_db)
        # Frozen at 2026-09-13T12:00 UTC — Dentist is at 14:00 today
        today = cal_db.today()
        assert len(today) == 1
        assert today[0].summary == "Dentist"

    def test_search(self, cal_db: CalendarStore):
        self._populate(cal_db)
        results = cal_db.search("Aruba")
        assert len(results) == 1
        assert results[0].summary == "Aruba Trip"

    def test_search_by_location(self, cal_db: CalendarStore):
        self._populate(cal_db)
        results = cal_db.search("Aruba", limit=5)
        # Should find "Aruba Trip" via location match
        assert len(results) >= 1

    def test_search_no_match(self, cal_db: CalendarStore):
        self._populate(cal_db)
        results = cal_db.search("nonexistent")
        assert len(results) == 0

    def test_date_string(self, cal_db: CalendarStore):
        self._populate(cal_db)
        trip = cal_db.search("Aruba Trip")[0]
        assert trip.date_string == "2026-10-15"


# ===========================================================================
# Context manager tests
# ===========================================================================

class TestContextManagers:
    def test_todo_store_context_manager(self, tmp_path: Path):
        with TodoStore(tmp_path / "ctx.db") as store:
            store.create("Context task")
            assert store.count() == 1
        # After exit, connection should be closed
        assert store._conn is None

    def test_calendar_store_context_manager(self, tmp_path: Path):
        with CalendarStore(tmp_path / "ctx.db") as store:
            store.create(
                summary="Context event",
                start_time="2026-09-12T10:00:00",
                end_time="2026-09-12T11:00:00",
            )
            assert store.count() == 1
        assert store._conn is None
