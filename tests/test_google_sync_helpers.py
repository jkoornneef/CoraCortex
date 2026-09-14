"""Tests for the store sync helpers (find_by_external_id, upsert_by_external_id)."""

from __future__ import annotations

import pytest

from src.core.contracts import (
    CalendarEvent,
    CalendarEventStatus,
    TodoItem,
    TodoPriority,
    TodoStatus,
)
from src.stores.calendar_store import CalendarStore
from src.stores.todo_store import TodoStore


@pytest.fixture
def calendar_store(tmp_path) -> CalendarStore:
    return CalendarStore(tmp_path / "calendar.db")


@pytest.fixture
def todo_store(tmp_path) -> TodoStore:
    return TodoStore(tmp_path / "todos.db")


class TestCalendarStoreSyncHelpers:
    """Test CalendarStore external sync methods."""

    def test_find_by_external_id_found(self, calendar_store) -> None:
        event = calendar_store.create(
            summary="Test",
            start_time="2026-10-15T10:00:00Z",
            end_time="2026-10-15T11:00:00Z",
            external_id="gcal_123",
            external_source="google",
        )
        found = calendar_store.find_by_external_id("gcal_123", "google")
        assert found is not None
        assert found.event_id == event.event_id
        assert found.summary == "Test"

    def test_find_by_external_id_not_found(self, calendar_store) -> None:
        found = calendar_store.find_by_external_id("nonexistent", "google")
        assert found is None

    def test_find_by_external_id_wrong_source(self, calendar_store) -> None:
        calendar_store.create(
            summary="Test",
            start_time="2026-10-15T10:00:00Z",
            end_time="2026-10-15T11:00:00Z",
            external_id="gcal_123",
            external_source="google",
        )
        found = calendar_store.find_by_external_id("gcal_123", "outlook")
        assert found is None

    def test_upsert_creates_new(self, calendar_store) -> None:
        event = calendar_store.upsert_by_external_id(
            external_id="gcal_new",
            external_source="google",
            summary="New Event",
            start_time="2026-10-15T10:00:00Z",
            end_time="2026-10-15T11:00:00Z",
        )
        assert event.summary == "New Event"
        assert event.external_id == "gcal_new"
        assert event.external_source == "google"

    def test_upsert_updates_existing(self, calendar_store) -> None:
        # Create initial
        calendar_store.upsert_by_external_id(
            external_id="gcal_upd",
            external_source="google",
            summary="Old Title",
            start_time="2026-10-15T10:00:00Z",
            end_time="2026-10-15T11:00:00Z",
        )
        # Upsert with update
        updated = calendar_store.upsert_by_external_id(
            external_id="gcal_upd",
            external_source="google",
            summary="New Title",
            start_time="2026-10-15T10:00:00Z",
            end_time="2026-10-15T11:00:00Z",
        )
        assert updated.summary == "New Title"

    def test_list_by_external_source(self, calendar_store) -> None:
        calendar_store.create(
            summary="Google 1",
            start_time="2026-10-15T10:00:00Z",
            end_time="2026-10-15T11:00:00Z",
            external_id="g1",
            external_source="google",
        )
        calendar_store.create(
            summary="Google 2",
            start_time="2026-10-15T12:00:00Z",
            end_time="2026-10-15T13:00:00Z",
            external_id="g2",
            external_source="google",
        )
        calendar_store.create(
            summary="Internal",
            start_time="2026-10-15T14:00:00Z",
            end_time="2026-10-15T15:00:00Z",
            external_source="internal",
        )

        google_events = calendar_store.list_by_external_source("google")
        assert len(google_events) == 2

        internal_events = calendar_store.list_by_external_source("internal")
        assert len(internal_events) == 1


class TestTodoStoreSyncHelpers:
    """Test TodoStore external sync methods."""

    def test_find_by_external_id_found(self, todo_store) -> None:
        item = todo_store.create(
            title="Test",
            external_id="gtask_123",
            external_source="google_tasks",
        )
        found = todo_store.find_by_external_id("gtask_123", "google_tasks")
        assert found is not None
        assert found.todo_id == item.todo_id
        assert found.title == "Test"

    def test_find_by_external_id_not_found(self, todo_store) -> None:
        found = todo_store.find_by_external_id("nonexistent", "google_tasks")
        assert found is None

    def test_upsert_creates_new(self, todo_store) -> None:
        item = todo_store.upsert_by_external_id(
            external_id="gtask_new",
            external_source="google_tasks",
            title="New Task",
        )
        assert item.title == "New Task"
        assert item.external_id == "gtask_new"
        assert item.external_source == "google_tasks"

    def test_upsert_updates_existing(self, todo_store) -> None:
        todo_store.upsert_by_external_id(
            external_id="gtask_upd",
            external_source="google_tasks",
            title="Old Title",
        )
        updated = todo_store.upsert_by_external_id(
            external_id="gtask_upd",
            external_source="google_tasks",
            title="New Title",
        )
        assert updated.title == "New Title"

    def test_list_by_external_source(self, todo_store) -> None:
        todo_store.create(
            title="Google 1",
            external_id="gt1",
            external_source="google_tasks",
        )
        todo_store.create(
            title="Google 2",
            external_id="gt2",
            external_source="google_tasks",
        )
        todo_store.create(title="Internal Todo")

        google_items = todo_store.list_by_external_source("google_tasks")
        assert len(google_items) == 2
