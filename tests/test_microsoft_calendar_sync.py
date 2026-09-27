"""Tests for Outlook Calendar bidirectional sync."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.core.contracts import CalendarEvent, CalendarEventStatus
from src.stores.calendar_store import CalendarStore
from src.microsoft.calendar_sync import (
    OutlookCalendarSync,
    _graph_event_to_calendar,
    _calendar_event_to_graph,
    EXTERNAL_SOURCE,
)


@pytest.fixture
def store(tmp_path) -> CalendarStore:
    return CalendarStore(tmp_path / "calendar.db")


@pytest.fixture
def mock_client() -> MagicMock:
    return MagicMock()


@pytest.fixture
def sync(store, mock_client) -> OutlookCalendarSync:
    return OutlookCalendarSync(
        client=mock_client,
        store=store,
        calendar_id="default",
    )


class TestCalendarPathResolution:
    """calendar_id may be a display name — same policy as Google."""

    @staticmethod
    def _sync(store, calendar_id: str) -> tuple[OutlookCalendarSync, MagicMock]:
        client = MagicMock()
        return (
            OutlookCalendarSync(client=client, store=store, calendar_id=calendar_id),
            client,
        )

    def test_default_calendar_keeps_primary_paths(self, store) -> None:
        sync, client = self._sync(store, "default")

        assert sync._calendar_id() is None
        assert sync._events_path() == "/me/events"
        assert sync._calendar_view_path() == "/me/calendarView"
        client.get.assert_not_called()  # nothing to resolve

    def test_display_name_resolves_to_calendar_id(self, store) -> None:
        sync, client = self._sync(store, "Holidays")
        client.get.return_value = {
            "value": [{"id": "cal_1", "name": "Holidays"}]
        }

        assert sync._calendar_id() == "cal_1"
        assert sync._calendar_id() == "cal_1"  # cached
        assert client.get.call_count == 1
        assert sync._events_path() == "/me/calendars/cal_1/events"
        assert sync._calendar_view_path() == "/me/calendars/cal_1/calendarView"

    def test_unknown_name_falls_back_to_raw_id(self, store) -> None:
        sync, client = self._sync(store, "AAMkADk4")
        client.get.return_value = {
            "value": [{"id": "cal_1", "name": "Holidays"}]
        }

        assert sync._calendar_id() == "AAMkADk4"
        assert sync._events_path() == "/me/calendars/AAMkADk4/events"

    def test_lookup_failure_falls_back_to_raw_id(self, store) -> None:
        sync, client = self._sync(store, "Holidays")
        client.get.side_effect = RuntimeError("boom")

        assert sync._calendar_id() == "Holidays"

    def test_pull_and_push_use_the_resolved_path(self, store) -> None:
        sync, client = self._sync(store, "Work")
        client.get.return_value = {"value": [{"id": "cal_work", "name": "Work"}]}
        client.get_all_pages.return_value = []

        stats = sync.pull()  # no state → window fallback
        assert stats["errors"] == 0
        assert client.get_all_pages.call_args.args[0] == "/me/calendars/cal_work/events"

        store.create("Local event", "2099-01-01T10:00:00", "2099-01-01T11:00:00")
        sync.push()
        assert client.post.call_args.args[0] == "/me/calendars/cal_work/events"


class TestConversion:
    """Test Graph ↔ local event conversion."""

    def test_graph_event_to_calendar_timed(self) -> None:
        graph_event = {
            "id": "graph_123",
            "subject": "Team Meeting",
            "bodyPreview": "Weekly sync",
            "location": {"displayName": "Room A"},
            "start": {"dateTime": "2026-10-15T14:00:00Z", "timeZone": "UTC"},
            "end": {"dateTime": "2026-10-15T15:00:00Z", "timeZone": "UTC"},
            "isAllDay": False,
            "isCancelled": False,
        }
        fields = _graph_event_to_calendar(graph_event)
        assert fields["summary"] == "Team Meeting"
        assert fields["all_day"] is False
        assert fields["start_time"] == "2026-10-15T14:00:00Z"
        assert fields["status"] == CalendarEventStatus.CONFIRMED

    def test_graph_event_to_calendar_all_day(self) -> None:
        graph_event = {
            "id": "graph_456",
            "subject": "Holiday",
            "start": {"dateTime": "2026-12-25", "timeZone": "UTC"},
            "end": {"dateTime": "2026-12-26", "timeZone": "UTC"},
            "isAllDay": True,
            "isCancelled": False,
        }
        fields = _graph_event_to_calendar(graph_event)
        assert fields["all_day"] is True

    def test_graph_event_to_calendar_cancelled(self) -> None:
        graph_event = {
            "id": "graph_789",
            "subject": "Cancelled",
            "start": {"dateTime": "2026-10-15T10:00:00Z", "timeZone": "UTC"},
            "end": {"dateTime": "2026-10-15T11:00:00Z", "timeZone": "UTC"},
            "isCancelled": True,
        }
        fields = _graph_event_to_calendar(graph_event)
        assert fields["status"] == CalendarEventStatus.CANCELLED

    def test_graph_event_to_calendar_recurrence(self) -> None:
        graph_event = {
            "id": "graph_recur",
            "subject": "Weekly",
            "start": {"dateTime": "2026-10-15T10:00:00Z", "timeZone": "UTC"},
            "end": {"dateTime": "2026-10-15T10:30:00Z", "timeZone": "UTC"},
            "isAllDay": False,
            "isCancelled": False,
            "recurrence": {
                "pattern": {"type": "weekly", "interval": 1, "daysOfWeek": ["monday"]},
            },
        }
        fields = _graph_event_to_calendar(graph_event)
        assert fields["recurrence"] is not None
        assert "FREQ=WEEKLY" in fields["recurrence"]

    def test_calendar_event_to_graph_timed(self) -> None:
        event = CalendarEvent(
            event_id="local_123",
            summary="Meeting",
            start_time="2026-10-15T14:00:00Z",
            end_time="2026-10-15T14:30:00Z",
            all_day=False,
        )
        body = _calendar_event_to_graph(event)
        assert body["subject"] == "Meeting"
        assert body["start"]["dateTime"] == "2026-10-15T14:00:00Z"
        assert body["start"]["timeZone"] == "UTC"
        assert body["isAllDay"] is False

    def test_calendar_event_to_graph_all_day(self) -> None:
        event = CalendarEvent(
            event_id="local_456",
            summary="Holiday",
            start_time="2026-12-25",
            end_time="2026-12-26",
            all_day=True,
        )
        body = _calendar_event_to_graph(event)
        assert body["isAllDay"] is True


class TestPull:
    """Test pull (Graph → Local) sync."""

    def test_pull_adds_new_events(self, sync, store) -> None:
        sync._graph.get_all_pages.return_value = [
            {
                "id": "graph_1",
                "subject": "Meeting",
                "start": {"dateTime": "2026-10-15T10:00:00Z"},
                "end": {"dateTime": "2026-10-15T11:00:00Z"},
                "isAllDay": False,
                "isCancelled": False,
            },
        ]
        stats = sync.pull()
        assert stats["added"] == 1
        events = store.list_by_external_source(EXTERNAL_SOURCE)
        assert len(events) == 1
        assert events[0].summary == "Meeting"

    def test_pull_updates_existing_events(self, sync, store) -> None:
        store.create(
            summary="Old Title",
            start_time="2026-10-15T10:00:00Z",
            end_time="2026-10-15T11:00:00Z",
            external_id="graph_1",
            external_source=EXTERNAL_SOURCE,
        )
        sync._graph.get_all_pages.return_value = [
            {
                "id": "graph_1",
                "subject": "New Title",
                "start": {"dateTime": "2026-10-15T10:00:00Z"},
                "end": {"dateTime": "2026-10-15T11:00:00Z"},
                "isAllDay": False,
                "isCancelled": False,
            },
        ]
        stats = sync.pull()
        assert stats["updated"] == 1
        events = store.list_by_external_source(EXTERNAL_SOURCE)
        assert events[0].summary == "New Title"

    def test_pull_deletes_cancelled_events(self, sync, store) -> None:
        store.create(
            summary="Cancelled",
            start_time="2026-10-15T10:00:00Z",
            end_time="2026-10-15T11:00:00Z",
            external_id="graph_del",
            external_source=EXTERNAL_SOURCE,
        )
        sync._graph.get_all_pages.return_value = [
            {"id": "graph_del", "isCancelled": True},
        ]
        stats = sync.pull()
        assert stats["deleted"] == 1
        assert store.find_by_external_id("graph_del", EXTERNAL_SOURCE) is None

    def test_pull_handles_api_error(self, sync) -> None:
        sync._graph.get_all_pages.return_value = []
        sync._graph.get.side_effect = Exception("API error")
        stats = sync.pull()
        # Should not crash
        assert "errors" in stats


class TestPush:
    """Test push (Local → Graph) sync."""

    def test_push_creates_new_events(self, sync, store) -> None:
        event = store.create(
            summary="Agent Event",
            start_time="2026-10-15T14:00:00Z",
            end_time="2026-10-15T15:00:00Z",
        )
        sync._graph.post.return_value = {"id": "graph_new_123"}

        stats = sync.push(events=[event])
        assert stats["created"] == 1
        updated = store.get(event.event_id)
        assert updated.external_id == "graph_new_123"

    def test_push_updates_existing_synced_events(self, sync, store) -> None:
        event = store.create(
            summary="Synced",
            start_time="2026-10-15T14:00:00Z",
            end_time="2026-10-15T15:00:00Z",
            external_id="graph_existing",
            external_source=EXTERNAL_SOURCE,
        )
        stats = sync.push(events=[event])
        assert stats["updated"] == 1

    def test_push_handles_api_error(self, sync, store) -> None:
        event = store.create(
            summary="Failing",
            start_time="2026-10-15T14:00:00Z",
            end_time="2026-10-15T15:00:00Z",
        )
        sync._graph.post.return_value = None
        stats = sync.push(events=[event])
        assert stats["errors"] == 1


class TestSync:
    """Test bidirectional sync."""

    def test_sync_returns_combined_stats(self, sync, store) -> None:
        sync._graph.get_all_pages.return_value = [
            {
                "id": "graph_1",
                "subject": "From Graph",
                "start": {"dateTime": "2026-10-15T10:00:00Z"},
                "end": {"dateTime": "2026-10-15T11:00:00Z"},
                "isAllDay": False,
                "isCancelled": False,
            },
        ]
        sync._graph.post.return_value = {"id": "graph_new"}
        store.create(
            summary="Local",
            start_time="2026-10-16T14:00:00Z",
            end_time="2026-10-16T15:00:00Z",
        )
        result = sync.sync()
        assert "pull" in result
        assert "push" in result


class TestListCalendars:
    """Test calendar listing."""

    def test_list_calendars(self, sync) -> None:
        sync._graph.get.return_value = {
            "value": [
                {"id": "cal1", "name": "Personal"},
                {"id": "cal2", "name": "Work"},
            ]
        }
        calendars = sync.list_calendars()
        assert len(calendars) == 2
        assert calendars[0]["name"] == "Personal"

    def test_list_calendars_error(self, sync) -> None:
        sync._graph.get.return_value = None
        calendars = sync.list_calendars()
        assert calendars == []
