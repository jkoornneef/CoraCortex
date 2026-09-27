"""Tests for Google Calendar bidirectional sync."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch, call

import pytest

from src.core.contracts import CalendarEvent, CalendarEventStatus
from src.stores.calendar_store import CalendarStore
from src.google.calendar_sync import (
    GoogleCalendarSync,
    _google_to_calendar_event,
    _calendar_event_to_google,
    EXTERNAL_SOURCE,
)


@pytest.fixture
def store(tmp_path) -> CalendarStore:
    return CalendarStore(tmp_path / "calendar.db")


@pytest.fixture
def mock_service() -> MagicMock:
    return MagicMock()


@pytest.fixture
def sync(store, mock_service) -> GoogleCalendarSync:
    return GoogleCalendarSync(
        service=mock_service,
        store=store,
        calendar_id="primary",
    )


class TestConversion:
    """Test Google ↔ local event conversion."""

    def test_google_to_calendar_event_all_day(self) -> None:
        google_event = {
            "id": "gcal_123",
            "summary": "Birthday Party",
            "description": "Fun times",
            "location": "Park",
            "start": {"date": "2026-10-15"},
            "end": {"date": "2026-10-16"},
            "status": "confirmed",
        }
        fields = _google_to_calendar_event(google_event)
        assert fields["summary"] == "Birthday Party"
        assert fields["all_day"] is True
        assert fields["start_time"] == "2026-10-15"
        assert fields["end_time"] == "2026-10-16"

    def test_google_to_calendar_event_timed(self) -> None:
        google_event = {
            "id": "gcal_456",
            "summary": "Meeting",
            "start": {"dateTime": "2026-10-15T14:00:00Z"},
            "end": {"dateTime": "2026-10-15T15:00:00Z"},
            "status": "confirmed",
        }
        fields = _google_to_calendar_event(google_event)
        assert fields["all_day"] is False
        assert fields["start_time"] == "2026-10-15T14:00:00Z"

    def test_google_to_calendar_event_cancelled(self) -> None:
        google_event = {
            "id": "gcal_789",
            "summary": "Cancelled",
            "start": {"dateTime": "2026-10-15T10:00:00Z"},
            "end": {"dateTime": "2026-10-15T11:00:00Z"},
            "status": "cancelled",
        }
        fields = _google_to_calendar_event(google_event)
        assert fields["status"] == CalendarEventStatus.CANCELLED

    def test_google_to_calendar_event_with_recurrence(self) -> None:
        google_event = {
            "id": "gcal_recur",
            "summary": "Weekly Standup",
            "start": {"dateTime": "2026-10-15T10:00:00Z"},
            "end": {"dateTime": "2026-10-15T10:30:00Z"},
            "status": "confirmed",
            "recurrence": ["RRULE:FREQ=WEEKLY;BYDAY=MO"],
        }
        fields = _google_to_calendar_event(google_event)
        assert fields["recurrence"] == "FREQ=WEEKLY;BYDAY=MO"

    def test_calendar_event_to_google_timed(self) -> None:
        event = CalendarEvent(
            event_id="local_123",
            summary="Team Sync",
            start_time="2026-10-15T14:00:00Z",
            end_time="2026-10-15T14:30:00Z",
            all_day=False,
        )
        body = _calendar_event_to_google(event)
        assert body["summary"] == "Team Sync"
        assert body["start"]["dateTime"] == "2026-10-15T14:00:00Z"
        assert body["end"]["dateTime"] == "2026-10-15T14:30:00Z"
        assert body["start"]["timeZone"] == "UTC"

    def test_calendar_event_to_google_all_day(self) -> None:
        event = CalendarEvent(
            event_id="local_456",
            summary="Holiday",
            start_time="2026-12-25",
            end_time="2026-12-26",
            all_day=True,
        )
        body = _calendar_event_to_google(event)
        assert body["start"]["date"] == "2026-12-25"
        assert body["end"]["date"] == "2026-12-26"

    def test_calendar_event_to_google_with_recurrence(self) -> None:
        event = CalendarEvent(
            event_id="local_789",
            summary="Weekly",
            start_time="2026-10-15T10:00:00Z",
            end_time="2026-10-15T10:30:00Z",
            recurrence="FREQ=WEEKLY;BYDAY=MO",
        )
        body = _calendar_event_to_google(event)
        assert body["recurrence"] == ["RRULE:FREQ=WEEKLY;BYDAY=MO"]


class TestPull:
    """Test pull (Google → Local) sync."""

    def test_pull_adds_new_events(self, sync, store) -> None:
        sync._gcal.events().list().execute.return_value = {
            "items": [
                {
                    "id": "gcal_1",
                    "summary": "Meeting",
                    "start": {"dateTime": "2026-10-15T10:00:00Z"},
                    "end": {"dateTime": "2026-10-15T11:00:00Z"},
                    "status": "confirmed",
                },
            ],
            "nextSyncToken": "token_abc",
        }

        stats = sync.pull(time_min="2026-10-01T00:00:00Z", time_max="2026-11-01T00:00:00Z")

        assert stats["added"] == 1
        assert stats["errors"] == 0

        # Verify event was stored locally
        events = store.list_by_external_source(EXTERNAL_SOURCE)
        assert len(events) == 1
        assert events[0].summary == "Meeting"

    def test_pull_updates_existing_events(self, sync, store) -> None:
        # Pre-create an event in the store
        store.create(
            summary="Old Title",
            start_time="2026-10-15T10:00:00Z",
            end_time="2026-10-15T11:00:00Z",
            external_id="gcal_1",
            external_source=EXTERNAL_SOURCE,
        )

        sync._gcal.events().list().execute.return_value = {
            "items": [
                {
                    "id": "gcal_1",
                    "summary": "New Title",
                    "start": {"dateTime": "2026-10-15T10:00:00Z"},
                    "end": {"dateTime": "2026-10-15T11:00:00Z"},
                    "status": "confirmed",
                },
            ],
        }

        stats = sync.pull()
        assert stats["updated"] == 1

        # Verify title was updated
        events = store.list_by_external_source(EXTERNAL_SOURCE)
        assert events[0].summary == "New Title"

    def test_pull_deletes_cancelled_events(self, sync, store) -> None:
        store.create(
            summary="Cancelled Event",
            start_time="2026-10-15T10:00:00Z",
            end_time="2026-10-15T11:00:00Z",
            external_id="gcal_del",
            external_source=EXTERNAL_SOURCE,
        )

        sync._gcal.events().list().execute.return_value = {
            "items": [
                {
                    "id": "gcal_del",
                    "status": "cancelled",
                },
            ],
        }

        stats = sync.pull()
        assert stats["updated"] == 1
        assert store.find_by_external_id("gcal_del", EXTERNAL_SOURCE) is None

    def test_pull_handles_api_error(self, sync) -> None:
        sync._gcal.events().list().execute.side_effect = Exception("API error")
        stats = sync.pull()
        assert stats["errors"] == 1

    def test_pull_handles_pagination(self, sync, store) -> None:
        sync._gcal.events().list().execute.side_effect = [
            {
                "items": [
                    {
                        "id": f"gcal_page1_{i}",
                        "summary": f"Event {i}",
                        "start": {"dateTime": f"2026-10-1{i}T10:00:00Z"},
                        "end": {"dateTime": f"2026-10-1{i}T11:00:00Z"},
                        "status": "confirmed",
                    }
                    for i in range(3)
                ],
                "nextPageToken": "page2",
            },
            {
                "items": [
                    {
                        "id": "gcal_page2_0",
                        "summary": "Page 2 Event",
                        "start": {"dateTime": "2026-10-20T10:00:00Z"},
                        "end": {"dateTime": "2026-10-20T11:00:00Z"},
                        "status": "confirmed",
                    },
                ],
            },
        ]
        stats = sync.pull()
        assert stats["added"] == 4


class TestPush:
    """Test push (Local → Google) sync."""

    def test_push_creates_new_events(self, sync, store) -> None:
        event = store.create(
            summary="Agent Created",
            start_time="2026-10-15T14:00:00Z",
            end_time="2026-10-15T15:00:00Z",
        )
        sync._gcal.events().insert().execute.return_value = {"id": "gcal_new_123"}

        stats = sync.push(events=[event])
        assert stats["created"] == 1

        # Verify external_id was stored
        updated = store.get(event.event_id)
        assert updated.external_id == "gcal_new_123"
        assert updated.external_source == EXTERNAL_SOURCE

    def test_push_updates_existing_synced_events(self, sync, store) -> None:
        event = store.create(
            summary="Synced Event",
            start_time="2026-10-15T14:00:00Z",
            end_time="2026-10-15T15:00:00Z",
            external_id="gcal_existing",
            external_source=EXTERNAL_SOURCE,
        )

        stats = sync.push(events=[event])
        assert stats["updated"] == 1
        # patch(), not update(): a partial local row must not wipe fields
        # we don't model (attendees, attachments, reminders).
        sync._gcal.events().patch.assert_called_once()

    def test_push_handles_api_error(self, sync, store) -> None:
        event = store.create(
            summary="Failing Event",
            start_time="2026-10-15T14:00:00Z",
            end_time="2026-10-15T15:00:00Z",
        )
        sync._gcal.events().insert().execute.side_effect = Exception("API error")

        stats = sync.push(events=[event])
        assert stats["errors"] == 1


class _FakeHttpError(Exception):
    """Duck-typed googleapiclient HttpError (resp.status)."""

    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status
        self.resp = SimpleNamespace(status=status)


class TestPushDeletions:
    """Events deleted locally must be deleted in Google Calendar too."""

    @staticmethod
    def _delete_locally(store: CalendarStore) -> str:
        event = store.create(
            summary="Delete me remotely",
            start_time="2026-10-15T14:00:00Z",
            end_time="2026-10-15T15:00:00Z",
            external_id="gcal_del",
            external_source=EXTERNAL_SOURCE,
        )
        store.delete(event.event_id)  # records a tombstone
        return event.event_id

    def test_push_deletes_upstream_and_drops_tombstone(self, sync, store) -> None:
        event_id = self._delete_locally(store)

        stats = sync.push()

        assert stats["deleted"] == 1 and stats["errors"] == 0
        sync._gcal.events().delete.assert_called_once_with(
            calendarId="primary", eventId="gcal_del"
        )
        assert store.list_tombstones() == []
        assert store.get(event_id) is None

    def test_upstream_already_gone_is_not_an_error(self, sync, store) -> None:
        self._delete_locally(store)
        sync._gcal.events().delete().execute.side_effect = _FakeHttpError(404)

        stats = sync.push()

        assert stats["deleted"] == 1 and stats["errors"] == 0
        assert store.list_tombstones() == []

    def test_transient_failure_keeps_tombstone_for_retry(self, sync, store) -> None:
        self._delete_locally(store)
        sync._gcal.events().delete().execute.side_effect = _FakeHttpError(500)

        stats = sync.push()

        assert stats["errors"] == 1 and stats["deleted"] == 0
        assert len(store.list_tombstones()) == 1  # retried next cycle

    def test_remote_cancellation_does_not_create_tombstone(self, sync, store) -> None:
        store.create(
            summary="Cancelled upstream",
            start_time="2026-10-15T14:00:00Z",
            end_time="2026-10-15T15:00:00Z",
            external_id="gcal_cancelled",
            external_source=EXTERNAL_SOURCE,
        )
        sync._gcal.events().list().execute.return_value = {
            "items": [{"id": "gcal_cancelled", "status": "cancelled"}]
        }

        sync.pull()

        assert store.list_tombstones() == []

    def test_local_only_delete_records_nothing(self, sync, store) -> None:
        event = store.create(
            summary="Never pushed",
            start_time="2026-10-15T14:00:00Z",
            end_time="2026-10-15T15:00:00Z",
        )
        store.delete(event.event_id)

        stats = sync.push()

        assert stats == {"created": 0, "updated": 0, "deleted": 0, "errors": 0}


class TestSync:
    """Test bidirectional sync."""

    def test_sync_returns_combined_stats(self, sync, store) -> None:
        sync._gcal.events().list().execute.return_value = {
            "items": [
                {
                    "id": "gcal_1",
                    "summary": "From Google",
                    "start": {"dateTime": "2026-10-15T10:00:00Z"},
                    "end": {"dateTime": "2026-10-15T11:00:00Z"},
                    "status": "confirmed",
                },
            ],
        }
        sync._gcal.events().insert().execute.return_value = {"id": "gcal_new"}

        # Create a local event to push
        store.create(
            summary="Local Event",
            start_time="2026-10-16T14:00:00Z",
            end_time="2026-10-16T15:00:00Z",
        )

        result = sync.sync()
        assert "pull" in result
        assert "push" in result
        assert result["total_added"] >= 1


class TestListCalendars:
    """Test calendar listing."""

    def test_list_calendars(self, sync) -> None:
        sync._gcal.calendarList().list().execute.return_value = {
            "items": [
                {"id": "primary", "summary": "My Calendar", "primary": True},
                {"id": "work@group.calendar.google.com", "summary": "Work", "primary": False},
            ]
        }
        calendars = sync.list_calendars()
        assert len(calendars) == 2
        assert calendars[0]["primary"] is True
        assert calendars[1]["summary"] == "Work"

    def test_list_calendars_error(self, sync) -> None:
        sync._gcal.calendarList().list().execute.side_effect = Exception("API error")
        calendars = sync.list_calendars()
        assert calendars == []


class TestCalendarIdNameResolution:
    """calendar_id may be a display name, not just an address/ID."""

    @staticmethod
    def _cals(sync, items, next_page: str | None = None) -> None:
        payload: dict = {"items": items}
        if next_page:
            payload["nextPageToken"] = next_page
        sync._gcal.calendarList().list.return_value.execute.return_value = payload

    def test_display_name_resolves_to_calendar_id(self, sync) -> None:
        sync.calendar_id = "Holidays in Canada"
        self._cals(
            sync,
            [{"id": "en.ca#holiday@group.v.calendar.google.com", "summary": "Holidays in Canada"}],
        )

        assert sync._calendar_id() == "en.ca#holiday@group.v.calendar.google.com"
        # Cached — the lookup runs once per process
        assert sync._calendar_id() == "en.ca#holiday@group.v.calendar.google.com"
        assert sync._gcal.calendarList.return_value.list.call_count == 1

    def test_primary_skips_lookup_entirely(self, sync) -> None:
        assert sync._calendar_id() == "primary"
        sync._gcal.calendarList.return_value.list.assert_not_called()

    def test_address_is_unchanged_when_no_name_matches(self, sync) -> None:
        sync.calendar_id = "you@example.com"
        self._cals(sync, [{"id": "other@example.com", "summary": "Other"}])

        assert sync._calendar_id() == "you@example.com"

    def test_lookup_failure_falls_back_to_raw_value(self, sync) -> None:
        sync.calendar_id = "Work"
        sync._gcal.calendarList().list.return_value.execute.side_effect = Exception(
            "API error"
        )

        assert sync._calendar_id() == "Work"

    def test_searches_beyond_first_page(self, sync) -> None:
        sync.calendar_id = "Second"
        sync._gcal.calendarList().list.return_value.execute.side_effect = [
            {"items": [{"id": "first@example.com", "summary": "First"}], "nextPageToken": "p2"},
            {"items": [{"id": "second@example.com", "summary": "Second"}]},
        ]

        assert sync._calendar_id() == "second@example.com"

    def test_pull_uses_resolved_calendar_id(self, sync, store) -> None:
        sync.calendar_id = "Work"
        self._cals(sync, [{"id": "work@example.com", "summary": "Work"}])
        sync._gcal.events().list.return_value.execute.return_value = {"items": []}

        sync.pull()

        assert (
            sync._gcal.events().list.call_args.kwargs["calendarId"]
            == "work@example.com"
        )
