"""Phase 1 integration tests: delta/tokens/watermarks in the sync classes.

Covers the "fetch on restart, then cheap delta polling" behaviour for:

- Outlook Calendar (calendarView delta + @removed deletions)
- Outlook To-Do (tasks delta)
- Outlook mail ingestion plugin (folder delta discovery)
- Google Calendar (persisted nextSyncToken + expired-token recovery)
- Google Tasks (persisted updatedMin watermark)
- Gmail push config parsing
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.microsoft.calendar_sync import OutlookCalendarSync
from src.microsoft.client import GraphApiError
from src.microsoft.tasks_sync import OutlookTasksSync
from src.google.calendar_sync import GoogleCalendarSync
from src.google.tasks_sync import GoogleTasksSync
from src.microsoft.outlook_plugin import OutlookIngestionPlugin
from src.stores.calendar_store import CalendarStore
from src.stores.sync_state import SyncStateStore
from src.stores.todo_store import TodoStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

GRAPH_EVENT = {
    "id": "graph_ev1",
    "subject": "Team Meeting",
    "bodyPreview": "Weekly sync",
    "location": {"displayName": "Room A"},
    "start": {"dateTime": "2026-10-15T14:00:00Z", "timeZone": "UTC"},
    "end": {"dateTime": "2026-10-15T15:00:00Z", "timeZone": "UTC"},
    "isAllDay": False,
    "isCancelled": False,
}

GRAPH_TASK = {
    "id": "graph_task1",
    "title": "Write report",
    "status": "notStarted",
    "createdDateTime": "2026-10-01T10:00:00Z",
    "lastModifiedDateTime": "2026-10-02T10:00:00Z",
}


class FakeClient:
    """Route-based fake for MicrosoftGraphClient."""

    def __init__(self, delta_response=None, list_response=None):
        self.delta_response = delta_response
        self.list_response = list_response if list_response is not None else {"value": []}
        self.get_calls: list[tuple[str, dict]] = []
        self.get_all_pages_calls: list[tuple[str, dict]] = []
        self.patch_calls: list[tuple[str, dict]] = []

    def get(self, path: str, **kwargs):
        self.get_calls.append((path, kwargs))
        if "/delta" in path:
            return self.delta_response
        return self.list_response

    def get_all_pages(self, path: str, **kwargs):
        self.get_all_pages_calls.append((path, kwargs))
        if self.list_response is None:
            return []
        return self.list_response.get("value", []) if isinstance(self.list_response, dict) else self.list_response

    def patch(self, path: str, **kwargs):
        """Graph PATCH (e.g. mark-as-read ``isRead``)."""
        self.patch_calls.append((path, kwargs))
        return {"id": "msg", "isRead": True}

def test_mark_read_patches_is_read(state) -> None:
    """Outlook's \\Seen: PATCH /me/messages/{id} {isRead: true}."""
    plugin = OutlookIngestionPlugin({
        "graph_client": FakeClient(),
        "folder": "inbox",
        "max_results": 25,
    })
    plugin._state = state

    assert plugin.mark_read("AQMk-MESSAGE") is True
    path, kwargs = plugin._graph.patch_calls[-1]
    assert path == "/me/messages/AQMk-MESSAGE"
    assert kwargs["json"] == {"isRead": True}


def test_mark_read_without_graph_client_returns_false(state) -> None:
    plugin = OutlookIngestionPlugin({
        "graph_client": FakeClient(),
        "folder": "inbox",
        "max_results": 25,
    })
    plugin._state = state
    plugin._graph = None
    assert plugin.mark_read("AQMk-MESSAGE") is False


@pytest.fixture
def cal_store(tmp_path) -> CalendarStore:
    return CalendarStore(tmp_path / "calendar.db")


@pytest.fixture
def todo_store(tmp_path) -> TodoStore:
    return TodoStore(tmp_path / "todo.db")


@pytest.fixture
def state(tmp_path) -> SyncStateStore:
    return SyncStateStore(tmp_path / "sync_state.json")


# ---------------------------------------------------------------------------
# Outlook Calendar
# ---------------------------------------------------------------------------

class TestOutlookCalendarDelta:
    def test_delta_round_upserts_and_saves_link(self, cal_store, state) -> None:
        delta_link = "https://graph.microsoft.com/v1.0/me/calendarView/delta?$deltatoken=CAL1"
        client = FakeClient(delta_response={"value": [GRAPH_EVENT], "@odata.deltaLink": delta_link})
        sync = OutlookCalendarSync(client=client, store=cal_store, state=state)

        stats = sync.pull()
        assert stats["added"] == 1 and stats["errors"] == 0
        assert state.get("ms_calendar:link") == delta_link
        # No window fallback used
        assert client.get_all_pages_calls == []

    def test_second_pull_uses_stored_deltalink(self, cal_store, state) -> None:
        delta_link = "https://graph.microsoft.com/v1.0/me/calendarView/delta?$deltatoken=CAL1"
        state.set("ms_calendar:link", delta_link)
        client = FakeClient(delta_response={"value": [], "@odata.deltaLink": delta_link})
        sync = OutlookCalendarSync(client=client, store=cal_store, state=state)

        sync.pull()
        assert "deltatoken=CAL1" in client.get_calls[0][0]

    def test_removed_event_deletes_local_copy(self, cal_store, state) -> None:
        # Seed a local event that was synced before
        seeded = cal_store.create(
            external_id="graph_ev1",
            external_source="outlook",
            summary="Team Meeting",
            start_time="2026-10-15T14:00:00Z",
            end_time="2026-10-15T15:00:00Z",
            all_day=False,
        )
        client = FakeClient(delta_response={
            "value": [{"id": "graph_ev1", "@removed": {"reason": "deleted"}}],
            "@odata.deltaLink": "https://graph.microsoft.com/v1.0/me/calendarView/delta?$deltatoken=X",
        })
        sync = OutlookCalendarSync(client=client, store=cal_store, state=state)

        stats = sync.pull()
        assert stats["deleted"] == 1 and stats["added"] == 0
        assert cal_store.get(seeded.event_id) is None

    def test_delta_failure_falls_back_to_window_pull(self, cal_store, state) -> None:
        client = FakeClient(delta_response=None, list_response={"value": [GRAPH_EVENT]})
        sync = OutlookCalendarSync(client=client, store=cal_store, state=state)

        stats = sync.pull()
        assert stats["added"] == 1
        assert len(client.get_all_pages_calls) == 1  # window path used
        assert state.get("ms_calendar:link") is None  # nothing poisoned

    def test_no_state_uses_window_pull(self, cal_store) -> None:
        client = FakeClient(list_response={"value": [GRAPH_EVENT]})
        sync = OutlookCalendarSync(client=client, store=cal_store, state=None)
        stats = sync.pull()
        assert stats["added"] == 1
        assert client.get_calls == []  # delta never attempted


class TestOutlookCalendarDeletionPush:
    """Events deleted locally must be deleted in Outlook Calendar too."""

    def _sync(self, cal_store) -> tuple[OutlookCalendarSync, _FakeGraphClient]:
        graph = _FakeGraphClient()
        sync = OutlookCalendarSync(
            client=graph, store=cal_store, calendar_id="default", state=None
        )
        return sync, graph

    @staticmethod
    def _delete_locally(cal_store) -> str:
        event = cal_store.create(
            summary="Delete me",
            start_time="2026-10-15T14:00:00Z",
            end_time="2026-10-15T15:00:00Z",
            external_id="graph_ev9",
            external_source="outlook",
        )
        cal_store.delete(event.event_id)  # records a tombstone
        return event.event_id

    def test_push_propagates_local_deletion(self, cal_store) -> None:
        sync, graph = self._sync(cal_store)
        self._delete_locally(cal_store)

        stats = sync.push()

        assert stats["deleted"] == 1 and stats["errors"] == 0
        assert graph.delete_calls == [("/me/events/graph_ev9", {"strict": True})]
        assert cal_store.list_tombstones() == []

    def test_upstream_already_gone_is_not_an_error(self, cal_store) -> None:
        sync, graph = self._sync(cal_store)
        self._delete_locally(cal_store)
        graph.raise_on_delete = GraphApiError(404, "gone")

        stats = sync.push()

        assert stats["deleted"] == 1 and stats["errors"] == 0
        assert cal_store.list_tombstones() == []

    def test_transient_failure_keeps_tombstone_for_retry(self, cal_store) -> None:
        sync, graph = self._sync(cal_store)
        self._delete_locally(cal_store)
        graph.raise_on_delete = GraphApiError(500, "boom")

        stats = sync.push()

        assert stats["errors"] == 1 and stats["deleted"] == 0
        assert len(cal_store.list_tombstones()) == 1


# ---------------------------------------------------------------------------
# Outlook To-Do
# ---------------------------------------------------------------------------

class TestOutlookTasksDelta:
    def test_delta_round_upserts_and_saves_link(self, todo_store, state) -> None:
        delta_link = "https://graph.microsoft.com/v1.0/me/todo/lists/L/tasks/delta?$deltatoken=T1"
        client = FakeClient(delta_response={"value": [GRAPH_TASK], "@odata.deltaLink": delta_link})
        # Avoid resolving the default list id over the network
        client.list_response = {"value": [{"id": "list-1"}]}
        sync = OutlookTasksSync(client=client, store=todo_store, task_list_id="list-1", state=state)

        stats = sync.pull()
        assert stats["added"] == 1 and stats["errors"] == 0
        assert state.get("ms_tasks:list-1:link") == delta_link
        # _list_id() resolves a configured name/ID first, so the delta
        # fetch is no longer necessarily the very first graph call.
        assert any("/tasks/delta" in path for path, _ in client.get_calls)

    def test_delta_state_is_scoped_per_list(self, todo_store, state) -> None:
        # A link saved for another list must not be resumed for this one —
        # it would answer with the *other* list's (empty) state.
        stale = (
            "https://graph.microsoft.com/v1.0/me/todo/lists/OTHER/tasks/"
            "delta?$deltatoken=stale"
        )
        state.set("ms_tasks:link", stale)
        fresh_link = (
            "https://graph.microsoft.com/v1.0/me/todo/lists/list-1/tasks/"
            "delta?$deltatoken=T9"
        )
        client = FakeClient(
            delta_response={"value": [GRAPH_TASK], "@odata.deltaLink": fresh_link}
        )
        client.list_response = {"value": [{"id": "list-1"}]}
        sync = OutlookTasksSync(
            client=client, store=todo_store, task_list_id="list-1", state=state
        )

        stats = sync.pull()

        # Fresh per-list key → a full round against list-1, not the stale link.
        assert stats["added"] == 1
        assert state.get("ms_tasks:list-1:link") == fresh_link
        assert state.get("ms_tasks:link") == stale  # untouched

    def test_removed_task_deletes_local_copy(self, todo_store, state) -> None:
        seeded = todo_store.create(
            title="Old task",
            external_id="graph_task1",
            external_source="ms_todo",
        )
        client = FakeClient(delta_response={
            "value": [{"id": "graph_task1", "@removed": {"reason": "deleted"}}],
            "@odata.deltaLink": "https://graph.microsoft.com/v1.0/x?$deltatoken=Y",
        })
        sync = OutlookTasksSync(client=client, store=todo_store, task_list_id="list-1", state=state)

        stats = sync.pull()
        assert stats["deleted"] == 1
        assert todo_store.get(seeded.todo_id) is None

    def test_fallback_passes_last_modified_filter(self, todo_store) -> None:
        client = FakeClient(delta_response=None, list_response={"value": []})
        sync = OutlookTasksSync(client=client, store=todo_store, state=None)
        sync.pull(last_modified="2026-09-01T00:00:00Z")

        _, kwargs = client.get_all_pages_calls[0]
        assert kwargs["params"]["$filter"] == "lastModifiedDateTime ge 2026-09-01T00:00:00Z"


class _FakeGraphClient:
    """Graph client fake covering the calls OutlookTasksSync makes."""

    def __init__(self) -> None:
        self.delete_calls: list[tuple[str, dict]] = []
        self.raise_on_delete: Exception | None = None

    def get(self, path: str, **kwargs):
        return {"value": [{"id": "list-1"}]}

    def get_all_pages(self, path: str, **kwargs):
        return []

    def delete(self, path: str, **kwargs):
        self.delete_calls.append((path, kwargs))
        if self.raise_on_delete is not None:
            raise self.raise_on_delete
        return {}


class TestOutlookTasksDeletionPush:
    """Tasks deleted locally must be deleted in Microsoft To-Do too."""

    def _sync(self, todo_store) -> tuple[OutlookTasksSync, _FakeGraphClient]:
        graph = _FakeGraphClient()
        sync = OutlookTasksSync(
            client=graph, store=todo_store, task_list_id="list-1", state=None
        )
        return sync, graph

    @staticmethod
    def _delete_locally(todo_store) -> str:
        item = todo_store.create(
            "Delete me",
            external_id="graph_task9",
            external_source="ms_todo",
        )
        todo_store.delete(item.todo_id)  # records a tombstone
        return item.todo_id

    def test_push_propagates_local_deletion(self, todo_store) -> None:
        sync, graph = self._sync(todo_store)
        self._delete_locally(todo_store)

        stats = sync.push()

        assert stats["deleted"] == 1 and stats["errors"] == 0
        assert graph.delete_calls == [
            ("/me/todo/lists/list-1/tasks/graph_task9", {"strict": True})
        ]
        assert todo_store.list_tombstones() == []

    def test_upstream_already_gone_is_not_an_error(self, todo_store) -> None:
        sync, graph = self._sync(todo_store)
        self._delete_locally(todo_store)
        graph.raise_on_delete = GraphApiError(404, "gone")

        stats = sync.push()

        assert stats["deleted"] == 1 and stats["errors"] == 0
        assert todo_store.list_tombstones() == []

    def test_transient_failure_keeps_tombstone_for_retry(self, todo_store) -> None:
        sync, graph = self._sync(todo_store)
        self._delete_locally(todo_store)
        graph.raise_on_delete = GraphApiError(500, "boom")

        stats = sync.push()

        assert stats["errors"] == 1 and stats["deleted"] == 0
        assert len(todo_store.list_tombstones()) == 1

    def test_remote_removal_does_not_create_tombstone(self, todo_store) -> None:
        todo_store.create(
            "Gone upstream",
            external_id="graph_task_gone",
            external_source="ms_todo",
        )
        graph = _FakeGraphClient()
        graph.get_all_pages = lambda *a, **kw: []  # type: ignore[assignment]
        sync = OutlookTasksSync(
            client=graph, store=todo_store, task_list_id="list-1", state=None
        )
        sync._fetch_tasks = lambda *a, **kw: ([], ["graph_task_gone"])  # type: ignore[assignment]

        stats = sync.pull()

        assert stats["deleted"] == 1
        assert todo_store.list_tombstones() == []


# ---------------------------------------------------------------------------
# Outlook mail ingestion plugin
# ---------------------------------------------------------------------------

class TestOutlookPluginDeltaDiscovery:
    def _plugin(self, state, client) -> OutlookIngestionPlugin:
        plugin = OutlookIngestionPlugin({
            "graph_client": client,
            "folder": "inbox",
            "max_results": 25,
        })
        plugin._state = state  # normally injected at startup
        return plugin

    def test_delta_discovery_yields_changed_ids(self, state) -> None:
        delta_link = (
            "https://graph.microsoft.com/v1.0/me/mailFolders/inbox/messages/delta"
            "?$deltatoken=M1"
        )
        client = FakeClient(delta_response={
            "value": [
                {"id": "msg1", "isDeleted": False},
                {"id": "msg2", "isDeleted": False},
                {"id": "ghost", "isDeleted": True},
            ],
            "@odata.deltaLink": delta_link,
        })
        plugin = self._plugin(state, client)

        paths = list(plugin.discover_documents())
        assert [p.name for p in paths] == ["msg1", "msg2"]
        assert state.get("ms_mail:link") == delta_link
        assert "/messages/delta" in client.get_calls[0][0]

    def test_delta_failure_falls_back_to_folder_list(self, state) -> None:
        client = FakeClient(delta_response=None, list_response={"value": [{"id": "listed"}]})
        plugin = self._plugin(state, client)

        paths = list(plugin.discover_documents())
        assert [p.name for p in paths] == ["listed"]
        assert state.get("ms_mail:link") is None

    def test_no_state_never_touches_delta(self) -> None:
        client = FakeClient(list_response={"value": [{"id": "listed"}]})
        plugin = OutlookIngestionPlugin({
            "graph_client": client,
            "folder": "inbox",
            "max_results": 25,
        })
        paths = list(plugin.discover_documents())
        assert [p.name for p in paths] == ["listed"]
        # The delta endpoint is never attempted without injected state
        # (the folder list itself legitimately uses .get).
        assert all("/delta" not in path for path, _ in client.get_calls)

    def test_newest_window_merged_while_first_round_pending(self, state) -> None:
        """New mail must surface before the first delta round completes.

        The initial round walks the whole mailbox page by page in arbitrary
        order, so without the newest window a message sent right now would
        only be seen once the round finishes (hours on a large inbox).
        """
        from datetime import datetime, timezone

        recent = datetime.now(timezone.utc).isoformat()
        delta_page = {
            "value": [
                {"id": "backlog_1", "receivedDateTime": "2020-01-01T10:00:00Z"},
            ],
            # no @odata.deltaLink → round still pending (ms_mail:link absent)
        }
        client = FakeClient(
            delta_response=delta_page,
            list_response={
                "value": [
                    {"id": "brand_new", "receivedDateTime": recent},
                    {"id": "also_new", "receivedDateTime": recent},
                ]
            },
        )
        plugin = self._plugin(state, client)

        paths = [p.name for p in plugin.discover_documents()]

        # Newest window first (live mail before backlog), delta page folded
        # in behind it, nothing duplicated.
        assert paths[:2] == ["brand_new", "also_new"]
        assert "backlog_1" in paths
        assert len(paths) == len(set(paths))
        assert state.get("ms_mail:link") is None

    def test_old_messages_are_dropped_before_download(self, state) -> None:
        """Age-gate at discovery: old mail never reaches the cache."""
        from datetime import datetime, timezone

        recent = datetime.now(timezone.utc).isoformat()
        client = FakeClient(
            delta_response=None,  # delta unavailable → folder list fallback
            list_response={
                "value": [
                    {"id": "ancient", "receivedDateTime": "2020-01-01T00:00:00Z"},
                    {"id": "fresh", "receivedDateTime": recent},
                ]
            },
        )
        plugin = self._plugin(state, client)
        plugin.maximum_age_days = 90

        paths = [p.name for p in plugin.discover_documents()]

        assert paths == ["fresh"]
        # Live-arrival signal: only mail received after startup chat-routes
        assert plugin.is_live_arrival("fresh") is True
        assert plugin.is_live_arrival("ancient") is False
        assert plugin.is_live_arrival("never_seen") is False


# ---------------------------------------------------------------------------
# Google Calendar sync token
# ---------------------------------------------------------------------------

class _FakeHttpError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status
        self.resp = SimpleNamespace(status=status)


class TestGoogleCalendarSyncToken:
    def _sync(self, store, state) -> tuple[GoogleCalendarSync, object]:
        from unittest.mock import MagicMock
        gcal = MagicMock()
        sync = GoogleCalendarSync(service=gcal, store=store, calendar_id="primary", state=state)
        return sync, gcal

    def test_successful_pull_persists_sync_token(self, cal_store, state) -> None:
        sync, gcal = self._sync(cal_store, state)
        gcal.events.return_value.list.return_value.execute.return_value = {
            "items": [],
            "nextSyncToken": "ST-123",
        }

        stats = sync.pull()
        assert stats["errors"] == 0
        assert state.get("google_calendar:sync_token") == "ST-123"
        # Full-window first round sends timeMin/timeMax, not syncToken
        kwargs = gcal.events.return_value.list.call_args.kwargs
        assert "timeMin" in kwargs and "syncToken" not in kwargs

    def test_restart_resumes_from_persisted_token_without_window(self, cal_store, state) -> None:
        state.set("google_calendar:sync_token", "ST-123")
        sync, gcal = self._sync(cal_store, state)
        assert sync._sync_token == "ST-123"  # loaded in the constructor

        gcal.events.return_value.list.return_value.execute.return_value = {
            "items": [],
            "nextSyncToken": "ST-124",
        }
        sync.pull()
        kwargs = gcal.events.return_value.list.call_args.kwargs
        assert kwargs["syncToken"] == "ST-123"
        assert "timeMin" not in kwargs and "timeMax" not in kwargs
        assert state.get("google_calendar:sync_token") == "ST-124"

    def test_expired_token_clears_state_and_full_resyncs(self, cal_store, state) -> None:
        state.set("google_calendar:sync_token", "ST-OLD")
        sync, gcal = self._sync(cal_store, state)

        execute = gcal.events.return_value.list.return_value.execute
        execute.side_effect = [
            _FakeHttpError(410),  # expired sync token
            {"items": [], "nextSyncToken": "ST-NEW"},
        ]

        stats = sync.pull()
        assert stats["errors"] == 0
        assert state.get("google_calendar:sync_token") == "ST-NEW"
        assert gcal.events.return_value.list.call_count == 2
        # Second attempt dropped the token and restored the window
        second_kwargs = gcal.events.return_value.list.call_args_list[1].kwargs
        assert "syncToken" not in second_kwargs
        assert "timeMin" in second_kwargs

    def test_unrelated_error_still_counts_as_error(self, cal_store, state) -> None:
        sync, gcal = self._sync(cal_store, state)
        gcal.events.return_value.list.return_value.execute.side_effect = RuntimeError("boom")
        stats = sync.pull()
        assert stats["errors"] == 1
        assert state.get("google_calendar:sync_token") is None

    def test_no_state_keeps_in_memory_behaviour(self, cal_store) -> None:
        sync, gcal = self._sync(cal_store, None)
        gcal.events.return_value.list.return_value.execute.return_value = {
            "items": [],
            "nextSyncToken": "ST",
        }
        sync.pull()
        assert sync._sync_token == "ST"


# ---------------------------------------------------------------------------
# Google Tasks watermark
# ---------------------------------------------------------------------------

class TestGoogleTasksWatermark:
    def _sync(self, store, state) -> tuple[GoogleTasksSync, object]:
        from unittest.mock import MagicMock
        gtasks = MagicMock()
        sync = GoogleTasksSync(service=gtasks, store=store, state=state)
        return sync, gtasks

    def test_stored_watermark_is_used_then_advanced(self, todo_store, state) -> None:
        state.set("google_tasks:updated_min", "2026-09-01T00:00:00Z")
        sync, gtasks = self._sync(todo_store, state)
        gtasks.tasks.return_value.list.return_value.execute.return_value = {"items": []}

        sync.pull()
        kwargs = gtasks.tasks.return_value.list.call_args.kwargs
        assert kwargs["updatedMin"] == "2026-09-01T00:00:00Z"
        assert kwargs["showDeleted"] is True

        advanced = state.get("google_tasks:updated_min")
        assert advanced is not None and advanced != "2026-09-01T00:00:00Z"
        assert advanced.startswith("20")

    def test_failed_pull_does_not_advance_watermark(self, todo_store, state) -> None:
        state.set("google_tasks:updated_min", "2026-09-01T00:00:00Z")
        sync, gtasks = self._sync(todo_store, state)
        gtasks.tasks.return_value.list.return_value.execute.side_effect = RuntimeError("boom")

        stats = sync.pull()
        assert stats["errors"] == 1
        assert state.get("google_tasks:updated_min") == "2026-09-01T00:00:00Z"

    def test_no_state_no_watermark_behaviour(self, todo_store) -> None:
        sync, gtasks = self._sync(todo_store, None)
        gtasks.tasks.return_value.list.return_value.execute.return_value = {"items": []}
        sync.pull()
        kwargs = gtasks.tasks.return_value.list.call_args.kwargs
        assert "updatedMin" not in kwargs  # full listing, unchanged behaviour


# ---------------------------------------------------------------------------
# Config parsing for Gmail push
# ---------------------------------------------------------------------------

class TestGmailPushConfig:
    def test_push_block_parsed(self, tmp_path) -> None:
        from src.config import AppConfig
        cfg_file = tmp_path / "app.yaml"
        cfg_file.write_text(
            """
google_workspace:
  enabled: true
  gmail:
    enabled: true
    ingestion_enabled: true
    push:
      enabled: true
      project_id: "proj-123"
      topic: "my-topic"
      subscription: "my-sub"
      auth_mode: "service_account"
      service_account_path: "config/sa.json"
      poll_interval: 5
""",
            encoding="utf-8",
        )
        app = AppConfig.from_file(str(cfg_file))
        gws = app.google_workspace
        assert gws.gmail_push_enabled is True
        assert gws.gmail_push_project_id == "proj-123"
        assert gws.gmail_push_topic == "my-topic"
        assert gws.gmail_push_subscription == "my-sub"
        assert gws.gmail_push_auth_mode == "service_account"
        assert gws.gmail_push_service_account_path == "config/sa.json"
        assert gws.gmail_push_poll_interval == 5

    def test_push_defaults_when_absent(self, tmp_path) -> None:
        from src.config import AppConfig
        cfg_file = tmp_path / "app.yaml"
        cfg_file.write_text(
            """
google_workspace:
  enabled: false
""",
            encoding="utf-8",
        )
        app = AppConfig.from_file(str(cfg_file))
        gws = app.google_workspace
        assert gws.gmail_push_enabled is False
        assert gws.gmail_push_project_id == ""
        assert gws.gmail_push_topic == "cora-gmail-push"
        assert gws.gmail_push_subscription == ""
        assert gws.gmail_push_auth_mode == "oauth"
        assert gws.gmail_push_poll_interval == 10
