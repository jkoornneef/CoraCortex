"""Tests for Phase D — REST API endpoints for todos and calendar."""

from __future__ import annotations

import json
import tempfile
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

import pytest

from src.api.web import create_web_server
from src.channels.web import WebChatAdapter
from src.conversation import ConversationService, ConversationStore
from src.stores.calendar_store import CalendarStore
from src.stores.todo_store import TodoStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

class _FakeConversationService:
    """Minimal stub for ConversationService used by WebChatAdapter."""

    def handle_message(self, **kwargs):
        return {"answer": "ok", "conversation_id": "test"}


@pytest.fixture
def stores(tmp_path: Path):
    todo = TodoStore(tmp_path / "todos.db")
    cal = CalendarStore(tmp_path / "cal.db")
    yield todo, cal
    todo.close()
    cal.close()


@pytest.fixture
def server(stores):
    todo_store, cal_store = stores
    svc = _FakeConversationService()
    adapter = WebChatAdapter(svc, profile_id="owner")

    srv = create_web_server(
        adapter,
        host="127.0.0.1",
        port=0,  # let OS pick a free port
        todo_store=todo_store,
        calendar_store=cal_store,
    )
    port = srv.server_address[1]
    thread = Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv, port
    srv.shutdown()


def _get(port: int, path: str) -> tuple[int, dict]:
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", path)
    resp = conn.getresponse()
    body = json.loads(resp.read())
    conn.close()
    return resp.status, body


def _post(port: int, path: str, payload: dict) -> tuple[int, dict]:
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    body = json.dumps(payload).encode()
    conn.request("POST", path, body, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = json.loads(resp.read())
    conn.close()
    return resp.status, data


def _put(port: int, path: str, payload: dict) -> tuple[int, dict]:
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    body = json.dumps(payload).encode()
    conn.request("PUT", path, body, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = json.loads(resp.read())
    conn.close()
    return resp.status, data


def _delete(port: int, path: str) -> tuple[int, dict]:
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("DELETE", path)
    resp = conn.getresponse()
    data = json.loads(resp.read())
    conn.close()
    return resp.status, data


def test_spa_root_serves_repository_web_file(tmp_path: Path):
    svc = _FakeConversationService()
    adapter = WebChatAdapter(svc, profile_id="owner")
    web_root = Path(__file__).resolve().parents[1] / "web"
    srv = create_web_server(
        adapter,
        host="127.0.0.1",
        port=0,
        web_root=str(web_root),
    )
    port = srv.server_address[1]
    thread = Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8")
        conn.close()
        assert resp.status == 200
        assert "<html" in body.casefold()
    finally:
        srv.shutdown()
        thread.join(timeout=2)


# ===========================================================================
# Todo API tests
# ===========================================================================

class TestTodoAPI:
    def test_list_empty(self, server):
        _, port = server
        status, data = _get(port, "/api/todos")
        assert status == 200
        assert data["count"] == 0
        assert data["todos"] == []

    def test_create_and_list(self, server):
        _, port = server
        status, item = _post(port, "/api/todos", {
            "title": "Buy milk",
            "priority": "high",
            "due_date": "2026-09-12",
        })
        assert status == 201
        assert item["title"] == "Buy milk"
        assert item["priority"] == "high"

        status, data = _get(port, "/api/todos")
        assert status == 200
        assert data["count"] == 1
        assert data["todos"][0]["title"] == "Buy milk"

    def test_create_missing_title(self, server):
        _, port = server
        status, data = _post(port, "/api/todos", {"priority": "high"})
        assert status == 400
        assert "title" in data["error"]

    def test_create_todo_with_scope_and_target_list(self, server):
        _, port = server
        status, item = _post(port, "/api/todos", {
            "title": "Butter",
            "scope": "user",
            "target_list": "Shopping",
        })
        assert status == 201
        assert item["scope"] == "user"
        assert item["target_list"] == "Shopping"
        assert item["external_source"] == "internal"  # not pushed yet

    def test_create_todo_rejects_bad_scope(self, server):
        _, port = server
        status, data = _post(port, "/api/todos", {"title": "X", "scope": "banana"})
        assert status == 400
        assert "scope" in data["error"]

    def test_update_todo(self, server):
        _, port = server
        _, item = _post(port, "/api/todos", {"title": "Original"})
        todo_id = item["todo_id"]

        status, updated = _put(port, f"/api/todos/{todo_id}", {"title": "Updated"})
        assert status == 200
        assert updated["title"] == "Updated"

    def test_update_not_found(self, server):
        _, port = server
        status, data = _put(port, "/api/todos/nonexistent", {"title": "X"})
        assert status == 404

    def test_delete_todo(self, server):
        _, port = server
        _, item = _post(port, "/api/todos", {"title": "Delete me"})
        todo_id = item["todo_id"]

        status, data = _delete(port, f"/api/todos/{todo_id}")
        assert status == 200
        assert data["deleted"] == todo_id

        # Verify deleted
        status, data = _get(port, "/api/todos")
        assert data["count"] == 0

    def test_delete_not_found(self, server):
        _, port = server
        status, data = _delete(port, "/api/todos/nonexistent")
        assert status == 404

    def test_list_by_status(self, server):
        _, port = server
        _post(port, "/api/todos", {"title": "Open task"})
        _, item = _post(port, "/api/todos", {"title": "Done task"})
        _put(port, f"/api/todos/{item['todo_id']}", {"status": "completed"})

        status, data = _get(port, "/api/todos?status=open")
        assert status == 200
        assert data["count"] == 1
        assert data["todos"][0]["title"] == "Open task"


# ===========================================================================
# Calendar API tests
# ===========================================================================

class TestCalendarAPI:
    def test_list_empty(self, server):
        _, port = server
        status, data = _get(port, "/api/calendar")
        assert status == 200
        assert data["count"] == 0

    def test_create_and_list(self, server):
        _, port = server
        # Use a future time so it's within the API's "from now" window
        status, evt = _post(port, "/api/calendar", {
            "summary": "Team standup",
            "start_time": "2026-09-13T14:00:00",
            "end_time": "2026-09-13T14:30:00",
        })
        assert status == 201
        assert evt["summary"] == "Team standup"

        status, data = _get(port, "/api/calendar")
        assert status == 200
        assert data["count"] == 1

    def test_create_auto_end_time(self, server):
        _, port = server
        status, evt = _post(port, "/api/calendar", {
            "summary": "Quick meeting",
            "start_time": "2026-09-12T14:00:00",
        })
        assert status == 201
        assert evt["end_time"].startswith("2026-09-12T15:00:00")

    def test_create_missing_summary(self, server):
        _, port = server
        status, data = _post(port, "/api/calendar", {"start_time": "2026-09-12T14:00:00"})
        assert status == 400
        assert "summary" in data["error"]

    def test_create_missing_start(self, server):
        _, port = server
        status, data = _post(port, "/api/calendar", {"summary": "Meeting"})
        assert status == 400
        assert "start_time" in data["error"]

    def test_create_system_event_with_trigger(self, server):
        _, port = server
        status, evt = _post(port, "/api/calendar", {
            "summary": "Create shopping list",
            "start_time": "2026-09-13T14:00:00",
            "end_time": "2026-09-13T14:30:00",
            "scope": "system",
            "trigger": {"kind": "log", "message": "hi"},
        })
        assert status == 201
        assert evt["scope"] == "system"

        # Still visible until it fires; never pushed to a provider
        status, data = _get(port, "/api/calendar")
        assert status == 200
        assert data["count"] == 1

    def test_trigger_requires_system_scope(self, server):
        _, port = server
        status, data = _post(port, "/api/calendar", {
            "summary": "Human event",
            "start_time": "2026-09-13T14:00:00",
            "trigger": {"kind": "log"},
        })
        assert status == 400
        assert "trigger" in data["error"]

    def test_update_event(self, server):
        _, port = server
        _, evt = _post(port, "/api/calendar", {
            "summary": "Old",
            "start_time": "2026-09-12T14:00:00",
            "end_time": "2026-09-12T15:00:00",
        })
        status, updated = _put(port, f"/api/calendar/{evt['event_id']}", {"summary": "New"})
        assert status == 200
        assert updated["summary"] == "New"

    def test_delete_event(self, server):
        _, port = server
        _, evt = _post(port, "/api/calendar", {
            "summary": "Delete me",
            "start_time": "2026-09-12T14:00:00",
            "end_time": "2026-09-12T15:00:00",
        })
        status, data = _delete(port, f"/api/calendar/{evt['event_id']}")
        assert status == 200
        assert data["deleted"] == evt["event_id"]

    def test_today_and_week(self, server):
        _, port = server
        status, data = _get(port, "/api/calendar/today")
        assert status == 200
        assert "events" in data

        status, data = _get(port, "/api/calendar/week")
        assert status == 200
        assert "events" in data


# ===========================================================================
# Dashboard API test
# ===========================================================================

class TestDashboardAPI:
    def test_dashboard(self, server):
        _, port = server
        _post(port, "/api/todos", {"title": "Task A", "due_date": "2026-09-12"})
        _post(port, "/api/calendar", {
            "summary": "Event A",
            "start_time": "2026-09-12T10:00:00",
            "end_time": "2026-09-12T11:00:00",
        })
        status, data = _get(port, "/api/dashboard")
        assert status == 200
        assert "today_events" in data
        assert "upcoming_events" in data
        assert "open_todos" in data
        assert "generated_at" in data


# ===========================================================================
# Health endpoint (existing, verify no regression)
# ===========================================================================

class TestHealthEndpoint:
    def test_health(self, server):
        _, port = server
        status, data = _get(port, "/health")
        assert status in (200, 503)
        assert "status" in data or "overall" in data


# ===========================================================================
# 404 for unknown routes
# ===========================================================================

class TestNotFound:
    def test_unknown_get(self, server):
        _, port = server
        status, data = _get(port, "/nonexistent")
        assert status == 404

    def test_unknown_post(self, server):
        _, port = server
        status, data = _post(port, "/nonexistent", {})
        assert status == 404
