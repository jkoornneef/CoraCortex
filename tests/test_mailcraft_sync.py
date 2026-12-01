from pathlib import Path

from src.core.contracts import CalendarEventStatus, TodoPriority, TodoStatus
from src.mailcraft.calendar_sync import MailCraftCalendarSync
from src.mailcraft.tasks_sync import MailCraftTasksSync
from src.stores.calendar_store import CalendarStore
from src.stores.todo_store import TodoStore


class FakeMailCraft:
    def __init__(self):
        self.executed = []

    def call(self, name, arguments=None):
        if name == "list_events":
            return {"events": [{"id": 10, "title": "Review", "start": "2026-12-01T10:00:00", "end": "2026-12-01T11:00:00", "allDay": False}]}
        if name == "list_tasks":
            return {"tasks": [{"id": 20, "title": "Write report", "notes": "Draft", "importance": "high", "due": "2026-12-02", "complete": False}]}
        return {}

    def execute(self, command, params=None):
        self.executed.append((command, params or {}))
        if command == "calendar.get":
            return {"id": 10, "title": "Review", "start": "2026-12-01T10:00:00", "end": "2026-12-01T11:00:00", "allDay": False, "location": "", "description": ""}
        if command == "calendar.new":
            return {"id": 11}
        if command == "tasks.new":
            return {"id": 21}
        return {}


def test_mailcraft_calendar_pull_creates_and_pushes(tmp_path: Path):
    client = FakeMailCraft()
    store = CalendarStore(tmp_path / "calendar.db")
    sync = MailCraftCalendarSync(client, store)

    pulled = sync.pull("2026-11-01", "2027-02-01")
    assert pulled["added"] == 1
    event = store.find_by_external_id("10", "mailcraft_calendar")
    assert event is not None
    assert event.summary == "Review"

    local = store.create(
        summary="New meeting",
        start_time="2026-12-03T10:00:00",
        end_time="2026-12-03T11:00:00",
    )
    pushed = sync.push([local])
    assert pushed["created"] == 1
    assert ("calendar.new", {"title": "New meeting", "allDay": False, "location": "", "description": "", "send": False, "start": "2026-12-03T10:00", "end": "2026-12-03T11:00"}) in client.executed


def test_mailcraft_tasks_pull_and_push(tmp_path: Path):
    client = FakeMailCraft()
    store = TodoStore(tmp_path / "todo.db")
    sync = MailCraftTasksSync(client, store)

    pulled = sync.pull()
    assert pulled["added"] == 1
    task = store.find_by_external_id("20", "mailcraft_tasks")
    assert task is not None
    assert task.priority == TodoPriority.HIGH
    assert task.status == TodoStatus.OPEN

    local = store.create(
        "Send estimate",
        priority=TodoPriority.HIGH,
        status=TodoStatus.OPEN,
    )
    pushed = sync.push([local])
    assert pushed["created"] == 1
    assert any(command == "tasks.new" for command, _ in client.executed)
