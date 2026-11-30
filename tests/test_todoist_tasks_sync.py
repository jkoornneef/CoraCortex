from __future__ import annotations

import json

import httpx
import pytest

from src.config import AppConfig
from src.core.contracts import TodoPriority, TodoStatus
from src.stores.todo_store import TodoStore
from src.todoist.client import TodoistClient
from src.todoist.tasks_sync import EXTERNAL_SOURCE, TodoistTasksSync


class _MemoryState:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.values.get(key)

    def set(self, key: str, value: str) -> None:
        self.values[key] = value


class _FakeTodoistClient:
    def __init__(self) -> None:
        self.batch = {"sync_token": "next-token", "items": []}
        self.projects = [{"id": "project-1", "name": "Inbox"}]
        self.commands: list[list[dict]] = []
        self.project_creations: list[str] = []
        self.fail_commands = False

    def sync(self, *, sync_token=None, resource_types=None, commands=None):
        if commands is None:
            return self.batch
        self.commands.append(commands)
        status = {
            command["uuid"]: (
                {"error": "rejected"} if self.fail_commands else "ok"
            )
            for command in commands
        }
        mapping = {
            command["temp_id"]: "created-task"
            for command in commands
            if command.get("type") == "item_add"
        }
        return {"sync_status": status, "temp_id_mapping": mapping}

    def list_projects(self):
        return self.projects

    def create_project(self, name):
        self.project_creations.append(name)
        return {"id": "created-project", "name": name}


@pytest.fixture
def todo_store(tmp_path):
    return TodoStore(tmp_path / "todos.db")


def test_pull_applies_changes_and_deletions(todo_store):
    state = _MemoryState()
    client = _FakeTodoistClient()
    removed = todo_store.create(
        "Removed remotely",
        external_id="deleted-task",
        external_source=EXTERNAL_SOURCE,
    )
    client.batch = {
        "sync_token": "synced-token",
        "items": [
            {
                "id": "task-1",
                "content": "Pay rent",
                "description": "Online",
                "project_id": "project-1",
                "priority": 4,
                "checked": True,
                "completed_at": "2026-11-01T10:00:00Z",
                "due": {"date": "2026-11-30"},
                "labels": ["home"],
            },
            {"id": "deleted-task", "is_deleted": True},
        ],
    }

    stats = TodoistTasksSync(client, todo_store, state=state).pull()

    item = todo_store.find_by_external_id("task-1", EXTERNAL_SOURCE)
    assert stats == {"added": 1, "updated": 0, "deleted": 1, "errors": 0}
    assert item is not None
    assert item.title == "Pay rent"
    assert item.priority == TodoPriority.URGENT
    assert item.status == TodoStatus.COMPLETED
    assert item.due_date == "2026-11-30"
    assert item.tags == ("home",)
    assert item.target_list == "Inbox"
    assert todo_store.get(removed.todo_id) is None
    assert todo_store.list_tombstones() == []
    assert state.get("todoist:sync_token") == "synced-token"


def test_pull_does_not_advance_token_when_a_task_fails(todo_store):
    state = _MemoryState()
    state.set("todoist:sync_token", "old-token")
    client = _FakeTodoistClient()
    client.batch = {
        "sync_token": "new-token",
        "items": ["invalid task"],
    }

    stats = TodoistTasksSync(client, todo_store, state=state).pull()

    assert stats["errors"] == 1
    assert state.get("todoist:sync_token") == "old-token"


def test_push_creates_task_and_uses_stable_idempotency(todo_store):
    client = _FakeTodoistClient()
    item = todo_store.create("Buy milk", priority=TodoPriority.HIGH)
    sync = TodoistTasksSync(client, todo_store)

    first = sync.push()
    second = sync.push()

    saved = todo_store.get(item.todo_id)
    assert first["created"] == 1
    assert second["created"] == 0
    assert saved is not None
    assert saved.external_id == "created-task"
    assert saved.external_source == EXTERNAL_SOURCE
    command = client.commands[0][0]
    assert command["type"] == "item_add"
    assert command["args"]["content"] == "Buy milk"
    assert command["args"]["priority"] == 3


def test_failed_create_remains_pending_for_retry(todo_store):
    client = _FakeTodoistClient()
    client.fail_commands = True
    item = todo_store.create("Retry this")
    sync = TodoistTasksSync(client, todo_store)

    failed = sync.push()
    failed_command_id = client.commands[0][0]["uuid"]
    client.fail_commands = False
    retried = sync.push()

    assert failed["errors"] == 1
    assert retried["created"] == 1
    assert client.commands[1][0]["uuid"] == failed_command_id
    assert todo_store.get(item.todo_id).external_id == "created-task"


def test_push_updates_completion_and_flushes_deletions(todo_store):
    client = _FakeTodoistClient()
    sync = TodoistTasksSync(client, todo_store)
    existing = todo_store.create(
        "Finish report",
        external_id="task-2",
        external_source=EXTERNAL_SOURCE,
    )
    todo_store.complete(existing.todo_id)
    deleted = todo_store.create(
        "Remove me",
        external_id="task-3",
        external_source=EXTERNAL_SOURCE,
    )
    todo_store.delete(deleted.todo_id)

    stats = sync.push()

    commands = [command for batch in client.commands for command in batch]
    assert stats["updated"] == 1
    assert stats["deleted"] == 1
    assert {command["type"] for command in commands} == {
        "item_update",
        "item_close",
        "item_delete",
    }
    assert todo_store.list_tombstones() == []


def test_projects_are_routable_and_created_when_missing(todo_store):
    client = _FakeTodoistClient()
    sync = TodoistTasksSync(client, todo_store)

    assert sync.list_task_lists() == [{"id": "project-1", "title": "Inbox"}]
    assert sync.ensure_task_list("Shopping") == "created-project"
    assert client.project_creations == ["Shopping"]


def test_client_sends_bearer_token_and_sync_form_data():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"sync_token": "token"},
            request=request,
        )

    http = httpx.Client(
        base_url=TodoistClient.BASE_URL,
        transport=httpx.MockTransport(handler),
    )
    client = TodoistClient("sample-token", http_client=http)
    try:
        client.sync(sync_token="*", resource_types=["items", "projects"])
    finally:
        client.close()

    request = requests[0]
    assert request.headers["Authorization"] == "Bearer sample-token"
    form = httpx.QueryParams(request.content.decode())
    assert form["sync_token"] == "*"
    assert json.loads(form["resource_types"]) == ["items", "projects"]


def test_client_follows_project_cursors():
    seen_cursors: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        cursor = httpx.QueryParams(request.url.query.decode()).get("cursor")
        seen_cursors.append(cursor)
        if cursor is None:
            payload = {
                "results": [{"id": "p1", "name": "Inbox"}],
                "next_cursor": "next-page",
            }
        else:
            payload = {
                "results": [{"id": "p2", "name": "Work"}],
                "next_cursor": None,
            }
        return httpx.Response(200, json=payload, request=request)

    http = httpx.Client(
        base_url=TodoistClient.BASE_URL,
        transport=httpx.MockTransport(handler),
    )
    client = TodoistClient("sample-token", http_client=http)
    try:
        projects = client.list_projects()
    finally:
        client.close()

    assert seen_cursors == [None, "next-page"]
    assert [project["id"] for project in projects] == ["p1", "p2"]


def test_todoist_config_parses_without_exposing_a_token(tmp_path):
    path = tmp_path / "app.yaml"
    path.write_text(
        """
todoist:
  enabled: true
  api_token_env: "MY_TODOIST_TOKEN"
  tasks:
    enabled: true
    sync_enabled: false
    sync_interval_minutes: 7
    project_id: "project-123"
""",
        encoding="utf-8",
    )

    config = AppConfig.from_file(path).todoist

    assert config.enabled is True
    assert config.api_token_env == "MY_TODOIST_TOKEN"
    assert config.tasks_enabled is True
    assert config.tasks_sync_enabled is False
    assert config.tasks_sync_interval_minutes == 7
    assert config.tasks_project_id == "project-123"


def test_main_reads_token_from_configured_environment_variable(
    monkeypatch, todo_store
):
    from types import SimpleNamespace

    from src.config import TodoistConfig
    from src.main import PersonalAssistant

    monkeypatch.setenv("MY_TODOIST_TOKEN", "test-token")
    assistant = SimpleNamespace(
        config=SimpleNamespace(
            todoist=TodoistConfig(
                enabled=True,
                api_token_env="MY_TODOIST_TOKEN",
                tasks_enabled=True,
                tasks_sync_enabled=False,
            )
        ),
        todo_store=todo_store,
        sync_state=_MemoryState(),
    )

    PersonalAssistant._init_todoist(assistant)

    assert isinstance(assistant.todoist_tasks_sync, TodoistTasksSync)
    assistant.todoist_tasks_sync._client.close()
