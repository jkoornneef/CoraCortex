"""Tests for Phase C — CalendarOpsSkill and TodoOpsSkill."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from src.core.contracts import (
    Evidence,
    EvidenceType,
    SkillCapability,
    SkillSchema,
    TodoPriority,
    TodoStatus,
)
from src.plugins.skills.calendar_ops import CalendarOpsSkill
from src.plugins.skills.todo_ops import TodoOpsSkill
from src.stores.calendar_store import CalendarStore
from src.stores.todo_store import TodoStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def todo_store(tmp_path: Path) -> TodoStore:
    return TodoStore(tmp_path / "todos.db")


@pytest.fixture
def cal_store(tmp_path: Path) -> CalendarStore:
    return CalendarStore(tmp_path / "calendar.db")


@pytest.fixture
def cal_skill(cal_store: CalendarStore) -> CalendarOpsSkill:
    return CalendarOpsSkill(store=cal_store)


@pytest.fixture
def todo_skill(todo_store: TodoStore) -> TodoOpsSkill:
    return TodoOpsSkill(store=todo_store)


# ===========================================================================
# CalendarOpsSkill tests
# ===========================================================================

class TestCalendarOpsSkillInterface:
    def test_name(self, cal_skill: CalendarOpsSkill):
        assert cal_skill.name == "calendar_ops"

    def test_description(self, cal_skill: CalendarOpsSkill):
        assert "list" in cal_skill.description.lower()
        assert "create" in cal_skill.description.lower()

    def test_tool_schema(self, cal_skill: CalendarOpsSkill):
        schema = cal_skill.get_tool_schema()
        assert schema.name == "calendar_ops"
        tool = schema.to_openai_tool()
        assert tool["type"] == "function"
        assert "action" in tool["function"]["parameters"]["properties"]
        assert "summary" in tool["function"]["parameters"]["properties"]

    def test_capabilities(self, cal_skill: CalendarOpsSkill):
        cap = cal_skill.get_capabilities()
        assert cap.skill_name == "calendar_ops"
        assert cap.provides_context is True
        assert cap.has_side_effects is True
        assert "calendar" in cap.context_description.lower()


class TestCalendarOpsSkillActions:
    def test_create_event(self, cal_skill: CalendarOpsSkill):
        result = cal_skill.execute(
            action="create",
            summary="Team standup",
            start_time="2026-09-12T10:00:00",
            end_time="2026-09-12T10:30:00",
        )
        assert result["success"] is True
        assert result["summary"] == "Team standup"
        assert "event_id" in result

    def test_create_all_day(self, cal_skill: CalendarOpsSkill):
        result = cal_skill.execute(
            action="create",
            summary="Holiday",
            start_time="2026-12-25",
            end_time="2026-12-26",
            all_day=True,
        )
        assert result["success"] is True

    def test_create_auto_end_time(self, cal_skill: CalendarOpsSkill):
        result = cal_skill.execute(
            action="create",
            summary="Quick meeting",
            start_time="2026-09-12T14:00:00",
        )
        assert result["success"] is True
        assert result["end_time"].startswith("2026-09-12T15:00:00")

    def test_create_missing_summary(self, cal_skill: CalendarOpsSkill):
        result = cal_skill.execute(action="create", start_time="2026-09-12T14:00:00")
        assert result["success"] is False
        assert "summary" in result["error"]

    def test_create_missing_start(self, cal_skill: CalendarOpsSkill):
        result = cal_skill.execute(action="create", summary="Meeting")
        assert result["success"] is False
        assert "start_time" in result["error"]

    def test_list_events(self, cal_skill: CalendarOpsSkill, cal_store: CalendarStore):
        # Use dates within the week starting from frozen time (2026-09-13T12:00 UTC)
        cal_store.create("Event A", "2026-09-13T14:00:00", "2026-09-13T15:00:00")
        cal_store.create("Event B", "2026-09-14T10:00:00", "2026-09-14T11:00:00")
        result = cal_skill.execute(action="list", date_range="week")
        assert result["success"] is True
        assert result["count"] == 2

    def test_list_today(self, cal_skill: CalendarOpsSkill):
        result = cal_skill.execute(action="list", date_range="today")
        assert result["success"] is True

    def test_search_events(self, cal_skill: CalendarOpsSkill, cal_store: CalendarStore):
        cal_store.create("Dentist appointment", "2026-09-12T14:00:00", "2026-09-12T15:00:00")
        cal_store.create("Team standup", "2026-09-12T10:00:00", "2026-09-12T10:30:00")
        result = cal_skill.execute(action="search", query="dentist")
        assert result["success"] is True
        assert result["count"] == 1
        assert "Dentist" in result["events"][0]["summary"]

    def test_update_event(self, cal_skill: CalendarOpsSkill, cal_store: CalendarStore):
        evt = cal_store.create("Old title", "2026-09-12T14:00:00", "2026-09-12T15:00:00")
        result = cal_skill.execute(action="update", event_id=evt.event_id, summary="New title")
        assert result["success"] is True
        assert result["summary"] == "New title"

    def test_update_missing_id(self, cal_skill: CalendarOpsSkill):
        result = cal_skill.execute(action="update", summary="Test")
        assert result["success"] is False
        assert "event_id" in result["error"]

    def test_delete_event(self, cal_skill: CalendarOpsSkill, cal_store: CalendarStore):
        evt = cal_store.create("Delete me", "2026-09-12T14:00:00", "2026-09-12T15:00:00")
        result = cal_skill.execute(action="delete", event_id=evt.event_id)
        assert result["success"] is True
        assert cal_store.get(evt.event_id) is None

    def test_delete_missing_id(self, cal_skill: CalendarOpsSkill):
        result = cal_skill.execute(action="delete")
        assert result["success"] is False

    def test_unknown_action(self, cal_skill: CalendarOpsSkill):
        result = cal_skill.execute(action="nonexistent")
        assert result["success"] is False
        assert "Unknown action" in result["error"]


class TestCalendarOpsSkillContext:
    def test_context_returns_events(self, cal_skill: CalendarOpsSkill, cal_store: CalendarStore):
        # Frozen at 2026-09-13T12:00 UTC — tomorrow is 2026-09-14
        cal_store.create("Standup", "2026-09-14T10:00:00", "2026-09-14T10:30:00")
        evidence = cal_skill.get_context("what do I have tomorrow")
        assert evidence is not None
        assert len(evidence) == 1
        assert evidence[0].evidence_type == EvidenceType.SKILL
        assert "Standup" in evidence[0].content

    def test_context_empty_when_no_events(self, cal_skill: CalendarOpsSkill):
        evidence = cal_skill.get_context("what do I have")
        assert evidence is None

    def test_context_evidence_id_format(self, cal_skill: CalendarOpsSkill, cal_store: CalendarStore):
        # Frozen at 2026-09-13T12:00 UTC — tomorrow is 2026-09-14
        cal_store.create("Team lunch", "2026-09-14T12:00:00", "2026-09-14T13:00:00")
        evidence = cal_skill.get_context("meetings")
        assert evidence is not None
        assert evidence[0].evidence_id.startswith("cal:")
        assert "team_lunch" in evidence[0].evidence_id


# ===========================================================================
# TodoOpsSkill tests
# ===========================================================================

class TestTodoOpsSkillInterface:
    def test_name(self, todo_skill: TodoOpsSkill):
        assert todo_skill.name == "todo_ops"

    def test_description(self, todo_skill: TodoOpsSkill):
        assert "create" in todo_skill.description.lower()
        assert "complete" in todo_skill.description.lower()

    def test_tool_schema(self, todo_skill: TodoOpsSkill):
        schema = todo_skill.get_tool_schema()
        assert schema.name == "todo_ops"
        tool = schema.to_openai_tool()
        assert tool["type"] == "function"
        props = tool["function"]["parameters"]["properties"]
        assert "action" in props
        assert "title" in props
        assert "priority" in props

    def test_capabilities(self, todo_skill: TodoOpsSkill):
        cap = todo_skill.get_capabilities()
        assert cap.skill_name == "todo_ops"
        assert cap.provides_context is True
        assert cap.has_side_effects is True


class TestTodoOpsSkillActions:
    def test_create_todo(self, todo_skill: TodoOpsSkill):
        result = todo_skill.execute(
            action="create",
            title="Buy groceries",
            priority="high",
            due_date="2026-09-12",
        )
        assert result["success"] is True
        assert result["title"] == "Buy groceries"
        assert result["priority"] == "high"
        assert "todo_id" in result

    def test_create_with_tags(self, todo_skill: TodoOpsSkill):
        result = todo_skill.execute(
            action="create",
            title="Renew passport",
            tags=["travel", "documents"],
        )
        assert result["success"] is True

    def test_create_missing_title(self, todo_skill: TodoOpsSkill):
        result = todo_skill.execute(action="create")
        assert result["success"] is False
        assert "title" in result["error"]

    def test_create_invalid_priority_fallback(self, todo_skill: TodoOpsSkill):
        result = todo_skill.execute(action="create", title="Test", priority="banana")
        assert result["success"] is True
        assert result["priority"] == "medium"  # fallback

    def test_list_todos(self, todo_skill: TodoOpsSkill, todo_store: TodoStore):
        todo_store.create("Task A", due_date="2026-09-12")
        todo_store.create("Task B", due_date="2026-09-15")
        result = todo_skill.execute(action="list")
        assert result["success"] is True
        assert result["count"] == 2

    def test_list_by_status(self, todo_skill: TodoOpsSkill, todo_store: TodoStore):
        todo_store.create("Open task")
        item = todo_store.create("Done task")
        todo_store.complete(item.todo_id)
        result = todo_skill.execute(action="list", status="open")
        assert result["success"] is True
        assert result["count"] == 1

    def test_list_invalid_status(self, todo_skill: TodoOpsSkill):
        result = todo_skill.execute(action="list", status="banana")
        assert result["success"] is False
        assert "Invalid status" in result["error"]

    def test_search_todos(self, todo_skill: TodoOpsSkill, todo_store: TodoStore):
        todo_store.create("Buy milk")
        todo_store.create("Call dentist")
        result = todo_skill.execute(action="search", query="milk")
        assert result["success"] is True
        assert result["count"] == 1
        assert "milk" in result["todos"][0]["title"].lower()

    def test_update_todo(self, todo_skill: TodoOpsSkill, todo_store: TodoStore):
        item = todo_store.create("Old title")
        result = todo_skill.execute(action="update", todo_id=item.todo_id, title="New title")
        assert result["success"] is True
        assert result["title"] == "New title"

    def test_update_priority(self, todo_skill: TodoOpsSkill, todo_store: TodoStore):
        item = todo_store.create("Test", priority=TodoPriority.LOW)
        result = todo_skill.execute(action="update", todo_id=item.todo_id, priority="urgent")
        assert result["success"] is True
        assert result["priority"] == "urgent"

    def test_update_missing_id(self, todo_skill: TodoOpsSkill):
        result = todo_skill.execute(action="update", title="Test")
        assert result["success"] is False
        assert "todo_id" in result["error"]

    def test_complete_todo(self, todo_skill: TodoOpsSkill, todo_store: TodoStore):
        item = todo_store.create("Finish report")
        result = todo_skill.execute(action="complete", todo_id=item.todo_id)
        assert result["success"] is True
        assert result["status"] == "completed"
        assert result["completed_at"] is not None

    def test_complete_missing_id(self, todo_skill: TodoOpsSkill):
        result = todo_skill.execute(action="complete")
        assert result["success"] is False

    def test_complete_nonexistent(self, todo_skill: TodoOpsSkill):
        result = todo_skill.execute(action="complete", todo_id="nonexistent")
        assert result["success"] is False

    def test_delete_todo(self, todo_skill: TodoOpsSkill, todo_store: TodoStore):
        item = todo_store.create("Delete me")
        result = todo_skill.execute(action="delete", todo_id=item.todo_id)
        assert result["success"] is True
        assert todo_store.get(item.todo_id) is None

    def test_delete_missing_id(self, todo_skill: TodoOpsSkill):
        result = todo_skill.execute(action="delete")
        assert result["success"] is False

    def test_unknown_action(self, todo_skill: TodoOpsSkill):
        result = todo_skill.execute(action="nonexistent")
        assert result["success"] is False
        assert "Unknown action" in result["error"]


class TestTodoOpsSkillContext:
    def test_context_returns_open_todos(self, todo_skill: TodoOpsSkill, todo_store: TodoStore):
        todo_store.create("Buy milk", due_date="2026-09-12")
        todo_store.create("Call dentist", due_date="2026-09-15", priority=TodoPriority.HIGH)
        evidence = todo_skill.get_context("what do I need to do")
        assert evidence is not None
        assert len(evidence) == 2

    def test_context_empty_when_no_todos(self, todo_skill: TodoOpsSkill):
        evidence = todo_skill.get_context("tasks")
        assert evidence is None

    def test_context_evidence_id_format(self, todo_skill: TodoOpsSkill, todo_store: TodoStore):
        todo_store.create("Buy groceries", due_date="2026-09-12")
        evidence = todo_skill.get_context("todos")
        assert evidence is not None
        assert evidence[0].evidence_id.startswith("todo:")
        assert "buy_groceries" in evidence[0].evidence_id

    def test_context_includes_priority(self, todo_skill: TodoOpsSkill, todo_store: TodoStore):
        todo_store.create("Urgent thing", priority=TodoPriority.URGENT, due_date="2026-09-12")
        evidence = todo_skill.get_context("urgent tasks")
        assert evidence is not None
        assert "[urgent]" in evidence[0].content
