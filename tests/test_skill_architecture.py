"""Tests for skill plugin architecture — contracts, base class, registry."""

from __future__ import annotations

import pytest
from typing import Any

from src.core.contracts import (
    Evidence,
    EvidenceType,
    SkillCapability,
    SkillSchema,
    TodoItem,
    TodoPriority,
    TodoStatus,
    CalendarEvent,
    CalendarEventStatus,
)


# ---------------------------------------------------------------------------
# SkillSchema
# ---------------------------------------------------------------------------

class TestSkillSchema:
    def test_basic(self):
        schema = SkillSchema(
            name="test_skill",
            description="A test skill",
            parameters={"type": "object", "properties": {}},
        )
        assert schema.name == "test_skill"
        assert schema.description == "A test skill"

    def test_to_openai_tool(self):
        schema = SkillSchema(
            name="calendar_ops",
            description="Manage calendar events",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "create"]},
                },
                "required": ["action"],
            },
        )
        tool = schema.to_openai_tool()
        assert tool["type"] == "function"
        assert tool["function"]["name"] == "calendar_ops"
        assert tool["function"]["description"] == "Manage calendar events"
        assert "action" in tool["function"]["parameters"]["properties"]

    def test_frozen(self):
        schema = SkillSchema(name="x", description="y")
        with pytest.raises(AttributeError):
            schema.name = "z"  # type: ignore[misc]

    def test_default_parameters(self):
        schema = SkillSchema(name="x", description="y")
        assert schema.parameters == {}


# ---------------------------------------------------------------------------
# SkillCapability
# ---------------------------------------------------------------------------

class TestSkillCapability:
    def test_defaults(self):
        cap = SkillCapability(skill_name="test")
        assert cap.skill_name == "test"
        assert cap.provides_context is False
        assert cap.has_side_effects is False
        assert cap.context_description == ""

    def test_context_provider(self):
        cap = SkillCapability(
            skill_name="calendar",
            provides_context=True,
            has_side_effects=True,
            context_description="Upcoming calendar events",
        )
        assert cap.provides_context is True
        assert cap.has_side_effects is True


# ---------------------------------------------------------------------------
# TodoItem
# ---------------------------------------------------------------------------

class TestTodoItem:
    def test_defaults(self):
        item = TodoItem(todo_id="t1", title="Buy milk")
        assert item.todo_id == "t1"
        assert item.title == "Buy milk"
        assert item.priority == TodoPriority.MEDIUM
        assert item.status == TodoStatus.OPEN
        assert item.created_at  # auto-filled
        assert item.updated_at  # auto-filled

    def test_is_overdue(self):
        item = TodoItem(
            todo_id="t1",
            title="Overdue task",
            due_date="2020-01-01T00:00:00",
            status=TodoStatus.OPEN,
        )
        assert item.is_overdue is True

    def test_not_overdue_no_date(self):
        item = TodoItem(todo_id="t1", title="No date")
        assert item.is_overdue is False

    def test_not_overdue_completed(self):
        item = TodoItem(
            todo_id="t1",
            title="Done",
            due_date="2020-01-01T00:00:00",
            status=TodoStatus.COMPLETED,
        )
        assert item.is_overdue is False

    def test_not_overdue_future(self):
        item = TodoItem(
            todo_id="t1",
            title="Future",
            due_date="2099-12-31T23:59:59",
            status=TodoStatus.OPEN,
        )
        assert item.is_overdue is False

    def test_priority_enum(self):
        assert TodoPriority.LOW.value == "low"
        assert TodoPriority.URGENT.value == "urgent"

    def test_status_enum(self):
        assert TodoStatus.OPEN.value == "open"
        assert TodoStatus.CANCELLED.value == "cancelled"


# ---------------------------------------------------------------------------
# CalendarEvent
# ---------------------------------------------------------------------------

class TestCalendarEvent:
    def test_defaults(self):
        evt = CalendarEvent(
            event_id="e1",
            summary="Team standup",
            start_time="2026-09-12T10:00:00",
            end_time="2026-09-12T10:30:00",
        )
        assert evt.event_id == "e1"
        assert evt.summary == "Team standup"
        assert evt.status == CalendarEventStatus.CONFIRMED
        assert evt.calendar_id == "default"
        assert evt.created_at  # auto-filled

    def test_all_day(self):
        evt = CalendarEvent(
            event_id="e2",
            summary="Holiday",
            start_time="2026-12-25",
            end_time="2026-12-26",
            all_day=True,
        )
        assert evt.is_all_day is True

    def test_date_string(self):
        evt = CalendarEvent(
            event_id="e3",
            summary="Meeting",
            start_time="2026-09-12T14:00:00",
            end_time="2026-09-12T15:00:00",
        )
        assert evt.date_string == "2026-09-12"

    def test_status_enum(self):
        assert CalendarEventStatus.CONFIRMED.value == "confirmed"
        assert CalendarEventStatus.TENTATIVE.value == "tentative"


# ---------------------------------------------------------------------------
# SkillPlugin ABC
# ---------------------------------------------------------------------------

class TestSkillPluginABC:
    def test_cannot_instantiate_directly(self):
        from src.plugins.skills.base import SkillPlugin
        with pytest.raises(TypeError):
            SkillPlugin()  # type: ignore[abstract]

    def test_concrete_implementation(self):
        from src.plugins.skills.base import SkillPlugin

        class DummySkill(SkillPlugin):
            @property
            def name(self) -> str:
                return "dummy"

            @property
            def description(self) -> str:
                return "A dummy skill"

            def get_tool_schema(self) -> SkillSchema:
                return SkillSchema(name="dummy", description="Dummy")

            def execute(self, **kwargs: Any) -> dict:
                return {"result": "ok"}

        skill = DummySkill()
        assert skill.name == "dummy"
        assert skill.description == "A dummy skill"
        assert skill.get_tool_schema().name == "dummy"
        assert skill.execute() == {"result": "ok"}

    def test_default_context_returns_none(self):
        from src.plugins.skills.base import SkillPlugin

        class MinimalSkill(SkillPlugin):
            @property
            def name(self) -> str:
                return "minimal"

            @property
            def description(self) -> str:
                return "Minimal"

            def get_tool_schema(self) -> SkillSchema:
                return SkillSchema(name="minimal", description="Minimal")

            def execute(self, **kwargs: Any) -> dict:
                return {}

        skill = MinimalSkill()
        assert skill.get_context("anything") is None

    def test_default_capabilities(self):
        from src.plugins.skills.base import SkillPlugin

        class CapSkill(SkillPlugin):
            @property
            def name(self) -> str:
                return "cap"

            @property
            def description(self) -> str:
                return "Cap"

            def get_tool_schema(self) -> SkillSchema:
                return SkillSchema(name="cap", description="Cap")

            def execute(self, **kwargs: Any) -> dict:
                return {}

        cap = CapSkill().get_capabilities()
        assert cap.skill_name == "cap"
        assert cap.provides_context is False
        assert cap.has_side_effects is False


# ---------------------------------------------------------------------------
# SkillRegistry
# ---------------------------------------------------------------------------

class TestSkillRegistry:
    def _make_skill(self, name: str = "test") -> Any:
        from src.plugins.skills.base import SkillPlugin

        class _Skill(SkillPlugin):
            @property
            def name(self) -> str:
                return name

            @property
            def description(self) -> str:
                return f"{name} skill"

            def get_tool_schema(self) -> SkillSchema:
                return SkillSchema(name=name, description=f"{name} desc")

            def execute(self, **kwargs: Any) -> dict:
                return {"skill": name, **kwargs}

        return _Skill()

    def test_register_and_get(self):
        from src.plugins.skills.registry import SkillRegistry

        reg = SkillRegistry()
        skill = self._make_skill("alpha")
        reg.register(skill)

        assert reg.has("alpha")
        assert reg.get("alpha") is skill
        assert len(reg) == 1
        assert "alpha" in reg

    def test_unregister(self):
        from src.plugins.skills.registry import SkillRegistry

        reg = SkillRegistry()
        reg.register(self._make_skill("beta"))
        removed = reg.unregister("beta")
        assert removed is not None
        assert not reg.has("beta")
        assert len(reg) == 0

    def test_unregister_missing(self):
        from src.plugins.skills.registry import SkillRegistry

        reg = SkillRegistry()
        assert reg.unregister("nope") is None

    def test_names_sorted(self):
        from src.plugins.skills.registry import SkillRegistry

        reg = SkillRegistry()
        reg.register(self._make_skill("charlie"))
        reg.register(self._make_skill("alpha"))
        reg.register(self._make_skill("bravo"))
        assert reg.names == ["alpha", "bravo", "charlie"]

    def test_all_schemas(self):
        from src.plugins.skills.registry import SkillRegistry

        reg = SkillRegistry()
        reg.register(self._make_skill("a"))
        reg.register(self._make_skill("b"))
        schemas = reg.all_schemas()
        assert len(schemas) == 2
        names = {s.name for s in schemas}
        assert names == {"a", "b"}

    def test_schemas_for(self):
        from src.plugins.skills.registry import SkillRegistry

        reg = SkillRegistry()
        reg.register(self._make_skill("x"))
        reg.register(self._make_skill("y"))
        schemas = reg.schemas_for(["x", "missing"])
        assert len(schemas) == 1
        assert schemas[0].name == "x"

    def test_get_handlers(self):
        from src.plugins.skills.registry import SkillRegistry

        reg = SkillRegistry()
        reg.register(self._make_skill("h1"))
        handlers = reg.get_handlers()
        assert "h1" in handlers
        result = handlers["h1"]({"arg": "val"})
        assert result["skill"] == "h1"
        assert result["arg"] == "val"

    def test_handler_exception_safety(self):
        from src.plugins.skills.registry import SkillRegistry
        from src.plugins.skills.base import SkillPlugin

        class BadSkill(SkillPlugin):
            @property
            def name(self) -> str:
                return "bad"

            @property
            def description(self) -> str:
                return "Bad"

            def get_tool_schema(self) -> SkillSchema:
                return SkillSchema(name="bad", description="Bad")

            def execute(self, **kwargs: Any) -> dict:
                raise ValueError("boom")

        reg = SkillRegistry()
        reg.register(BadSkill())
        result = reg.get_handlers()["bad"]({})
        assert result["success"] is False
        assert "boom" in result["error"]

    def test_replace_warning(self):
        from src.plugins.skills.registry import SkillRegistry

        reg = SkillRegistry()
        reg.register(self._make_skill("dup"))
        reg.register(self._make_skill("dup"))  # should not raise
        assert len(reg) == 1
